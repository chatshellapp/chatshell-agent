//! Session-rooted turn API: the shared agent loop runs in Rust, the host
//! executes only its platform tools and observes events.
//!
//! Replaces the `AgentCore` / `Generation` polling pair for hosts that adopt
//! it. Events are pushed through a [`TurnListener`]; host tools reply through
//! a [`ToolCompletion`] object, so no foreign future crosses the boundary.

use std::sync::Arc;

use chatshell_agent_core as core;
use chatshell_agent_core::conversation::TurnEvent as CoreTurnEvent;
use chatshell_agent_core::conversation::ask_user::AskUserEvent;
use chatshell_agent_core::conversation::permission::{
    AutoModeResolution, GateEvent, TurnPermission as CoreTurnPermission,
};
use chatshell_agent_core::conversation::platform as core_platform;
use chatshell_agent_core::conversation::request::{RequestEvent, TurnRequest as CoreTurnRequest};
use chatshell_agent_core::conversation::session::{
    Session as CoreSession, SessionEvent, TurnHandle as CoreTurnHandle,
};
use chatshell_agent_core::gate::{
    AUTO_REVIEW_EVENT, ApprovalAnswer, ApprovalDecision, PERMISSION_REQUESTED_EVENT,
    PERMISSION_RESOLVED_EVENT,
};
use chatshell_agent_core::judgment::host::GenerationJudge;
use chatshell_agent_core::permission::PermissionMode;
use serde_json::Value;

use crate::auto_review::{
    AutoReviewEligibility, AutoReviewJudge, AutoReviewTranscriptEntry, McpToolHintsEntry,
    eligibility_record, hint_map,
};
use crate::{ChatMessage, ClientToolDefinition, ProviderConfig, RUNTIME, SamplingParameters};

/// One host tool invocation.
#[derive(Debug, Clone, uniffi::Record)]
pub struct PlatformToolCall {
    /// Matches the `ToolCallQueued` event's id.
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Executes the host's platform tools. Must eventually call exactly one of
/// `completion.succeed` / `completion.fail`, from any thread.
#[uniffi::export(with_foreign)]
pub trait PlatformTools: Send + Sync {
    fn execute(&self, call: PlatformToolCall, completion: Arc<ToolCompletion>);
}

/// Reply channel for one platform tool call.
#[derive(uniffi::Object)]
pub struct ToolCompletion {
    inner: Arc<core_platform::ToolCompletion>,
}

#[uniffi::export]
impl ToolCompletion {
    /// Deliver the output. `false` when already completed or no longer awaited.
    pub fn succeed(&self, output: String) -> bool {
        self.inner.succeed(output)
    }

    /// Deliver a failure; the model sees it as the tool's error.
    pub fn fail(&self, message: String) -> bool {
        self.inner.fail(message)
    }

    /// Report how far a slow call got: a short status line and/or the
    /// completed fraction (`0.0..=1.0`). It reaches the turn's listener as
    /// `ToolCallProgress`. `false` once the call completed or the turn
    /// stopped waiting.
    pub fn progress(&self, message: Option<String>, fraction: Option<f64>) -> bool {
        self.inner.progress(message, fraction)
    }

    /// The turn was cancelled; the host may abandon the work.
    pub fn is_cancelled(&self) -> bool {
        self.inner.is_cancelled()
    }
}

struct ForeignExecutor(Arc<dyn PlatformTools>);

impl core_platform::PlatformToolExecutor for ForeignExecutor {
    fn execute(
        &self,
        call: core_platform::PlatformToolCall,
        completion: Arc<core_platform::ToolCompletion>,
    ) {
        self.0.execute(
            PlatformToolCall {
                id: call.id,
                name: call.name,
                arguments_json: call.arguments_json,
            },
            Arc::new(ToolCompletion { inner: completion }),
        );
    }
}

/// One turn's input. `messages`: optional system message, history, and the
/// new user message last (same shape as `AgentRequest.messages`).
#[derive(Debug, Clone, uniffi::Record)]
pub struct TurnRequest {
    pub provider: ProviderConfig,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub parameters: SamplingParameters,
    /// Tools executed by the session's `PlatformTools`.
    pub platform_tools: Vec<ClientToolDefinition>,
    /// Model-call cap for the turn (1000 on every platform). The last call
    /// runs without tools and asks the model to summarize.
    pub max_turns: u32,
    /// How tool calls are gated; `None` runs every call (tool-free turns).
    pub permission: Option<TurnPermission>,
    /// MCP servers (tool ids) the turn connects through the `McpManager`
    /// passed to `start_turn`; core offers their tools.
    #[uniffi(default)]
    pub mcp_server_ids: Vec<String>,
    /// Skills (ids from `ChatShellStore.turn_tools`) core offers through its
    /// `skill` tool, read through the `SkillLibrary` passed to `start_turn`.
    #[uniffi(default)]
    pub skill_ids: Vec<String>,
    /// Offer core's `ask_user` tool (a person can answer): requests arrive
    /// as `AskUserRequested`, answers go to `answer_ask_user`.
    #[uniffi(default)]
    pub ask_user: bool,
    /// The conversation the turn belongs to. With it (and the store passed
    /// to `start_turn`), core resolves the turn's tools from the store:
    /// `mcp_server_ids` and `skill_ids` are replaced, `ask_user`, the web
    /// tools and builtin-named `platform_tools` are kept only when the
    /// conversation offers them, and the permission mode is the one
    /// `ChatShellStore.turn_permission_mode` returns (pinned on first use).
    #[uniffi(default)]
    pub conversation: Option<TurnConversation>,
}

/// What a turn's conversation is and what the device can run: core reads
/// the rest from the store (ADR 14 decision 6).
#[derive(Debug, Clone, uniffi::Record)]
pub struct TurnConversation {
    pub conversation_id: String,
    /// The active assistant, whose bound tools and skills the turn offers.
    #[uniffi(default)]
    pub assistant_id: Option<String>,
    /// Builtin tool ids (desktop ids) the device runs.
    pub supported_tool_ids: Vec<String>,
    /// The model's tool-use capability; `Some(false)` offers no tools.
    #[uniffi(default)]
    pub supports_tool_use: Option<bool>,
}

/// A conversation's tool-approval mode (desktop `PermissionMode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum ApprovalMode {
    /// Gated calls ask the user.
    Ask,
    /// The judge model decides; without an eligible judge, `Ask`.
    Auto,
    /// Every call runs.
    Yolo,
}

impl From<core::store::models::PermissionMode> for ApprovalMode {
    fn from(value: core::store::models::PermissionMode) -> Self {
        match value {
            core::store::models::PermissionMode::Ask => ApprovalMode::Ask,
            core::store::models::PermissionMode::Auto => ApprovalMode::Auto,
            core::store::models::PermissionMode::Yolo => ApprovalMode::Yolo,
        }
    }
}

impl From<ApprovalMode> for PermissionMode {
    fn from(value: ApprovalMode) -> Self {
        match value {
            ApprovalMode::Ask => PermissionMode::Ask,
            ApprovalMode::Auto => PermissionMode::Auto,
            ApprovalMode::Yolo => PermissionMode::Yolo,
        }
    }
}

/// How one turn's tool calls are gated.
#[derive(Debug, Clone, uniffi::Record)]
pub struct TurnPermission {
    pub conversation_id: String,
    pub mode: ApprovalMode,
    /// Server-declared annotations of the conversation's MCP tools.
    pub mcp_tool_hints: Vec<McpToolHintsEntry>,
    /// The MCP servers enabled for the conversation (the judge's posture).
    pub mcp_servers: Vec<String>,
    /// The model that judges in `Auto`.
    pub judge: Option<AutoReviewJudge>,
    /// The judge transcript before this turn, ending with the new user
    /// message: each user message's text and each earlier tool input.
    pub history: Vec<AutoReviewTranscriptEntry>,
}

impl From<TurnPermission> for CoreTurnPermission {
    fn from(value: TurnPermission) -> Self {
        Self {
            conversation_id: value.conversation_id,
            mode: value.mode.into(),
            mcp_tool_hints: hint_map(value.mcp_tool_hints),
            mcp_servers: value.mcp_servers,
            judge: value.judge.map(Into::into),
            history: value.history.into_iter().map(Into::into).collect(),
        }
    }
}

/// A tool call waiting for the user's decision.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct ApprovalRequest {
    /// Answer with `ChatShellSession.answer_approval`.
    pub request_id: String,
    pub conversation_id: String,
    pub tool_name: String,
    /// What the call acts on (`server: tool`, a URL, a resource URI).
    pub subject: String,
    /// The call's arguments as JSON (`mcp_tool_use`: `{server, tool,
    /// arguments}`; `mcp_resource_read`: `{server, uri}`).
    pub arguments_json: String,
    /// `read`, `write` or `exec`.
    pub tier: String,
    /// Why the prompt is forced past chat grants (a destructive tool, a
    /// sensitive file, a private-network fetch); such prompts offer no
    /// chat grant.
    pub warning: Option<String>,
    /// "Allow in this chat" may be offered.
    pub offers_chat_grant: bool,
}

/// An auto-review card for one tool call (judged allow or deny, a failed
/// review, a run-anyway retry).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct AutoReviewCard {
    pub conversation_id: String,
    pub tool_call_id: Option<String>,
    /// Pass to `ChatShellSession.arm_run_anyway` for a denied call.
    pub decision_id: Option<String>,
    /// `allowed`, `denied`, `failed` or `override`.
    pub kind: String,
    pub tool_name: String,
    pub subject: String,
    /// `low` / `medium` / `high` / `critical`, when the judge gave a verdict.
    pub risk_level: Option<String>,
    /// `unknown` / `low` / `medium` / `high`, when the judge gave a verdict.
    pub user_authorization: Option<String>,
    pub rationale: Option<String>,
    pub duration_ms: Option<u64>,
    /// Repeated denials: suggest switching the conversation to `Ask`.
    pub suggest_mode_switch: bool,
}

/// The user's answer to an [`ApprovalRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum ApprovalChoice {
    AllowOnce,
    /// Allow this tool for the rest of the conversation.
    AllowInChat,
    Deny,
}

fn text(payload: &Value, key: &str) -> Option<String> {
    payload.get(key).and_then(Value::as_str).map(str::to_string)
}

/// A gate event as the typed event hosts receive; `None` for events
/// mobile has no use for.
fn gate_event(event: GateEvent) -> Option<TurnEvent> {
    let p = &event.payload;
    match event.event.as_str() {
        PERMISSION_REQUESTED_EVENT => Some(TurnEvent::ApprovalRequested {
            request: ApprovalRequest {
                request_id: text(p, "request_id").unwrap_or_default(),
                conversation_id: text(p, "conversation_id").unwrap_or_default(),
                tool_name: text(p, "tool_name").unwrap_or_default(),
                subject: text(p, "subject").unwrap_or_default(),
                arguments_json: p
                    .get("arguments")
                    .map(Value::to_string)
                    .unwrap_or_else(|| "{}".into()),
                tier: text(p, "tier").unwrap_or_else(|| "exec".into()),
                warning: p.get("warning").and_then(|w| text(w, "detail")),
                offers_chat_grant: p.get("grant").is_some_and(|g| !g.is_null()),
            },
        }),
        PERMISSION_RESOLVED_EVENT => Some(TurnEvent::ApprovalClosed {
            request_id: text(p, "request_id").unwrap_or_default(),
        }),
        AUTO_REVIEW_EVENT => Some(TurnEvent::AutoReviewDecided {
            card: AutoReviewCard {
                conversation_id: text(p, "conversation_id").unwrap_or_default(),
                tool_call_id: text(p, "tool_call_id"),
                decision_id: text(p, "decision_id"),
                kind: text(p, "kind").unwrap_or_default(),
                tool_name: text(p, "tool_name").unwrap_or_default(),
                subject: text(p, "subject").unwrap_or_default(),
                risk_level: text(p, "risk_level"),
                user_authorization: text(p, "user_authorization"),
                rationale: text(p, "rationale"),
                duration_ms: p.get("duration_ms").and_then(Value::as_u64),
                suggest_mode_switch: p
                    .get("suggest_mode_switch")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            },
        }),
        _ => None,
    }
}

/// Why a turn failed before producing output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum TurnFailureKind {
    MissingApiKey,
    /// A signed-in provider (ChatGPT, GitHub Copilot) has no sign-in. The
    /// failure's `message` is the provider's name, for the host's own text.
    SignInRequired,
    MissingUserMessage,
    InvalidProvider,
    Provider,
    Cancelled,
    ConsumerClosed,
}

/// One observable step of a turn, in order. Every turn ends with exactly one
/// `Finished` or `Failed`.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum TurnEvent {
    TextDelta {
        text: String,
    },
    ReasoningDelta {
        text: String,
    },
    ToolCallQueued {
        id: String,
        call_id: Option<String>,
        name: String,
        arguments_json: String,
    },
    ToolCallRunning {
        id: String,
    },
    ToolCallFinished {
        id: String,
        duration_ms: Option<u64>,
    },
    /// A running platform tool reported progress (`ToolCompletion.progress`).
    ToolCallProgress {
        id: String,
        message: Option<String>,
        fraction: Option<f64>,
    },
    ToolCallCompleted {
        id: String,
        output: String,
    },
    Image {
        data_url: String,
    },
    /// How `Auto` resolved for the turn's judge (before any tool call).
    AutoModeResolved {
        eligibility: AutoReviewEligibility,
    },
    /// A tool call waits for the user.
    ApprovalRequested {
        request: ApprovalRequest,
    },
    /// A prompt closed without an answer (the turn ended or it timed out).
    ApprovalClosed {
        request_id: String,
    },
    /// An auto-review card for a tool call.
    AutoReviewDecided {
        card: AutoReviewCard,
    },
    Finished {
        content: String,
        reasoning: Option<String>,
        input_tokens: u64,
        output_tokens: u64,
        cancelled: bool,
        /// The reply stopped at `max_tokens` and is partial.
        output_limited: bool,
        /// The provider error that ended the turn after partial output.
        interrupted: Option<String>,
        /// How fast the model generated, over the turn's model calls.
        speed: Option<crate::generation_speed::GenerationSpeed>,
    },
    Failed {
        kind: TurnFailureKind,
        message: String,
    },
    /// A recorded turn saved its reply; the terminal event follows.
    /// `discarded`: the turn produced nothing and the placeholder is gone.
    /// `error`: the reply's row could not be written, so nothing of the
    /// turn was saved; show the reply as not saved.
    ReplyRecorded {
        discarded: bool,
        tokens: Option<i64>,
        error: Option<String>,
    },
    /// The turn waits for these MCP servers to connect (by name).
    McpServersWaiting {
        server_names: Vec<String>,
    },
    /// A server the turn waited for connected or failed.
    McpServerSettled {
        server_name: String,
    },
    /// MCP servers the turn could not use, before the model runs:
    /// rejected credentials (the user signs in again) and other failures.
    McpServersUnavailable {
        needs_auth: Vec<McpServerRef>,
        unreachable: Vec<String>,
    },
    /// MCP servers that connected for the turn (their ids).
    McpServersConnected {
        server_ids: Vec<String>,
    },
    /// A server rejected the credentials during a call; its connection is
    /// dropped and the user signs in again.
    McpAuthFailed {
        server_id: String,
        server_name: String,
    },
    /// A server reported progress on a call.
    McpProgress {
        server: String,
        tool: String,
        progress: f64,
        total: Option<f64>,
        message: Option<String>,
    },
    /// The model asked the user (`ask_user`): show `request` and answer
    /// through `ChatShellSession::answer_ask_user` with `request_id`.
    AskUserRequested {
        request_id: String,
        request: crate::ask_user::AskUserRequest,
    },
    /// The request is over (answered, or the turn stopped waiting); drop
    /// its sheet if it is still shown.
    AskUserClosed {
        request_id: String,
    },
}

/// An MCP server by id and name.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct McpServerRef {
    pub id: String,
    pub name: String,
}

/// Receives a turn's events on a runtime thread; hop to the UI thread as
/// needed. Must not block.
#[uniffi::export(with_foreign)]
pub trait TurnListener: Send + Sync {
    fn on_event(&self, event: TurnEvent);
}

fn failure(error: core::AgentError) -> TurnEvent {
    let kind = match &error {
        core::AgentError::MissingApiKey(_) => TurnFailureKind::MissingApiKey,
        core::AgentError::SignInRequired(_) => TurnFailureKind::SignInRequired,
        core::AgentError::MissingUserMessage => TurnFailureKind::MissingUserMessage,
        core::AgentError::InvalidProvider(_) => TurnFailureKind::InvalidProvider,
        core::AgentError::Provider(_) => TurnFailureKind::Provider,
        core::AgentError::Cancelled => TurnFailureKind::Cancelled,
        core::AgentError::ConsumerClosed => TurnFailureKind::ConsumerClosed,
    };
    let message = match error {
        core::AgentError::Provider(message) | core::AgentError::InvalidProvider(message) => message,
        core::AgentError::SignInRequired(provider) => provider.to_string(),
        other => other.to_string(),
    };
    TurnEvent::Failed { kind, message }
}

fn auto_mode(resolution: AutoModeResolution) -> TurnEvent {
    TurnEvent::AutoModeResolved {
        eligibility: AutoReviewEligibility {
            eligible: resolution.eligible,
            cause: resolution.cause,
            reason: resolution.reason,
            judge: resolution.judge,
        },
    }
}

impl TurnEvent {
    /// The core stream event this is, for a recorder; `None` for gate,
    /// terminal and recording events.
    pub(crate) fn request_event(&self) -> Option<RequestEvent> {
        Some(match self.clone() {
            Self::TextDelta { text } => RequestEvent::Turn(CoreTurnEvent::TextDelta { text }),
            Self::ReasoningDelta { text } => {
                RequestEvent::Turn(CoreTurnEvent::ReasoningDelta { text })
            }
            Self::ToolCallQueued {
                id,
                call_id,
                name,
                arguments_json,
            } => RequestEvent::Turn(CoreTurnEvent::ToolCallQueued {
                id,
                call_id,
                name,
                arguments_json,
            }),
            Self::ToolCallRunning { id } => RequestEvent::ToolCallRunning { id },
            Self::ToolCallFinished { id, duration_ms } => {
                RequestEvent::ToolCallFinished { id, duration_ms }
            }
            Self::ToolCallProgress {
                id,
                message,
                fraction,
            } => RequestEvent::ToolCallProgress {
                id,
                message,
                fraction,
            },
            Self::ToolCallCompleted { id, output } => {
                RequestEvent::Turn(CoreTurnEvent::ToolCallCompleted { id, output })
            }
            Self::Image { data_url } => RequestEvent::Turn(CoreTurnEvent::Image { data_url }),
            _ => return None,
        })
    }

    /// The settled turn a `Finished` event reports; `None` otherwise.
    pub(crate) fn turn_result(&self) -> Option<chatshell_agent_core::conversation::TurnResult> {
        match self.clone() {
            Self::Finished {
                content,
                reasoning,
                input_tokens,
                output_tokens,
                cancelled,
                output_limited,
                interrupted,
                speed,
            } => Some(chatshell_agent_core::conversation::TurnResult {
                content,
                reasoning,
                usage: chatshell_agent_core::conversation::TurnUsage {
                    input_tokens,
                    output_tokens,
                },
                speed: speed.map(Into::into),
                cancelled,
                output_limited,
                interrupted,
            }),
            _ => None,
        }
    }

    /// A session event for the host; `None` for gate events it does not use.
    fn from_session(event: SessionEvent) -> Option<Self> {
        Some(match event {
            SessionEvent::AutoMode(resolution) => auto_mode(resolution),
            SessionEvent::Gate(event) => return gate_event(event),
            other => other.into(),
        })
    }
}

impl From<SessionEvent> for TurnEvent {
    fn from(event: SessionEvent) -> Self {
        match event {
            SessionEvent::AutoMode(resolution) => auto_mode(resolution),
            SessionEvent::Gate(_) => unreachable!("gate events map through from_session"),
            SessionEvent::Request(RequestEvent::Turn(event)) => match event {
                CoreTurnEvent::TextDelta { text } => Self::TextDelta { text },
                CoreTurnEvent::ReasoningDelta { text } => Self::ReasoningDelta { text },
                CoreTurnEvent::ToolCallQueued {
                    id,
                    call_id,
                    name,
                    arguments_json,
                } => Self::ToolCallQueued {
                    id,
                    call_id,
                    name,
                    arguments_json,
                },
                CoreTurnEvent::ToolCallCompleted { id, output } => {
                    Self::ToolCallCompleted { id, output }
                }
                CoreTurnEvent::Image { data_url } => Self::Image { data_url },
            },
            SessionEvent::Request(RequestEvent::ToolCallRunning { id }) => {
                Self::ToolCallRunning { id }
            }
            SessionEvent::Request(RequestEvent::ToolCallFinished { id, duration_ms }) => {
                Self::ToolCallFinished { id, duration_ms }
            }
            SessionEvent::Request(RequestEvent::ToolCallProgress {
                id,
                message,
                fraction,
            }) => Self::ToolCallProgress {
                id,
                message,
                fraction,
            },
            SessionEvent::Finished(result) => Self::Finished {
                content: result.content,
                reasoning: result.reasoning,
                input_tokens: result.usage.input_tokens,
                output_tokens: result.usage.output_tokens,
                cancelled: result.cancelled,
                output_limited: result.output_limited,
                interrupted: result.interrupted,
                speed: result.speed.map(Into::into),
            },
            SessionEvent::Failed(error) => failure(error),
            SessionEvent::Recorded(recorded) => Self::ReplyRecorded {
                discarded: recorded.discarded,
                tokens: recorded.tokens,
                error: recorded.error,
            },
            SessionEvent::Mcp(event) => mcp_event(event),
            SessionEvent::AskUser(AskUserEvent::Requested {
                request_id,
                request,
            }) => Self::AskUserRequested {
                request_id,
                request: request.into(),
            },
            SessionEvent::AskUser(AskUserEvent::Closed { request_id }) => {
                Self::AskUserClosed { request_id }
            }
        }
    }
}

fn mcp_event(event: chatshell_agent_core::conversation::mcp::McpTurnEvent) -> TurnEvent {
    use chatshell_agent_core::conversation::mcp::McpTurnEvent;
    match event {
        McpTurnEvent::Waiting { server_names } => TurnEvent::McpServersWaiting { server_names },
        McpTurnEvent::Settled { server_name } => TurnEvent::McpServerSettled { server_name },
        McpTurnEvent::Unavailable {
            needs_auth,
            unreachable,
        } => TurnEvent::McpServersUnavailable {
            needs_auth: needs_auth
                .into_iter()
                .map(|(id, name)| McpServerRef { id, name })
                .collect(),
            unreachable,
        },
        McpTurnEvent::Connected { server_ids } => TurnEvent::McpServersConnected { server_ids },
        McpTurnEvent::AuthFailed {
            server_id,
            server_name,
        } => TurnEvent::McpAuthFailed {
            server_id,
            server_name,
        },
        McpTurnEvent::Progress {
            server,
            tool,
            progress,
            total,
            message,
        } => TurnEvent::McpProgress {
            server,
            tool,
            progress,
            total,
            message,
        },
    }
}

impl From<TurnRequest> for CoreTurnRequest {
    fn from(value: TurnRequest) -> Self {
        Self {
            provider: value.provider.into(),
            model: value.model,
            messages: value.messages.into_iter().map(Into::into).collect(),
            parameters: value.parameters.into(),
            platform_tools: value
                .platform_tools
                .into_iter()
                .map(|tool| core::ClientToolDefinition {
                    name: tool.name,
                    description: tool.description,
                    parameters_json: tool.parameters_json,
                })
                .collect(),
            max_turns: (value.max_turns as usize).max(1),
            stream_errors: chatshell_agent_core::conversation::StreamErrors::Log,
            ask_user: value.ask_user,
            web: Default::default(),
            read: None,
        }
    }
}

/// What core resolved for a turn named by its conversation.
struct ResolvedTurn {
    tools: core::store::turn_tools::TurnTools,
    /// Builtin ids the device runs but the turn does not offer.
    withheld: Vec<String>,
    /// `None` when the store could not be read: the host's mode stands.
    mode: Option<core::store::models::PermissionMode>,
}

impl ResolvedTurn {
    /// Offers no tools; the host's permission mode stands.
    fn nothing(conversation: &TurnConversation) -> Self {
        Self {
            tools: Default::default(),
            withheld: conversation.supported_tool_ids.clone(),
            mode: None,
        }
    }

    fn offers(&self, tool_id: &str) -> bool {
        self.tools.offers(tool_id)
    }

    fn apply(&self, request: &mut TurnRequest) {
        use core::store::tools::{BUILTIN_ASK_USER_ID, mobile_tool_name};
        request.mcp_server_ids = self.tools.mcp_server_ids.clone();
        request.skill_ids = self.tools.skill_ids.clone();
        request.ask_user = request.ask_user && self.offers(BUILTIN_ASK_USER_ID);
        let withheld: Vec<&str> = self
            .withheld
            .iter()
            .filter_map(|id| mobile_tool_name(id))
            .collect();
        request
            .platform_tools
            .retain(|tool| !withheld.contains(&tool.name.as_str()));
        if let (Some(permission), Some(mode)) = (request.permission.as_mut(), self.mode) {
            permission.mode = mode.into();
        }
    }

    fn apply_web(&self, web: &mut core::tools::web::WebTools) {
        use core::store::tools::{BUILTIN_WEB_FETCH_ID, BUILTIN_WEB_SEARCH_ID};
        if !self.offers(BUILTIN_WEB_SEARCH_ID) {
            web.search = None;
        }
        if !self.offers(BUILTIN_WEB_FETCH_ID) {
            web.fetch = None;
        }
    }
}

/// The conversation's tools by the shared rule, and its permission mode
/// (pinned on a conversation that never chose one). A store that cannot
/// be read offers no tools.
fn resolve_conversation_turn(
    store: &crate::store::ChatShellStore,
    conversation: &TurnConversation,
) -> ResolvedTurn {
    use core::store::turn_tools::ToolSupport;
    use core::tools::skill::SkillCatalogEntry;
    let db = store.db();
    let conversation_for_fallback = conversation.clone();
    let conversation = conversation.clone();
    let result = crate::store::blocking(async move {
        let tools = db
            .turn_tools(
                &conversation.conversation_id,
                conversation.assistant_id.as_deref(),
                ToolSupport {
                    builtin_tool_ids: Some(&conversation.supported_tool_ids),
                    supports_tool_use: conversation.supports_tool_use,
                },
                |skill| SkillCatalogEntry::stored(skill).is_some(),
            )
            .await?;
        let mode = db.turn_permission_mode(&conversation.conversation_id).await;
        let withheld = conversation
            .supported_tool_ids
            .iter()
            .filter(|id| !tools.offers(id))
            .cloned()
            .collect();
        Ok(ResolvedTurn {
            tools,
            withheld,
            mode: Some(mode),
        })
    });
    match result {
        Ok(resolved) => {
            if !resolved.tools.unsupported_skills.is_empty() {
                tracing::info!(
                    "Skills needing tools this device cannot run (skipped): {}",
                    resolved.tools.unsupported_skills.join(", ")
                );
            }
            resolved
        }
        Err(e) => {
            tracing::error!("Resolving the turn's tools failed: {e:?}");
            ResolvedTurn::nothing(&conversation_for_fallback)
        }
    }
}

/// A host's entry point for running turns. Keep one for the app: it holds
/// what outlives a turn (open prompts, chat grants, auto-review state).
#[derive(uniffi::Object)]
pub struct ChatShellSession {
    inner: CoreSession,
}

#[uniffi::export]
impl ChatShellSession {
    #[uniffi::constructor]
    #[allow(clippy::new_without_default)]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: CoreSession::new(RUNTIME.handle().clone()),
        })
    }

    /// Start a turn; `platform_tools` runs the request's platform tools,
    /// `mcp` connects the request's MCP servers (core runs their tools),
    /// `skills` serves the request's skills, `web` offers core's
    /// `web_search` and `web_fetch` tools, `read` offers core's `read` tool
    /// over the conversation's attachments, and events arrive on `listener`
    /// (text and reasoning deltas joined per frame, see `delta_batch`). With
    /// `reply`, the turn saves its reply as it runs and reports
    /// `ReplyRecorded` before its terminal event. With `store` and a
    /// request that names its conversation, core resolves the turn's tools
    /// and permission mode from the store (see `TurnRequest.conversation`).
    /// Returns once the turn's servers, skills and mode are read (store
    /// reads only: call it off the main thread, like every store call); the
    /// turn itself runs in the background.
    #[allow(clippy::too_many_arguments)]
    pub fn start_turn(
        &self,
        request: TurnRequest,
        platform_tools: Arc<dyn PlatformTools>,
        mcp: Option<Arc<crate::mcp_manager::McpManager>>,
        skills: Option<Arc<crate::skills::SkillLibrary>>,
        reply: Option<Arc<crate::store::ReplyRecording>>,
        web: Option<Arc<crate::web::WebTools>>,
        read: Option<Arc<crate::attachment_reader::AttachmentReader>>,
        store: Option<Arc<crate::store::ChatShellStore>>,
        listener: Arc<dyn TurnListener>,
    ) -> Arc<TurnHandle> {
        let mut request = request;
        // A request that names its conversation passes everything the
        // device can run; without the store to resolve it, offer nothing.
        let resolved = request
            .conversation
            .as_ref()
            .map(|conversation| match &store {
                Some(store) => resolve_conversation_turn(store, conversation),
                None => {
                    tracing::error!("A turn named its conversation without the store");
                    ResolvedTurn::nothing(conversation)
                }
            });
        if let Some(resolved) = &resolved {
            resolved.apply(&mut request);
        }
        let permission = request.permission.clone().map(Into::into);
        let recorder = reply.as_ref().and_then(|reply| reply.take());
        let turn_mcp = match &mcp {
            Some(manager) if !request.mcp_server_ids.is_empty() => {
                Some(manager.turn_mcp(request.mcp_server_ids.clone()))
            }
            _ => None,
        };
        let turn_skills = match &skills {
            Some(library) if !request.skill_ids.is_empty() => {
                Some(library.turn_skills(request.skill_ids.clone()))
            }
            _ => None,
        };
        let events = crate::delta_batch::DeltaBatcher::new(
            listener,
            self.inner.runtime().clone(),
            crate::delta_batch::DELTA_WINDOW,
        );
        let mut request: CoreTurnRequest = request.into();
        if let Some(web) = &web {
            request.web = web.turn_tools();
        }
        if let Some(resolved) = &resolved {
            resolved.apply_web(&mut request.web);
        }
        request.read = read.map(|reader| reader.tool());
        let handle = self.inner.start_recorded_turn(
            request,
            permission,
            Some(Arc::new(ForeignExecutor(platform_tools))),
            recorder,
            turn_mcp,
            turn_skills,
            Arc::new(move |event: SessionEvent| {
                if let Some(reply) = &reply {
                    match &event {
                        SessionEvent::Recorded(recorded) => {
                            reply.mark_saved(crate::store::RecordedReplyInfo {
                                discarded: recorded.discarded,
                                tokens: recorded.tokens,
                                error: recorded.error.clone(),
                            })
                        }
                        // Ended unrecorded (the recorder stopped): nothing to wait for.
                        SessionEvent::Finished(_) | SessionEvent::Failed(_) => {
                            reply.mark_saved(crate::store::RecordedReplyInfo {
                                discarded: false,
                                tokens: None,
                                error: None,
                            })
                        }
                        _ => {}
                    }
                }
                if let Some(event) = TurnEvent::from_session(event) {
                    events.push(event);
                }
            }),
        );
        Arc::new(TurnHandle { inner: handle })
    }

    /// Answer an `ask_user` request (`AskUserRequested`). `false` when it is
    /// unknown or already closed.
    pub fn answer_ask_user(
        &self,
        request_id: String,
        outcome: crate::ask_user::AskUserOutcome,
    ) -> bool {
        self.inner.answer_ask_user(&request_id, outcome.into())
    }

    /// Answer a prompt. `false` when it is unknown or already closed.
    pub fn answer_approval(&self, request_id: String, choice: ApprovalChoice) -> bool {
        let decision = match choice {
            ApprovalChoice::AllowOnce => ApprovalDecision::AllowOnce,
            ApprovalChoice::AllowInChat => ApprovalDecision::AllowSession,
            ApprovalChoice::Deny => ApprovalDecision::Deny,
        };
        self.inner.gate().answer(
            &request_id,
            ApprovalAnswer {
                decision,
                remember: false,
            },
        )
    }

    /// Run a denied call anyway: its next identical call runs once without
    /// a judgment. `false` when the denial is unknown or already used.
    pub fn arm_run_anyway(&self, conversation_id: String, decision_id: String) -> bool {
        self.inner
            .gate()
            .arm_override(&conversation_id, &decision_id)
            .is_some()
    }

    /// Forget a deleted conversation's chat grants and auto-review state.
    pub fn forget_conversation(&self, conversation_id: String) {
        self.inner.gate().forget_conversation(&conversation_id);
    }

    /// How `Auto` resolves for `judge`: probed once per model for this
    /// session (concurrent callers share the probe). `recheck` drops the
    /// cached result first (the user changed models or the judge setting).
    pub async fn auto_review_eligibility(
        &self,
        judge: AutoReviewJudge,
        recheck: bool,
    ) -> AutoReviewEligibility {
        let judge: GenerationJudge = judge.into();
        let gate = self.inner.gate().clone();
        let (tx, rx) = tokio::sync::oneshot::channel();
        self.inner.runtime().spawn(async move {
            let cancel = tokio_util::sync::CancellationToken::new();
            let eligibility = gate.eligibility(&judge, recheck, &cancel).await;
            let _ = tx.send(eligibility_record(&judge, &eligibility));
        });
        rx.await.unwrap_or_else(|_| AutoReviewEligibility {
            eligible: false,
            cause: Some("cancelled".to_string()),
            reason: Some("The capability check stopped.".to_string()),
            judge: String::new(),
        })
    }
}

/// Controls one running turn. Dropping it does not cancel the turn.
#[derive(uniffi::Object)]
pub struct TurnHandle {
    inner: CoreTurnHandle,
}

#[uniffi::export]
impl TurnHandle {
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    /// Stop the turn for the app's own reasons (background time ran out,
    /// the app is going away), not the user's: like `cancel`, but a
    /// recorded reply is saved as interrupted, so it can be continued.
    pub fn interrupt(&self) {
        self.inner.interrupt();
    }

    pub fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;
    use crate::MessageRole;

    struct NoTools;
    impl PlatformTools for NoTools {
        fn execute(&self, _call: PlatformToolCall, completion: Arc<ToolCompletion>) {
            completion.fail("unexpected".into());
        }
    }

    struct Collect(Mutex<Vec<TurnEvent>>);
    impl TurnListener for Collect {
        fn on_event(&self, event: TurnEvent) {
            self.0.lock().unwrap().push(event);
        }
    }

    /// Minimal OpenAI-compatible server: answers each POST with the next
    /// scripted SSE body, then closes the connection.
    fn mock_chat_server(bodies: Vec<String>) -> (String, std::thread::JoinHandle<Vec<String>>) {
        use std::io::{BufRead, BufReader, Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let handle = std::thread::spawn(move || {
            let mut requests = Vec::new();
            for body in bodies {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut length = 0usize;
                loop {
                    let mut line = String::new();
                    reader.read_line(&mut line).unwrap();
                    if line == "\r\n" || line.is_empty() {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse().unwrap();
                    }
                }
                let mut request = vec![0u8; length];
                reader.read_exact(&mut request).unwrap();
                requests.push(String::from_utf8_lossy(&request).into_owned());
                let mut stream = stream;
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
                .unwrap();
                stream.flush().unwrap();
            }
            requests
        });
        (url, handle)
    }

    fn sse(chunks: &[serde_json::Value]) -> String {
        let mut body = String::new();
        for chunk in chunks {
            body.push_str(&format!("data: {chunk}\n\n"));
        }
        body.push_str("data: [DONE]\n\n");
        body
    }

    fn chunk(delta: serde_json::Value, finish: Option<&str>) -> serde_json::Value {
        serde_json::json!({
            "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }]
        })
    }

    struct Upper;
    impl PlatformTools for Upper {
        fn execute(&self, call: PlatformToolCall, completion: Arc<ToolCompletion>) {
            std::thread::spawn(move || {
                let args: serde_json::Value = serde_json::from_str(&call.arguments_json).unwrap();
                let text = args["text"].as_str().unwrap_or_default().to_uppercase();
                assert!(completion.progress(Some("Shouting".into()), None));
                assert!(completion.succeed(format!("{}={}", call.id, text)));
            });
        }
    }

    fn wait_finished(handle: &TurnHandle, listener: &Collect) {
        for _ in 0..1000 {
            let done = listener
                .0
                .lock()
                .unwrap()
                .iter()
                .any(|e| matches!(e, TurnEvent::Finished { .. } | TurnEvent::Failed { .. }));
            if handle.is_finished() && done {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        panic!("turn did not finish: {:?}", listener.0.lock().unwrap());
    }

    #[test]
    fn a_turn_runs_a_platform_tool_against_a_live_wire() {
        let (url, server) = mock_chat_server(vec![
            sse(&[
                chunk(
                    serde_json::json!({
                        "role": "assistant",
                        "tool_calls": [{
                            "index": 0, "id": "call_1", "type": "function",
                            "function": { "name": "upper", "arguments": "{\"text\":\"hi\"}" }
                        }]
                    }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("tool_calls")),
            ]),
            sse(&[
                chunk(
                    serde_json::json!({ "role": "assistant", "content": "Result: HI" }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("stop")),
            ]),
        ]);
        let session = ChatShellSession::new();
        let listener = Arc::new(Collect(Mutex::new(Vec::new())));
        let handle = session.start_turn(
            TurnRequest {
                provider: ProviderConfig {
                    provider_type: "custom_openai".into(),
                    api_key: Some("test-key".into()),
                    base_url: Some(url),
                    api_style: Some("chat_completions".into()),
                },
                model: "m".into(),
                messages: vec![ChatMessage {
                    role: MessageRole::User,
                    content: "shout hi".into(),
                    reasoning_content: None,
                    images: vec![],
                    tool_calls: vec![],
                    tool_call_id: None,
                    tool_result_call_id: None,
                }],
                parameters: SamplingParameters::default(),
                platform_tools: vec![ClientToolDefinition {
                    name: "upper".into(),
                    description: "Uppercase text".into(),
                    parameters_json: serde_json::json!({
                        "type": "object",
                        "properties": { "text": { "type": "string" } },
                        "required": ["text"]
                    })
                    .to_string(),
                }],
                max_turns: 8,
                permission: None,
                mcp_server_ids: vec![],
                skill_ids: vec![],
                ask_user: false,
                conversation: None,
            },
            Arc::new(Upper),
            None,
            None,
            None,
            None,
            None,
            None,
            listener.clone(),
        );
        wait_finished(&handle, &listener);
        let requests = server.join().unwrap();

        let events = listener.0.lock().unwrap();
        let names: Vec<&str> = events
            .iter()
            .map(|e| match e {
                TurnEvent::TextDelta { .. } => "text",
                TurnEvent::ReasoningDelta { .. } => "reasoning",
                TurnEvent::ToolCallQueued { .. } => "queued",
                TurnEvent::ToolCallRunning { .. } => "running",
                TurnEvent::ToolCallFinished { .. } => "finished-call",
                TurnEvent::ToolCallProgress { .. } => "progress",
                TurnEvent::ToolCallCompleted { .. } => "completed",
                TurnEvent::Image { .. } => "image",
                TurnEvent::AutoModeResolved { .. } => "auto-mode",
                TurnEvent::ApprovalRequested { .. } => "approval",
                TurnEvent::ApprovalClosed { .. } => "approval-closed",
                TurnEvent::AutoReviewDecided { .. } => "auto-review",
                TurnEvent::Finished { .. } => "finished",
                TurnEvent::Failed { .. } => "failed",
                TurnEvent::ReplyRecorded { .. } => "recorded",
                TurnEvent::McpServersWaiting { .. } => "mcp-waiting",
                TurnEvent::McpServerSettled { .. } => "mcp-settled",
                TurnEvent::McpServersUnavailable { .. } => "mcp-unavailable",
                TurnEvent::McpServersConnected { .. } => "mcp-connected",
                TurnEvent::McpAuthFailed { .. } => "mcp-auth-failed",
                TurnEvent::McpProgress { .. } => "mcp-progress",
                TurnEvent::AskUserRequested { .. } => "ask-user",
                TurnEvent::AskUserClosed { .. } => "ask-user-closed",
            })
            .collect();
        assert_eq!(
            names,
            vec![
                "queued",
                "running",
                "progress",
                "finished-call",
                "completed",
                "text",
                "finished"
            ],
            "{events:?}"
        );
        assert!(events.iter().any(|e| matches!(
            e,
            TurnEvent::ToolCallCompleted { id, output } if id == "call_1" && output == "call_1=HI"
        )));
        assert!(matches!(
            events.last(),
            Some(TurnEvent::Finished { content, cancelled: false, interrupted: None, .. })
                if content == "Result: HI"
        ));
        // The follow-up request replays the tool result to the model.
        assert_eq!(requests.len(), 2);
        assert!(requests[1].contains("call_1=HI"), "{}", requests[1]);
    }

    #[test]
    fn a_recorded_turn_saves_its_reply_before_it_ends() {
        let (url, server) = mock_chat_server(vec![
            sse(&[
                chunk(
                    serde_json::json!({
                        "role": "assistant",
                        "content": "Checking.",
                        "tool_calls": [{
                            "index": 0, "id": "call_1", "type": "function",
                            "function": { "name": "upper", "arguments": "{\"text\":\"hi\"}" }
                        }]
                    }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("tool_calls")),
            ]),
            sse(&[
                chunk(
                    serde_json::json!({ "role": "assistant", "content": "Result: HI" }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("stop")),
            ]),
        ]);
        let dir = tempfile::tempdir().unwrap();
        let store = crate::store::open_chat_shell_store(
            dir.path().join("t.db").to_string_lossy().into_owned(),
        )
        .unwrap();
        let conversation = store.create_conversation(None, "c".into()).unwrap();
        let user = store
            .create_message(crate::store::NewMessage {
                id: None,
                conversation_id: conversation.id.clone(),
                parent_id: None,
                sender_type: "user".into(),
                sender_id: None,
                content: "shout hi".into(),
                tokens: None,
            })
            .unwrap();
        let reply = store
            .create_message(crate::store::NewMessage {
                id: None,
                conversation_id: conversation.id.clone(),
                parent_id: Some(user.id.clone()),
                sender_type: "model".into(),
                sender_id: None,
                content: String::new(),
                tokens: None,
            })
            .unwrap();

        let session = ChatShellSession::new();
        let listener = Arc::new(Collect(Mutex::new(Vec::new())));
        let handle = session.start_turn(
            TurnRequest {
                provider: ProviderConfig {
                    provider_type: "custom_openai".into(),
                    api_key: Some("test-key".into()),
                    base_url: Some(url),
                    api_style: Some("chat_completions".into()),
                },
                model: "m".into(),
                messages: vec![ChatMessage {
                    role: MessageRole::User,
                    content: "shout hi".into(),
                    reasoning_content: None,
                    images: vec![],
                    tool_calls: vec![],
                    tool_call_id: None,
                    tool_result_call_id: None,
                }],
                parameters: SamplingParameters::default(),
                platform_tools: vec![ClientToolDefinition {
                    name: "upper".into(),
                    description: "Uppercase text".into(),
                    parameters_json: serde_json::json!({
                        "type": "object",
                        "properties": { "text": { "type": "string" } },
                        "required": ["text"]
                    })
                    .to_string(),
                }],
                max_turns: 8,
                permission: None,
                mcp_server_ids: vec![],
                skill_ids: vec![],
                ask_user: false,
                conversation: None,
            },
            Arc::new(Upper),
            None,
            None,
            Some(store.record_reply(reply.id.clone())),
            None,
            None,
            None,
            listener.clone(),
        );
        wait_finished(&handle, &listener);
        server.join().unwrap();

        let events = listener.0.lock().unwrap();
        let n = events.len();
        assert!(
            matches!(
                events[n - 2],
                TurnEvent::ReplyRecorded {
                    discarded: false,
                    ..
                }
            ),
            "{events:?}"
        );
        assert!(matches!(events[n - 1], TurnEvent::Finished { .. }));
        // The terminal event follows the last write: the reply reads back whole.
        let saved = store.find_message(reply.id.clone()).unwrap().unwrap();
        assert_eq!(saved.content, "Checking.Result: HI");
        let db = store.database();
        let calls = crate::RUNTIME
            .block_on(db.reply_tool_calls(&reply.id))
            .unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].status, "success");
        // The provider's `call_1` is reported, run and saved under one row id.
        let row_id = calls[0].id.clone();
        assert_ne!(row_id, "call_1");
        assert_eq!(calls[0].tool_output, Some(format!("{row_id}=HI")));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, TurnEvent::ToolCallProgress { .. })),
            "{events:?}"
        );
        for event in events.iter() {
            match event {
                TurnEvent::ToolCallQueued { id, .. }
                | TurnEvent::ToolCallRunning { id }
                | TurnEvent::ToolCallFinished { id, .. }
                | TurnEvent::ToolCallProgress { id, .. }
                | TurnEvent::ToolCallCompleted { id, .. } => assert_eq!(id, &row_id),
                _ => {}
            }
        }
        let (_, blocks) = crate::RUNTIME
            .block_on(db.reply_process_text(&reply.id))
            .unwrap();
        let blocks: Vec<_> = blocks
            .iter()
            .map(|b| (b.content.as_str(), b.display_order))
            .collect();
        assert_eq!(blocks, vec![("Checking.", 0), ("Result: HI", 2)]);
    }

    #[test]
    fn a_misconfigured_turn_fails_through_the_listener() {
        let session = ChatShellSession::new();
        let listener = Arc::new(Collect(Mutex::new(Vec::new())));
        let handle = session.start_turn(
            TurnRequest {
                provider: ProviderConfig {
                    provider_type: "anthropic".into(),
                    api_key: None,
                    base_url: None,
                    api_style: None,
                },
                model: "m".into(),
                messages: vec![ChatMessage {
                    role: MessageRole::User,
                    content: "hi".into(),
                    reasoning_content: None,
                    images: vec![],
                    tool_calls: vec![],
                    tool_call_id: None,
                    tool_result_call_id: None,
                }],
                parameters: SamplingParameters {
                    temperature: None,
                    max_tokens: None,
                    additional_params_json: None,
                    reasoning_level: None,
                },
                platform_tools: vec![],
                max_turns: 8,
                permission: None,
                mcp_server_ids: vec![],
                skill_ids: vec![],
                ask_user: false,
                conversation: None,
            },
            Arc::new(NoTools),
            None,
            None,
            None,
            None,
            None,
            None,
            listener.clone(),
        );
        for _ in 0..200 {
            if handle.is_finished() && !listener.0.lock().unwrap().is_empty() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let events = listener.0.lock().unwrap();
        assert_eq!(events.len(), 1, "{events:?}");
        assert!(matches!(
            events[0],
            TurnEvent::Failed {
                kind: TurnFailureKind::MissingApiKey,
                ..
            }
        ));
    }

    /// Records the platform calls it runs and answers `ok`.
    struct Recording(Mutex<Vec<String>>);
    impl PlatformTools for Recording {
        fn execute(&self, call: PlatformToolCall, completion: Arc<ToolCompletion>) {
            self.0.lock().unwrap().push(call.name);
            completion.succeed("ok".into());
        }
    }

    /// Answers every prompt with `choice` through the session.
    struct Answering {
        session: Mutex<Option<Arc<ChatShellSession>>>,
        choice: ApprovalChoice,
        events: Mutex<Vec<TurnEvent>>,
    }
    impl TurnListener for Answering {
        fn on_event(&self, event: TurnEvent) {
            if let TurnEvent::ApprovalRequested { request } = &event {
                let session = self.session.lock().unwrap().clone().unwrap();
                let id = request.request_id.clone();
                let choice = self.choice;
                // Answer from another thread, as a UI would.
                std::thread::spawn(move || assert!(session.answer_approval(id, choice)));
            }
            self.events.lock().unwrap().push(event);
        }
    }

    fn gated_turn(choice: ApprovalChoice) -> (Vec<TurnEvent>, Vec<String>, Vec<String>) {
        let mcp_call = serde_json::json!({
            "server": "docs", "tool": "update", "arguments": { "id": 1 }
        })
        .to_string();
        let (url, server) = mock_chat_server(vec![
            sse(&[
                chunk(
                    serde_json::json!({
                        "role": "assistant",
                        "tool_calls": [{
                            "index": 0, "id": "call_1", "type": "function",
                            "function": { "name": "mcp_tool_use", "arguments": mcp_call }
                        }]
                    }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("tool_calls")),
            ]),
            sse(&[
                chunk(
                    serde_json::json!({ "role": "assistant", "content": "Done" }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("stop")),
            ]),
        ]);
        let session = ChatShellSession::new();
        let listener = Arc::new(Answering {
            session: Mutex::new(Some(session.clone())),
            choice,
            events: Mutex::new(Vec::new()),
        });
        let tools = Arc::new(Recording(Mutex::new(Vec::new())));
        let handle = session.start_turn(
            TurnRequest {
                provider: ProviderConfig {
                    provider_type: "custom_openai".into(),
                    api_key: Some("test-key".into()),
                    base_url: Some(url),
                    api_style: Some("chat_completions".into()),
                },
                model: "m".into(),
                messages: vec![ChatMessage {
                    role: MessageRole::User,
                    content: "update doc 1".into(),
                    reasoning_content: None,
                    images: vec![],
                    tool_calls: vec![],
                    tool_call_id: None,
                    tool_result_call_id: None,
                }],
                parameters: SamplingParameters {
                    temperature: None,
                    max_tokens: None,
                    additional_params_json: None,
                    reasoning_level: None,
                },
                platform_tools: vec![ClientToolDefinition {
                    name: "mcp_tool_use".into(),
                    description: "Call an MCP tool".into(),
                    parameters_json: serde_json::json!({ "type": "object" }).to_string(),
                }],
                max_turns: 8,
                permission: Some(TurnPermission {
                    conversation_id: "conv-gated".into(),
                    mode: ApprovalMode::Ask,
                    mcp_tool_hints: vec![],
                    mcp_servers: vec!["docs".into()],
                    judge: None,
                    history: vec![],
                }),
                mcp_server_ids: vec![],
                skill_ids: vec![],
                ask_user: false,
                conversation: None,
            },
            tools.clone(),
            None,
            None,
            None,
            None,
            None,
            None,
            listener.clone(),
        );
        for _ in 0..1000 {
            let done = listener
                .events
                .lock()
                .unwrap()
                .iter()
                .any(|e| matches!(e, TurnEvent::Finished { .. } | TurnEvent::Failed { .. }));
            if handle.is_finished() && done {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        // Break the session <-> listener cycle.
        listener.session.lock().unwrap().take();
        let requests = server.join().unwrap();
        let events = listener.events.lock().unwrap().clone();
        let ran = tools.0.lock().unwrap().clone();
        (events, ran, requests)
    }

    /// Answers every `ask_user` request with option `o2` through the session.
    struct AnsweringQuestions {
        session: Mutex<Option<Arc<ChatShellSession>>>,
        events: Mutex<Vec<TurnEvent>>,
    }
    impl TurnListener for AnsweringQuestions {
        fn on_event(&self, event: TurnEvent) {
            if let TurnEvent::AskUserRequested {
                request_id,
                request,
            } = &event
            {
                let session = self.session.lock().unwrap().clone().unwrap();
                let id = request_id.clone();
                let question_id = request.questions[0].id.clone();
                // Answer from another thread, as a UI would.
                std::thread::spawn(move || {
                    assert!(session.answer_ask_user(
                        id,
                        crate::ask_user::AskUserOutcome::Answered {
                            answers: vec![crate::ask_user::AskUserAnswer {
                                question_id,
                                selected: vec!["o2".into()],
                                text: None,
                            }],
                        },
                    ))
                });
            }
            self.events.lock().unwrap().push(event);
        }
    }

    #[test]
    fn core_asks_the_user_and_hands_the_answer_to_the_model() {
        let ask = serde_json::json!({
            "questions": [{ "id": "color", "question": "Which color?",
                "options": [{ "label": "Red" }, { "label": "Blue" }] }]
        })
        .to_string();
        let (url, server) = mock_chat_server(vec![
            sse(&[
                chunk(
                    serde_json::json!({
                        "role": "assistant",
                        "tool_calls": [{
                            "index": 0, "id": "call_1", "type": "function",
                            "function": { "name": "ask_user", "arguments": ask }
                        }]
                    }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("tool_calls")),
            ]),
            sse(&[
                chunk(
                    serde_json::json!({ "role": "assistant", "content": "Blue it is" }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("stop")),
            ]),
        ]);
        let session = ChatShellSession::new();
        let listener = Arc::new(AnsweringQuestions {
            session: Mutex::new(Some(session.clone())),
            events: Mutex::new(Vec::new()),
        });
        let handle = session.start_turn(
            TurnRequest {
                provider: ProviderConfig {
                    provider_type: "custom_openai".into(),
                    api_key: Some("test-key".into()),
                    base_url: Some(url),
                    api_style: Some("chat_completions".into()),
                },
                model: "m".into(),
                messages: vec![ChatMessage {
                    role: MessageRole::User,
                    content: "pick a color with me".into(),
                    reasoning_content: None,
                    images: vec![],
                    tool_calls: vec![],
                    tool_call_id: None,
                    tool_result_call_id: None,
                }],
                parameters: SamplingParameters {
                    temperature: None,
                    max_tokens: None,
                    additional_params_json: None,
                    reasoning_level: None,
                },
                platform_tools: vec![],
                max_turns: 8,
                permission: Some(TurnPermission {
                    conversation_id: "conv-ask".into(),
                    mode: ApprovalMode::Ask,
                    mcp_tool_hints: vec![],
                    mcp_servers: vec![],
                    judge: None,
                    history: vec![],
                }),
                mcp_server_ids: vec![],
                skill_ids: vec![],
                ask_user: true,
                conversation: None,
            },
            Arc::new(Recording(Mutex::new(Vec::new()))),
            None,
            None,
            None,
            None,
            None,
            None,
            listener.clone(),
        );
        for _ in 0..1000 {
            let done = listener
                .events
                .lock()
                .unwrap()
                .iter()
                .any(|e| matches!(e, TurnEvent::Finished { .. } | TurnEvent::Failed { .. }));
            if handle.is_finished() && done {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        listener.session.lock().unwrap().take();
        let requests = server.join().unwrap();
        let events = listener.events.lock().unwrap().clone();

        let (request_id, request) = events
            .iter()
            .find_map(|e| match e {
                TurnEvent::AskUserRequested {
                    request_id,
                    request,
                } => Some((request_id.clone(), request.clone())),
                _ => None,
            })
            .expect("the user was asked");
        assert_eq!(request.questions[0].options[1].label, "Blue");
        assert!(
            events.iter().any(
                |e| matches!(e, TurnEvent::AskUserClosed { request_id: id } if *id == request_id)
            ),
            "{events:?}"
        );
        // Never gated: no approval prompt in Ask mode.
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, TurnEvent::ApprovalRequested { .. })),
            "{events:?}"
        );
        assert!(matches!(
            events.last(),
            Some(TurnEvent::Finished { content, .. }) if content == "Blue it is"
        ));
        // The first request offered the tool; the follow-up carries the answer.
        assert!(requests[0].contains("\"ask_user\""), "{}", requests[0]);
        assert!(requests[1].contains("Blue"), "{}", requests[1]);
        assert!(requests[1].contains("answered"), "{}", requests[1]);
    }

    /// Serves every results page from another thread, as a WebView would.
    struct DuckDuckGoPages(Mutex<Vec<String>>);
    impl crate::web::ResultsPageLoader for DuckDuckGoPages {
        fn load(
            &self,
            url: String,
            _timeout_secs: u64,
            completion: Arc<crate::web::ResultsPageCompletion>,
        ) {
            self.0.lock().unwrap().push(url);
            std::thread::spawn(move || {
                completion.succeed(
                    r#"<div class="result"><h2 class="result__title"><a class="result__a"
                    href="https://www.rust-lang.org/">Rust</a></h2>
                    <a class="result__snippet">A language.</a></div>"#
                        .into(),
                );
            });
        }
    }

    #[test]
    fn core_runs_web_search_through_the_app_loader() {
        let (url, server) = mock_chat_server(vec![
            sse(&[
                chunk(
                    serde_json::json!({
                        "role": "assistant",
                        "tool_calls": [{
                            "index": 0, "id": "call_1", "type": "function",
                            "function": { "name": "web_search",
                                "arguments": "{\"query\":\"rust\"}" }
                        }]
                    }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("tool_calls")),
            ]),
            sse(&[
                chunk(
                    serde_json::json!({ "role": "assistant", "content": "Found it" }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("stop")),
            ]),
        ]);
        let loader = Arc::new(DuckDuckGoPages(Mutex::new(Vec::new())));
        let web = crate::web::WebTools::new(
            Some(crate::web::WebSearchSettings {
                preferred: crate::web::SearchEngine::DuckDuckGo,
                max_results: 5,
                timeout_secs: 5,
            }),
            Some(loader.clone()),
            None,
            None,
        );
        let listener = Arc::new(Collect(Mutex::new(Vec::new())));
        let session = ChatShellSession::new();
        let handle = session.start_turn(
            TurnRequest {
                provider: ProviderConfig {
                    provider_type: "custom_openai".into(),
                    api_key: Some("test-key".into()),
                    base_url: Some(url),
                    api_style: Some("chat_completions".into()),
                },
                model: "m".into(),
                messages: vec![ChatMessage {
                    role: MessageRole::User,
                    content: "search rust".into(),
                    reasoning_content: None,
                    images: vec![],
                    tool_calls: vec![],
                    tool_call_id: None,
                    tool_result_call_id: None,
                }],
                parameters: SamplingParameters {
                    temperature: None,
                    max_tokens: None,
                    additional_params_json: None,
                    reasoning_level: None,
                },
                platform_tools: vec![],
                max_turns: 8,
                permission: None,
                mcp_server_ids: vec![],
                skill_ids: vec![],
                ask_user: false,
                conversation: None,
            },
            Arc::new(NoTools),
            None,
            None,
            None,
            Some(web),
            None,
            None,
            listener.clone(),
        );
        for _ in 0..1000 {
            if handle.is_finished() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let requests = server.join().unwrap();
        let events = listener.0.lock().unwrap().clone();
        assert!(
            matches!(
                events.last(),
                Some(TurnEvent::Finished { content, .. }) if content == "Found it"
            ),
            "{events:?}"
        );
        assert_eq!(
            loader.0.lock().unwrap().as_slice(),
            ["https://html.duckduckgo.com/html/?q=rust"]
        );
        // Core offered the tool and handed the formatted results back.
        assert!(requests[0].contains("\"web_search\""), "{}", requests[0]);
        assert!(!requests[0].contains("\"web_fetch\""), "{}", requests[0]);
        assert!(
            requests[1].contains("https://www.rust-lang.org/"),
            "{}",
            requests[1]
        );
    }

    #[test]
    fn an_allowed_prompt_runs_the_platform_tool() {
        let (events, ran, _) = gated_turn(ApprovalChoice::AllowOnce);
        let request = events
            .iter()
            .find_map(|e| match e {
                TurnEvent::ApprovalRequested { request } => Some(request.clone()),
                _ => None,
            })
            .expect("prompted");
        assert_eq!(request.conversation_id, "conv-gated");
        assert_eq!(request.tool_name, "mcp_tool_use");
        assert_eq!(request.tier, "write");
        let arguments: serde_json::Value = serde_json::from_str(&request.arguments_json).unwrap();
        assert_eq!(arguments["server"], "docs");
        assert_eq!(arguments["tool"], "update");
        assert!(request.offers_chat_grant);
        assert_eq!(ran, vec!["mcp_tool_use".to_string()]);
        assert!(matches!(
            events.last(),
            Some(TurnEvent::Finished { content, .. }) if content == "Done"
        ));
    }

    #[test]
    fn a_denied_prompt_skips_the_tool_and_tells_the_model() {
        let (events, ran, requests) = gated_turn(ApprovalChoice::Deny);
        assert!(
            events
                .iter()
                .any(|e| matches!(e, TurnEvent::ApprovalRequested { .. }))
        );
        assert!(ran.is_empty(), "the denied call never reaches the host");
        assert!(
            requests[1].contains("User denied this tool call"),
            "{}",
            requests[1]
        );
        assert!(matches!(events.last(), Some(TurnEvent::Finished { .. })));
    }
    // ---- MCP through the session's manager ----

    /// An in-process MCP server with one tool, `update`, that records its calls.
    #[derive(Clone, Default)]
    struct DocsServer {
        calls: Arc<Mutex<Vec<String>>>,
    }

    impl rmcp::ServerHandler for DocsServer {
        fn get_info(&self) -> rmcp::model::ServerConfig {
            rmcp::model::ServerConfig::new(
                rmcp::model::ServerCapabilities::builder()
                    .enable_tools()
                    .build(),
            )
        }

        async fn list_tools(
            &self,
            _request: Option<rmcp::model::PaginatedRequestParams>,
            _context: rmcp::service::RequestContext<rmcp::RoleServer>,
        ) -> Result<rmcp::model::ListToolsResult, rmcp::ErrorData> {
            let schema = serde_json::json!({
                "type": "object",
                "properties": { "id": { "type": "integer" } }
            });
            let tool = rmcp::model::Tool::new(
                "update".to_string(),
                "Update a document".to_string(),
                Arc::new(schema.as_object().unwrap().clone()),
            );
            Ok(rmcp::model::ListToolsResult {
                tools: vec![tool],
                ..Default::default()
            })
        }

        async fn call_tool(
            &self,
            request: rmcp::model::CallToolRequestParams,
            _context: rmcp::service::RequestContext<rmcp::RoleServer>,
        ) -> Result<rmcp::model::CallToolResponse, rmcp::ErrorData> {
            self.calls.lock().unwrap().push(request.name.to_string());
            Ok(rmcp::model::CallToolResponse::Complete(
                rmcp::model::CallToolResult::success(vec![rmcp::model::ContentBlock::text(
                    "document 1 updated",
                )]),
            ))
        }
    }

    struct PlainSealer;
    impl crate::mcp_manager::McpTokenSealer for PlainSealer {
        fn seal_token(
            &self,
            plaintext: String,
        ) -> Result<String, crate::mcp_manager::McpSealError> {
            Ok(plaintext)
        }
        fn open_token(&self, sealed: String) -> Result<String, crate::mcp_manager::McpSealError> {
            Ok(sealed)
        }
    }

    #[derive(Default)]
    struct Events(Mutex<Vec<TurnEvent>>);
    impl TurnListener for Events {
        fn on_event(&self, event: TurnEvent) {
            self.0.lock().unwrap().push(event);
        }
    }

    #[test]
    fn core_runs_the_turns_mcp_tools_through_the_manager() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::store::open_chat_shell_store(
            dir.path().join("app.db").to_str().unwrap().to_string(),
        )
        .unwrap();
        let now = "2026-01-01T00:00:00Z".to_string();
        store
            .put_mcp_tool(crate::store::StoredTool {
                id: "srv-docs".into(),
                name: "docs".into(),
                tool_type: "mcp".into(),
                endpoint: Some("http://127.0.0.1:9/mcp".into()),
                config: Some(r#"{"transport":"http"}"#.into()),
                description: None,
                is_enabled: Some(true),
                auth_token: None,
                created_at: now.clone(),
                updated_at: now,
            })
            .unwrap();
        let manager = crate::mcp_manager::McpManager::new(
            store.clone(),
            Arc::new(PlainSealer),
            None,
            dir.path().join("mcp-tools").to_string_lossy().into_owned(),
        );
        let docs = DocsServer::default();
        {
            let inner = manager.inner.clone();
            let db = manager.db.clone();
            let docs = docs.clone();
            crate::RUNTIME.block_on(async move {
                let row = db.get_tool("srv-docs").await.unwrap();
                inner.connect_in_process(&row, docs).await.unwrap();
            });
        }

        let mcp_call = serde_json::json!({
            "server": "docs", "tool": "update", "arguments": { "id": 1 }
        })
        .to_string();
        let (url, server) = mock_chat_server(vec![
            sse(&[
                chunk(
                    serde_json::json!({
                        "role": "assistant",
                        "tool_calls": [{
                            "index": 0, "id": "call_1", "type": "function",
                            "function": { "name": "mcp_tool_use", "arguments": mcp_call }
                        }]
                    }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("tool_calls")),
            ]),
            sse(&[
                chunk(
                    serde_json::json!({ "role": "assistant", "content": "Done" }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("stop")),
            ]),
        ]);
        let session = ChatShellSession::new();
        let listener = Arc::new(Events::default());
        let handle = session.start_turn(
            TurnRequest {
                provider: ProviderConfig {
                    provider_type: "custom_openai".into(),
                    api_key: Some("test-key".into()),
                    base_url: Some(url),
                    api_style: Some("chat_completions".into()),
                },
                model: "m".into(),
                messages: vec![ChatMessage {
                    role: MessageRole::User,
                    content: "update doc 1".into(),
                    reasoning_content: None,
                    images: vec![],
                    tool_calls: vec![],
                    tool_call_id: None,
                    tool_result_call_id: None,
                }],
                parameters: SamplingParameters {
                    temperature: None,
                    max_tokens: None,
                    additional_params_json: None,
                    reasoning_level: None,
                },
                platform_tools: vec![],
                max_turns: 8,
                permission: Some(TurnPermission {
                    conversation_id: "conv-mcp".into(),
                    mode: ApprovalMode::Yolo,
                    mcp_tool_hints: vec![],
                    mcp_servers: vec![],
                    judge: None,
                    history: vec![],
                }),
                mcp_server_ids: vec!["srv-docs".into()],
                skill_ids: vec![],
                ask_user: false,
                conversation: None,
            },
            Arc::new(Recording(Mutex::new(Vec::new()))),
            Some(manager),
            None,
            None,
            None,
            None,
            None,
            listener.clone(),
        );
        for _ in 0..1000 {
            let done = listener
                .0
                .lock()
                .unwrap()
                .iter()
                .any(|e| matches!(e, TurnEvent::Finished { .. } | TurnEvent::Failed { .. }));
            if handle.is_finished() && done {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let requests = server.join().unwrap();
        let events = listener.0.lock().unwrap().clone();

        assert_eq!(*docs.calls.lock().unwrap(), vec!["update".to_string()]);
        assert!(
            events.iter().any(|e| matches!(
                e,
                TurnEvent::McpServersConnected { server_ids } if server_ids == &vec!["srv-docs".to_string()]
            )),
            "{events:?}"
        );
        assert!(events.iter().any(|e| matches!(
            e,
            TurnEvent::ToolCallCompleted { output, .. } if output.contains("document 1 updated")
        )));
        assert!(
            requests[0].contains("mcp_schema"),
            "the catalog tool is offered"
        );
        assert!(
            requests[1].contains("document 1 updated"),
            "the result reaches the model"
        );
        assert!(matches!(
            events.last(),
            Some(TurnEvent::Finished { content, .. }) if content == "Done"
        ));
    }
    struct Blobs;
    impl crate::skills::SkillFiles for Blobs {
        fn read(&self, file: crate::skills::SkillFileRef) -> crate::skills::SkillFileRead {
            if file.hash == "h-ref" {
                crate::skills::SkillFileRead::Data {
                    bytes: b"Use the A4 template.".to_vec(),
                }
            } else {
                crate::skills::SkillFileRead::Unavailable
            }
        }
    }

    fn stored_skill(id: &str, name: &str, required: &str) -> crate::store::StoredSkill {
        crate::store::StoredSkill {
            id: id.into(),
            name: name.into(),
            description: Some(format!("{name} helper")),
            source: "user".into(),
            path: name.into(),
            icon: None,
            required_tool_ids: Some(required.into()),
            allow_model_invocation: Some(true),
            allow_user_invocation: Some(true),
            content_hash: None,
            cached_instructions: Some(format!("---\nname: {name}\n---\n{name} steps: read reference.md")),
            is_enabled: Some(true),
            files_manifest: Some(
                r#"[{"path":"SKILL.md","hash":"h-md","size":1},{"path":"reference.md","hash":"h-ref","size":20}]"#
                    .into(),
            ),
            created_at: "2026-12-14T00:00:00Z".into(),
            updated_at: "2026-12-14T00:00:00Z".into(),
            deleted_at: None,
        }
    }

    fn conversation_request(conversation: TurnConversation) -> TurnRequest {
        let definition = |name: &str| ClientToolDefinition {
            name: name.into(),
            description: name.into(),
            parameters_json: "{}".into(),
        };
        TurnRequest {
            provider: ProviderConfig {
                provider_type: "custom_openai".into(),
                api_key: None,
                base_url: None,
                api_style: None,
            },
            model: "m".into(),
            messages: vec![],
            parameters: SamplingParameters::default(),
            platform_tools: vec![definition("web_search"), definition("upper")],
            max_turns: 8,
            permission: Some(TurnPermission {
                conversation_id: conversation.conversation_id.clone(),
                mode: ApprovalMode::Ask,
                mcp_tool_hints: vec![],
                mcp_servers: vec![],
                judge: None,
                history: vec![],
            }),
            mcp_server_ids: vec!["stale".into()],
            skill_ids: vec!["stale".into()],
            ask_user: true,
            conversation: Some(conversation),
        }
    }

    #[test]
    fn a_turn_named_by_its_conversation_takes_its_tools_from_the_store() {
        use chatshell_agent_core::store::tools::{
            BUILTIN_ASK_USER_ID, BUILTIN_WEB_FETCH_ID, BUILTIN_WEB_SEARCH_ID,
        };
        let dir = tempfile::tempdir().unwrap();
        let store = crate::store::open_chat_shell_store(
            dir.path().join("app.db").to_str().unwrap().to_string(),
        )
        .unwrap();
        store
            .set_setting("default_permission_mode".into(), "yolo".into())
            .unwrap();
        let id = store.create_conversation(None, "t".into()).unwrap().id;
        store
            .execute_sql(format!(
                "INSERT INTO conversation_settings (conversation_id, enabled_mcp_server_ids, \
                 enabled_skill_ids, updated_at) \
                 VALUES ('{id}', '[\"{BUILTIN_WEB_FETCH_ID}\"]', '[]', '')"
            ))
            .unwrap();
        let conversation = |supports_tool_use| TurnConversation {
            conversation_id: id.clone(),
            assistant_id: None,
            supported_tool_ids: vec![
                BUILTIN_WEB_SEARCH_ID.into(),
                BUILTIN_WEB_FETCH_ID.into(),
                BUILTIN_ASK_USER_ID.into(),
            ],
            supports_tool_use,
        };
        let fetch_only = || chatshell_agent_core::tools::web::WebTools {
            search: None,
            fetch: Some(chatshell_agent_core::tools::web::WebFetchTool::new(
                Default::default(),
                None,
            )),
        };

        // The conversation offers web_fetch alone.
        let resolved = resolve_conversation_turn(&store, &conversation(None));
        let mut request = conversation_request(conversation(None));
        resolved.apply(&mut request);
        let names: Vec<&str> = request
            .platform_tools
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(names, ["upper"]);
        assert!(!request.ask_user);
        assert!(request.mcp_server_ids.is_empty());
        assert!(request.skill_ids.is_empty());
        // The mode is the default, pinned on the conversation.
        assert_eq!(request.permission.unwrap().mode, ApprovalMode::Yolo);
        store
            .set_setting("default_permission_mode".into(), "ask".into())
            .unwrap();
        assert_eq!(
            store.turn_permission_mode(id.clone()).unwrap(),
            ApprovalMode::Yolo
        );
        let mut web = fetch_only();
        resolved.apply_web(&mut web);
        assert!(web.fetch.is_some());

        // Without the store, nothing is offered.
        let mut request = conversation_request(conversation(None));
        ResolvedTurn::nothing(request.conversation.as_ref().unwrap()).apply(&mut request);
        let names: Vec<&str> = request
            .platform_tools
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        assert_eq!(names, ["upper"]);
        assert!(!request.ask_user && request.mcp_server_ids.is_empty());

        // A model without tool use gets none of them.
        let resolved = resolve_conversation_turn(&store, &conversation(Some(false)));
        let mut web = fetch_only();
        resolved.apply_web(&mut web);
        assert!(web.fetch.is_none());
    }

    #[test]
    fn core_serves_stored_skills_through_the_library() {
        let dir = tempfile::tempdir().unwrap();
        let store = crate::store::open_chat_shell_store(
            dir.path().join("app.db").to_str().unwrap().to_string(),
        )
        .unwrap();
        store
            .put_skill(stored_skill("sk-1", "letters", "[]"))
            .unwrap();
        store
            .put_skill(stored_skill("sk-2", "shell", r#"["builtin-bash"]"#))
            .unwrap();
        let library = crate::skills::SkillLibrary::new(store.clone(), Some(Arc::new(Blobs)));

        // The conversation selects both skills; a phone keeps the one whose
        // required tools it runs (`ChatShellStore.turn_tools`).
        let conversation = store.create_conversation(None, "t".into()).unwrap().id;
        store
            .execute_sql(format!(
                "INSERT INTO conversation_settings (conversation_id, enabled_mcp_server_ids, \
                 enabled_skill_ids, updated_at) \
                 VALUES ('{conversation}', '[]', '[\"sk-1\",\"sk-2\",\"sk-1\"]', '')"
            ))
            .unwrap();
        let resolved = store
            .turn_tools(conversation, None, vec!["builtin-web-search".into()], None)
            .unwrap();
        assert_eq!(resolved.skill_ids, vec!["sk-1".to_string()]);
        assert_eq!(resolved.unsupported_skills, vec!["shell".to_string()]);

        let call = |id: &str, args: serde_json::Value| {
            sse(&[
                chunk(
                    serde_json::json!({
                        "role": "assistant",
                        "tool_calls": [{
                            "index": 0, "id": id, "type": "function",
                            "function": { "name": "skill", "arguments": args.to_string() }
                        }]
                    }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("tool_calls")),
            ])
        };
        let (url, server) = mock_chat_server(vec![
            call("call_1", serde_json::json!({ "name": "letters" })),
            call(
                "call_2",
                serde_json::json!({ "name": "letters", "file": "reference.md" }),
            ),
            sse(&[
                chunk(
                    serde_json::json!({ "role": "assistant", "content": "Done" }),
                    None,
                ),
                chunk(serde_json::json!({}), Some("stop")),
            ]),
        ]);
        let session = ChatShellSession::new();
        let listener = Arc::new(Events::default());
        let handle = session.start_turn(
            TurnRequest {
                provider: ProviderConfig {
                    provider_type: "custom_openai".into(),
                    api_key: Some("test-key".into()),
                    base_url: Some(url),
                    api_style: Some("chat_completions".into()),
                },
                model: "m".into(),
                messages: vec![ChatMessage {
                    role: MessageRole::User,
                    content: "write a letter".into(),
                    reasoning_content: None,
                    images: vec![],
                    tool_calls: vec![],
                    tool_call_id: None,
                    tool_result_call_id: None,
                }],
                parameters: SamplingParameters {
                    temperature: None,
                    max_tokens: None,
                    additional_params_json: None,
                    reasoning_level: None,
                },
                platform_tools: vec![],
                max_turns: 8,
                permission: Some(TurnPermission {
                    conversation_id: "conv-skill".into(),
                    mode: ApprovalMode::Ask,
                    mcp_tool_hints: vec![],
                    mcp_servers: vec![],
                    judge: None,
                    history: vec![],
                }),
                mcp_server_ids: vec![],
                skill_ids: resolved.skill_ids,
                ask_user: false,
                conversation: None,
            },
            Arc::new(Recording(Mutex::new(Vec::new()))),
            None,
            Some(library),
            None,
            None,
            None,
            None,
            listener.clone(),
        );
        for _ in 0..1000 {
            let done = listener
                .0
                .lock()
                .unwrap()
                .iter()
                .any(|e| matches!(e, TurnEvent::Finished { .. } | TurnEvent::Failed { .. }));
            if handle.is_finished() && done {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let requests = server.join().unwrap();
        let events = listener.0.lock().unwrap().clone();

        assert!(
            requests[0].contains("<skill name=\\\"letters\\\">letters helper</skill>"),
            "{}",
            requests[0]
        );
        assert!(
            !requests[0].contains("shell helper"),
            "unsupported skill left out"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                TurnEvent::ToolCallCompleted { id, output }
                    if id == "call_1" && output.contains("letters steps") && output.contains("<file>reference.md</file>")
            )),
            "{events:?}"
        );
        assert!(
            events.iter().any(|e| matches!(
                e,
                TurnEvent::ToolCallCompleted { id, output }
                    if id == "call_2" && output.contains("Use the A4 template.")
            )),
            "{events:?}"
        );
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, TurnEvent::ApprovalRequested { .. })),
            "reading a skill never asks"
        );
        assert!(matches!(
            events.last(),
            Some(TurnEvent::Finished { content, .. }) if content == "Done"
        ));
    }
}
