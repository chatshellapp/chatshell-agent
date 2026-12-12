//! Session-rooted turn API: the shared agent loop runs in Rust, the host
//! executes only its platform tools and observes events.
//!
//! Replaces the `AgentCore` / `Generation` polling pair for hosts that adopt
//! it. Events are pushed through a [`TurnListener`]; host tools reply through
//! a [`ToolCompletion`] object, so no foreign future crosses the boundary.

use std::sync::Arc;

use chatshell_agent_core as core;
use chatshell_agent_core::conversation::TurnEvent as CoreTurnEvent;
use chatshell_agent_core::conversation::platform as core_platform;
use chatshell_agent_core::conversation::request::{RequestEvent, TurnRequest as CoreTurnRequest};
use chatshell_agent_core::conversation::session::{
    Session as CoreSession, SessionEvent, TurnHandle as CoreTurnHandle,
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
    /// Model-call cap for the turn (desktop uses 1000, mobile 8).
    pub max_turns: u32,
}

/// Why a turn failed before producing output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum TurnFailureKind {
    MissingApiKey,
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
    ToolCallCompleted {
        id: String,
        output: String,
    },
    Image {
        data_url: String,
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
    },
    Failed {
        kind: TurnFailureKind,
        message: String,
    },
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
        core::AgentError::MissingUserMessage => TurnFailureKind::MissingUserMessage,
        core::AgentError::InvalidProvider(_) => TurnFailureKind::InvalidProvider,
        core::AgentError::Provider(_) => TurnFailureKind::Provider,
        core::AgentError::Cancelled => TurnFailureKind::Cancelled,
        core::AgentError::ConsumerClosed => TurnFailureKind::ConsumerClosed,
    };
    let message = match error {
        core::AgentError::Provider(message) | core::AgentError::InvalidProvider(message) => message,
        other => other.to_string(),
    };
    TurnEvent::Failed { kind, message }
}

impl From<SessionEvent> for TurnEvent {
    fn from(event: SessionEvent) -> Self {
        match event {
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
            SessionEvent::Finished(result) => Self::Finished {
                content: result.content,
                reasoning: result.reasoning,
                input_tokens: result.usage.input_tokens,
                output_tokens: result.usage.output_tokens,
                cancelled: result.cancelled,
                output_limited: result.output_limited,
                interrupted: result.interrupted,
            },
            SessionEvent::Failed(error) => failure(error),
        }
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
        }
    }
}

/// A host's entry point for running turns.
#[derive(uniffi::Object)]
pub struct ChatShellSession {
    inner: CoreSession,
}

#[uniffi::export]
impl ChatShellSession {
    #[uniffi::constructor]
    pub fn new(platform_tools: Arc<dyn PlatformTools>) -> Arc<Self> {
        Arc::new(Self {
            inner: CoreSession::new(
                RUNTIME.handle().clone(),
                Some(Arc::new(ForeignExecutor(platform_tools))),
            ),
        })
    }

    /// Start a turn; events arrive on `listener`. Returns immediately.
    pub fn start_turn(
        &self,
        request: TurnRequest,
        listener: Arc<dyn TurnListener>,
    ) -> Arc<TurnHandle> {
        let handle = self.inner.start_turn(
            request.into(),
            Arc::new(move |event: SessionEvent| listener.on_event(event.into())),
        );
        Arc::new(TurnHandle { inner: handle })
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

    pub fn is_finished(&self) -> bool {
        self.inner.is_finished()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;
    use crate::{MessageRole, ProviderKind};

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

    #[test]
    fn a_misconfigured_turn_fails_through_the_listener() {
        let session = ChatShellSession::new(Arc::new(NoTools));
        let listener = Arc::new(Collect(Mutex::new(Vec::new())));
        let handle = session.start_turn(
            TurnRequest {
                provider: ProviderConfig {
                    kind: ProviderKind::Anthropic,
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
                },
                platform_tools: vec![],
                max_turns: 8,
            },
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
}
