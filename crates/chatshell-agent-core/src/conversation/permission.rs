//! The approval gate for session turns: the state a host's session keeps
//! across turns (pending approvals, chat grants, auto-review state) and the
//! per-turn assembly of [`PermissionGate`] from a [`TurnPermission`].
//!
//! Prompts and review cards leave through the session observer as
//! [`GateEvent`]s; the host answers prompts with
//! [`SessionGate::answer`]. Desktop builds its gate itself (it adds the
//! workspace, sandbox and bash context) and does not use this module.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::gate::{
    ApprovalAnswer, ApprovalRegistry, GateEnvironment, GrantStore, JudgeProbe, JudgeSession,
    PERMISSION_RESOLVED_EVENT, PermissionEmitter, PermissionGate, effective_mode,
};
use crate::judgment::engine::{Eligibility, JudgeParams, probe_with};
use crate::judgment::host::GenerationJudge;
use crate::judgment::ruleset::Posture;
use crate::judgment::state::{PendingAction, ReviewState};
use crate::judgment::{JailProfile, TranscriptEntry};
use crate::permission::{McpToolHints, PermissionMode};

/// How one turn's tool calls are gated.
#[derive(Debug, Clone)]
pub struct TurnPermission {
    pub conversation_id: String,
    /// The conversation's mode; `auto` runs as `ask` when the judge is
    /// missing or not eligible.
    pub mode: PermissionMode,
    /// Server-declared MCP annotations keyed [`McpToolHints::key`].
    pub mcp_tool_hints: HashMap<String, McpToolHints>,
    /// The MCP servers enabled for the conversation (the judge's posture).
    pub mcp_servers: Vec<String>,
    /// The model that judges in `auto`.
    pub judge: Option<GenerationJudge>,
    /// The judge transcript before this turn, ending with the new user
    /// message.
    pub history: Vec<TranscriptEntry>,
}

/// One gate event for the host: `event` is a gate event name
/// ([`crate::gate::PERMISSION_REQUESTED_EVENT`],
/// [`PERMISSION_RESOLVED_EVENT`], [`crate::gate::AUTO_REVIEW_EVENT`]) and
/// `payload` its JSON payload, the same the desktop frontend receives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateEvent {
    pub event: String,
    pub payload: Value,
}

/// How `auto` resolved for a turn's judge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoModeResolution {
    /// The judge passed the capability probe: calls are judged.
    pub eligible: bool,
    /// Why not, as a stable cause (`unauthorized`, `rateLimited`, ...).
    pub cause: Option<String>,
    /// The technical detail, for diagnostics only.
    pub reason: Option<String>,
    /// The judging model (`provider/model`); empty without a judge.
    pub judge: String,
}

/// What a session keeps across turns for its gates.
#[derive(Default)]
pub struct SessionGate {
    registry: Arc<ApprovalRegistry>,
    grants: GrantStore,
    review: Arc<ReviewState>,
    /// Conversations with a turn in flight: a gate's prompts belong to it.
    active: Mutex<HashMap<String, usize>>,
}

impl SessionGate {
    pub fn new() -> Self {
        Self {
            registry: ApprovalRegistry::new(),
            grants: Arc::new(Mutex::new(HashMap::new())),
            review: ReviewState::new(),
            active: Mutex::new(HashMap::new()),
        }
    }

    pub fn review(&self) -> &Arc<ReviewState> {
        &self.review
    }

    /// Pending approval prompts, for a host that builds its own gates
    /// (desktop's `PermissionGate::with_environment`).
    pub fn registry(&self) -> &Arc<ApprovalRegistry> {
        &self.registry
    }

    /// Chat grants per conversation, for a host that builds its own gates.
    pub fn grants(&self) -> &GrantStore {
        &self.grants
    }

    /// Forget a conversation's chat grants (its approval mode changed).
    pub fn forget_grants(&self, conversation_id: &str) {
        crate::gate::forget_conversation_grants(&self.grants, conversation_id);
    }

    /// Deliver the user's answer to a pending prompt. False when the
    /// request is unknown or already answered.
    pub fn answer(&self, request_id: &str, answer: ApprovalAnswer) -> bool {
        self.registry.answer(request_id, answer)
    }

    /// Arm a one-shot run-anyway override for a denied call.
    pub fn arm_override(&self, conversation_id: &str, decision_id: &str) -> Option<PendingAction> {
        self.review.arm_override(conversation_id, decision_id)
    }

    /// Forget a deleted conversation's grants and auto-review state.
    pub fn forget_conversation(&self, conversation_id: &str) {
        self.grants.lock().unwrap().remove(conversation_id);
        self.review.forget_conversation(conversation_id);
    }

    /// How `auto` resolves for `judge`, probed once per model for this
    /// session (concurrent callers share the probe). `recheck` drops the
    /// cached result first.
    pub async fn eligibility(
        &self,
        judge: &GenerationJudge,
        recheck: bool,
        cancel: &CancellationToken,
    ) -> Eligibility {
        eligibility_of(&self.review, judge, recheck, cancel).await
    }

    /// Build a turn's gate. In `auto` the judge is probed lazily, at the
    /// turn's first tool call whose outcome depends on it (a turn without
    /// one never sends the capability check); how it resolved is reported
    /// through `on_auto_mode` then. Without an eligible judge the turn runs
    /// as `ask`. Gate events go to `emit`.
    pub async fn prepare(
        &self,
        permission: TurnPermission,
        cancel: &CancellationToken,
        emit: Arc<dyn Fn(GateEvent) + Send + Sync>,
        on_auto_mode: impl FnOnce(AutoModeResolution) + Send + 'static,
    ) -> Arc<PermissionGate> {
        self.prepare_recorded(permission, cancel, emit, on_auto_mode, None)
            .await
    }

    /// [`SessionGate::prepare`] for a recorded turn: calls are gated under
    /// their row ids (`call_ids`).
    pub async fn prepare_recorded(
        &self,
        permission: TurnPermission,
        cancel: &CancellationToken,
        emit: Arc<dyn Fn(GateEvent) + Send + Sync>,
        on_auto_mode: impl FnOnce(AutoModeResolution) + Send + 'static,
        call_ids: Option<crate::conversation::recorder::RowIds>,
    ) -> Arc<PermissionGate> {
        let mut judge_session = None;
        let mut mode = permission.mode;
        if mode == PermissionMode::Auto {
            match &permission.judge {
                Some(judge) => {
                    let posture = Posture {
                        os: std::env::consts::OS.to_string(),
                        workspace: None,
                        jail: JailProfile::Absent,
                        mcp_servers: permission.mcp_servers.clone(),
                    };
                    let review = self.review.clone();
                    let probed = judge.clone();
                    let probe: JudgeProbe = Box::new(move |cancel| {
                        Box::pin(async move {
                            let eligibility =
                                eligibility_of(&review, &probed, false, &cancel).await;
                            on_auto_mode(resolution_of(&probed, &eligibility));
                            eligibility
                        })
                    });
                    let session = JudgeSession::deferred(
                        Arc::new(judge.clone()),
                        probe,
                        posture,
                        permission.history.clone(),
                        None,
                        cancel.clone(),
                    );
                    session.set_budget_key(judge.cache_key());
                    judge_session = Some(session);
                }
                None => {
                    mode = effective_mode(mode, crate::judgment::engine::AutoResolution::Ask);
                    on_auto_mode(AutoModeResolution {
                        eligible: false,
                        cause: None,
                        reason: Some("No judge model.".to_string()),
                        judge: String::new(),
                    });
                }
            }
        }
        let emitter: PermissionEmitter = Arc::new(move |event: &str, payload: Value| {
            emit(GateEvent {
                event: event.to_string(),
                payload,
            })
        });
        *self
            .active
            .lock()
            .unwrap()
            .entry(permission.conversation_id.clone())
            .or_default() += 1;
        PermissionGate::with_environment(
            permission.conversation_id,
            mode,
            self.grants.clone(),
            self.registry.clone(),
            emitter,
            GateEnvironment {
                judge: judge_session,
                mcp_tool_hints: Arc::new(RwLock::new(permission.mcp_tool_hints)),
                review: self.review.clone(),
                call_ids,
                ..GateEnvironment::default()
            },
        )
    }

    /// Count a turn whose gate the host built itself (desktop) as active
    /// for `conversation_id`; pair with [`SessionGate::finish`].
    pub fn begin(&self, conversation_id: &str) {
        *self
            .active
            .lock()
            .unwrap()
            .entry(conversation_id.to_string())
            .or_default() += 1;
    }

    /// A turn of `conversation_id` ended: close its open prompts (reported
    /// as resolved) and drop its armed overrides once no turn of it runs.
    pub fn finish(&self, conversation_id: &str, emit: &dyn Fn(GateEvent)) {
        let last = {
            let mut active = self.active.lock().unwrap();
            match active.get_mut(conversation_id) {
                Some(count) if *count > 1 => {
                    *count -= 1;
                    false
                }
                _ => {
                    active.remove(conversation_id);
                    true
                }
            }
        };
        if !last {
            return;
        }
        for request_id in self.registry.cancel_conversation(conversation_id) {
            emit(GateEvent {
                event: PERMISSION_RESOLVED_EVENT.to_string(),
                payload: serde_json::json!({ "request_id": request_id }),
            });
        }
        self.review.clear_overrides(conversation_id);
    }
}

/// `judge`'s eligibility through `review`'s cache, probing on a miss
/// (concurrent callers share the probe).
async fn eligibility_of(
    review: &ReviewState,
    judge: &GenerationJudge,
    recheck: bool,
    cancel: &CancellationToken,
) -> Eligibility {
    let key = judge.cache_key();
    if recheck {
        review.eligibility_cache().invalidate(&key);
    }
    review
        .eligibility()
        .get_or_probe(&key, cancel, || async {
            let candidates = judge.thinking_candidates();
            probe_with(judge, JudgeParams::default(), &candidates, cancel).await
        })
        .await
}

/// How `auto` resolved for `judge`, as the host reports it.
fn resolution_of(judge: &GenerationJudge, eligibility: &Eligibility) -> AutoModeResolution {
    let label = crate::judgment::engine::JudgeModel::label(judge);
    match eligibility {
        Eligibility::Eligible(_) => AutoModeResolution {
            eligible: true,
            cause: None,
            reason: None,
            judge: label,
        },
        Eligibility::Ineligible { reason, cause } => AutoModeResolution {
            eligible: false,
            cause: Some(cause.as_str().to_string()),
            reason: Some(reason.clone()),
            judge: label,
        },
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::json;

    use super::*;
    use crate::gate::{ApprovalDecision, CheckOutcome, PERMISSION_REQUESTED_EVENT};

    type Events = Arc<Mutex<Vec<GateEvent>>>;

    fn recorder() -> (Events, Arc<dyn Fn(GateEvent) + Send + Sync>) {
        let events: Events = Arc::default();
        let sink = events.clone();
        (
            events,
            Arc::new(move |event| sink.lock().unwrap().push(event)),
        )
    }

    fn permission(conversation: &str, mode: PermissionMode) -> TurnPermission {
        TurnPermission {
            conversation_id: conversation.into(),
            mode,
            mcp_tool_hints: HashMap::new(),
            mcp_servers: vec!["docs".into()],
            judge: None,
            history: vec![],
        }
    }

    fn mcp_call() -> Value {
        json!({ "server": "docs", "tool": "update", "arguments": { "id": 1 } })
    }

    /// Wait for the gate's prompt and return its request id.
    async fn prompt_id(events: &Events) -> String {
        for _ in 0..200 {
            if let Some(event) = events
                .lock()
                .unwrap()
                .iter()
                .find(|e| e.event == PERMISSION_REQUESTED_EVENT)
            {
                return event.payload["request_id"].as_str().unwrap().to_string();
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        panic!("no prompt");
    }

    #[tokio::test]
    async fn mobile_tools_need_no_prompt_except_mcp_execution() {
        let gate = SessionGate::new();
        let (events, emit) = recorder();
        let turn = gate
            .prepare(
                permission("conv-tools", PermissionMode::Ask),
                &CancellationToken::new(),
                emit,
                |_| panic!("ask resolves no judge"),
            )
            .await;
        for (tool, args) in [
            ("web_search", json!({ "query": "rust" })),
            ("web_fetch", json!({ "url": "https://example.com" })),
            ("read", json!({ "attachment_id": "a-1" })),
            ("skill", json!({ "name": "notes" })),
            ("ask_user", json!({ "question": "which?" })),
            ("mcp_schema", json!({ "server": "docs", "tool": "update" })),
            (
                "mcp_resource_read",
                json!({ "server": "docs", "uri": "mem://guide" }),
            ),
        ] {
            assert_eq!(
                turn.check_call(Some("c"), tool, &args).await,
                CheckOutcome::Allow,
                "{tool}"
            );
        }
        assert!(events.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn ask_prompts_and_the_answer_decides() {
        let gate = Arc::new(SessionGate::new());
        let (events, emit) = recorder();
        let turn = gate
            .prepare(
                permission("conv-ask", PermissionMode::Ask),
                &CancellationToken::new(),
                emit,
                |_| {},
            )
            .await;
        let check = tokio::spawn({
            let turn = turn.clone();
            async move {
                turn.check_call(Some("c1"), "mcp_tool_use", &mcp_call())
                    .await
            }
        });
        let id = prompt_id(&events).await;
        let prompt = events.lock().unwrap()[0].payload.clone();
        assert_eq!(prompt["conversation_id"], "conv-ask");
        assert_eq!(prompt["tool_name"], "mcp_tool_use");
        assert!(gate.answer(
            &id,
            ApprovalAnswer {
                decision: ApprovalDecision::Deny,
                remember: false,
            }
        ));
        assert!(matches!(check.await.unwrap(), CheckOutcome::Deny(_)));
        // Answered once.
        assert!(!gate.answer(
            &id,
            ApprovalAnswer {
                decision: ApprovalDecision::AllowOnce,
                remember: false,
            }
        ));
    }

    #[tokio::test]
    async fn a_chat_grant_outlives_the_turn() {
        let gate = Arc::new(SessionGate::new());
        let (events, emit) = recorder();
        let first = gate
            .prepare(
                permission("conv-grant", PermissionMode::Ask),
                &CancellationToken::new(),
                emit.clone(),
                |_| {},
            )
            .await;
        let check = tokio::spawn({
            let first = first.clone();
            async move {
                first
                    .check_call(Some("c1"), "mcp_tool_use", &mcp_call())
                    .await
            }
        });
        let id = prompt_id(&events).await;
        gate.answer(
            &id,
            ApprovalAnswer {
                decision: ApprovalDecision::AllowSession,
                remember: false,
            },
        );
        assert_eq!(check.await.unwrap(), CheckOutcome::Allow);
        gate.finish("conv-grant", &|_| {});

        // The next turn of the chat runs the same call without asking.
        events.lock().unwrap().clear();
        let next = gate
            .prepare(
                permission("conv-grant", PermissionMode::Ask),
                &CancellationToken::new(),
                emit,
                |_| {},
            )
            .await;
        assert_eq!(
            next.check_call(Some("c2"), "mcp_tool_use", &mcp_call())
                .await,
            CheckOutcome::Allow
        );
        assert!(events.lock().unwrap().is_empty());
        gate.finish("conv-grant", &|_| {});

        // Deleting the conversation drops the grant.
        gate.forget_conversation("conv-grant");
        let after = gate
            .prepare(
                permission("conv-grant", PermissionMode::Ask),
                &CancellationToken::new(),
                Arc::new(|_| {}),
                |_| {},
            )
            .await;
        let pending = tokio::spawn(async move {
            after
                .check_call(Some("c3"), "mcp_tool_use", &mcp_call())
                .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!pending.is_finished(), "asks again");
        gate.finish("conv-grant", &|_| {});
        assert!(matches!(pending.await.unwrap(), CheckOutcome::Deny(_)));
    }

    #[tokio::test]
    async fn auto_without_a_judge_runs_as_ask() {
        let gate = SessionGate::new();
        let (events, emit) = recorder();
        let resolved = Arc::new(Mutex::new(None));
        let slot = resolved.clone();
        let turn = gate
            .prepare(
                permission("conv-auto", PermissionMode::Auto),
                &CancellationToken::new(),
                emit,
                move |mode| *slot.lock().unwrap() = Some(mode),
            )
            .await;
        let resolved = resolved
            .lock()
            .unwrap()
            .take()
            .expect("auto reports how it resolved");
        assert!(!resolved.eligible);
        let check = tokio::spawn(async move {
            turn.check_call(Some("c1"), "mcp_tool_use", &mcp_call())
                .await
        });
        prompt_id(&events).await;
        gate.finish("conv-auto", &|_| {});
        assert!(matches!(check.await.unwrap(), CheckOutcome::Deny(_)));
    }

    #[tokio::test]
    async fn the_end_of_a_turn_closes_its_open_prompts() {
        let gate = SessionGate::new();
        let (events, emit) = recorder();
        let turn = gate
            .prepare(
                permission("conv-end", PermissionMode::Ask),
                &CancellationToken::new(),
                emit.clone(),
                |_| {},
            )
            .await;
        let check = tokio::spawn(async move {
            turn.check_call(Some("c1"), "mcp_tool_use", &mcp_call())
                .await
        });
        let id = prompt_id(&events).await;

        let emit_end = emit.clone();
        gate.finish("conv-end", &|event| emit_end(event));

        assert!(matches!(check.await.unwrap(), CheckOutcome::Deny(_)));
        let resolved: Vec<GateEvent> = events
            .lock()
            .unwrap()
            .iter()
            .filter(|e| e.event == PERMISSION_RESOLVED_EVENT)
            .cloned()
            .collect();
        // Reported closed (by the gate here, whose check is still alive;
        // in a session turn its future is gone and the session reports it).
        assert!(!resolved.is_empty());
        assert!(
            resolved
                .iter()
                .all(|e| e.payload["request_id"] == id.as_str())
        );
    }

    #[tokio::test]
    async fn prompts_stay_open_while_another_turn_of_the_chat_runs() {
        let gate = SessionGate::new();
        let (events, emit) = recorder();
        let _other = gate
            .prepare(
                permission("conv-two", PermissionMode::Ask),
                &CancellationToken::new(),
                Arc::new(|_| {}),
                |_| {},
            )
            .await;
        let turn = gate
            .prepare(
                permission("conv-two", PermissionMode::Ask),
                &CancellationToken::new(),
                emit,
                |_| {},
            )
            .await;
        let check = tokio::spawn(async move {
            turn.check_call(Some("c1"), "mcp_tool_use", &mcp_call())
                .await
        });
        let id = prompt_id(&events).await;
        gate.finish("conv-two", &|_| {});
        assert!(gate.answer(
            &id,
            ApprovalAnswer {
                decision: ApprovalDecision::AllowOnce,
                remember: false,
            }
        ));
        assert_eq!(check.await.unwrap(), CheckOutcome::Allow);
    }
}
