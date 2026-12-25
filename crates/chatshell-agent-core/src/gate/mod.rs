//! Approval gate: a rig `AgentHook` that resolves every tool call through
//! the shared decision layer ([`crate::permission`]) and round-trips
//! prompts to the host through an event emitter and an approval registry
//! the host answers (desktop: Tauri events and the `resolve_permission`
//! command; mobile: session events and `ChatShellSession` answers).
//!
//! Flow: `resolve()` returns Allow / Deny / Prompt / Classify. Prompt
//! creates a pending approval in the registry, emits
//! `permission-requested`, and awaits the user's `resolve_permission`
//! command (or a timeout, or stream-end cancellation). Classify goes to
//! the turn's auto-mode judge ([`JudgeSession`]: zero prompts, a marker
//! per judgment); `auto` without an eligible judge runs as `ask`, which
//! carries the jail wherever a backend exists (ADR 08). A turn's judge is
//! probed lazily, at the first tool call whose outcome depends on it
//! ([`JudgeSession::deferred`]), so turns without such a call never send
//! the capability check. In jailed `ask`, a
//! bash prompt for an escape authorizes the same per-execution delta an
//! `auto` allow would. Denials become `ToolCallAction::Skip`, so the model
//! receives the reason as the tool result and can adapt.

use crate::cli_rules::{self, RuleStore, SavedRule};
use crate::judgment::engine::{
    self as review_engine, Eligibility, JudgeModel, JudgeParams, Review, ReviewFailure,
    ReviewOutcome,
};
use crate::judgment::log::{DecisionLog, DecisionRecord};
use crate::judgment::ruleset::Posture;
use crate::judgment::state::{PendingAction, ReviewState};
use crate::judgment::{
    JudgmentRequest, TranscriptBudget, TranscriptEntry, assemble,
    delta::{EscapePlan, escape_delta, execution_delta},
};
use crate::permission::{
    ForcedPrompt, ForcedPromptKind, GateContext, GateDecision, GrantScope, McpToolHints,
    PermissionMode, PermissionTier, SessionGrants, grant_scope, remember_scope, resolve_in,
    subject_for,
};
use crate::permission_store::PersistentGrantStore;
use crate::shell_dialect::ShellDialect;
use crate::tools::bash_sandbox::{
    EscalationDecision, EscalationKind, EscalationRequest, ExecutionDelta, ExecutionDeltas,
    SandboxEscalator,
};
use futures::future::BoxFuture;
use rig::agent::{
    AgentHook, DispatchAction, DispatchEvent, HookContext, ModelTurnAction, ModelTurnFinished,
    OutcomeAction, OutcomeEvent,
};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

/// Frontend event: a tool call needs approval.
pub const PERMISSION_REQUESTED_EVENT: &str = "permission-requested";
/// Frontend event: a pending approval closed without user action
/// (timeout or stream end) — the dialog should dismiss.
pub const PERMISSION_RESOLVED_EVENT: &str = "permission-resolved";

/// Frontend event: an auto-mode judgment (or a sandbox denial in judged
/// auto) for one tool call — the transcript marker.
pub const AUTO_REVIEW_EVENT: &str = "auto-review-decided";

/// The prefix of the tool result a denied call returns to the model
/// (followed by the reason). The call never ran, so it is recorded as failed.
pub const PERMISSION_DENIED_PREFIX: &str = "Permission denied: ";

/// How long the gate waits for the user before denying. Generous: the
/// turn keeps running, so an idle dialog must not kill a task.
const APPROVAL_TIMEOUT: Duration = Duration::from_secs(600);

/// Denial reason fed back to the model when nobody answers an approval.
/// Phrased to discourage an immediate retry loop (each retry re-prompts).
const TIMEOUT_DENY_REASON: &str = "Approval request timed out (no user answer). \
Do not retry the same call; ask the user how to proceed.";

/// Host event emitter (desktop: Tauri events; mobile: session events);
/// abstracted so tests can capture payloads.
pub type PermissionEmitter = Arc<dyn Fn(&str, Value) + Send + Sync>;

/// Per-conversation session grants, keyed by conversation id. Lives in the
/// host's session, so grants survive across turns within a run of the app
/// and never touch disk or the sync snapshot.
pub type GrantStore = Arc<Mutex<HashMap<String, SessionGrants>>>;

/// Whether bash runs inside the OS sandbox under `mode` (where a backend
/// exists): `ask` and `auto` share one jail profile (ADR 08 INV-6); `yolo`
/// is the explicit opt-in to unconfined execution.
pub fn sandbox_enabled_for(mode: PermissionMode) -> bool {
    mode != PermissionMode::Yolo
}

/// The mode a turn runs in for a requested `mode` and the auto-mode
/// resolution: `auto` stays `auto` when judged and degrades to `ask`
/// otherwise — a prompting posture that carries the jail wherever a
/// backend exists, never unconfined execution.
pub fn effective_mode(
    mode: PermissionMode,
    resolution: review_engine::AutoResolution,
) -> PermissionMode {
    match (mode, resolution) {
        (PermissionMode::Auto, review_engine::AutoResolution::Ask) => PermissionMode::Ask,
        (mode, _) => mode,
    }
}

/// The capability probe of a turn's judge, run at most once: the model's
/// eligibility (and the parameters that worked) for this turn.
pub type JudgeProbe = Box<dyn FnOnce(CancellationToken) -> BoxFuture<'static, Eligibility> + Send>;

/// One turn's auto-mode judge (classifier `auto`).
pub struct JudgeSession {
    model: Arc<dyn JudgeModel>,
    /// Whether the model judges this turn: known up front for a judge
    /// built from a finished probe, else set by `probe` when the gate
    /// first needs it.
    eligible: tokio::sync::OnceCell<bool>,
    /// The pending capability probe of a deferred judge.
    probe: Mutex<Option<JudgeProbe>>,
    /// Raised in place when a review needed a larger output bound.
    params: Mutex<JudgeParams>,
    /// The model's eligibility-cache key: a raised bound is kept there for
    /// later turns.
    budget_key: Mutex<Option<String>>,
    posture: Mutex<Posture>,
    /// User texts and tool inputs before this turn's tool calls, ending
    /// with the in-flight user message (extracted at the source).
    history: Vec<TranscriptEntry>,
    budget: TranscriptBudget,
    log: Option<DecisionLog>,
    /// Stream-end cancellation.
    cancel: CancellationToken,
    /// This turn's tool inputs, in the order the hook saw them.
    turn_inputs: Mutex<Vec<TranscriptEntry>>,
    /// Bash command -> its latest call: the tool call id and the full
    /// arguments. Sandbox denials arrive with the command only; the
    /// arguments (`workdir` included) are what run-anyway must match.
    bash_calls: Mutex<HashMap<String, BashCall>>,
    /// Reviews started when the model's turn finished, before its tool
    /// calls run one by one (see [`PermissionGate::prefetch_reviews`]).
    prefetched: Mutex<Vec<Prefetch>>,
}

/// A review started ahead of its tool call, with everything it was
/// started from. The call's gate uses it only if all of that is unchanged
/// when the call is decided; otherwise it reviews afresh.
struct Prefetch {
    tool_name: String,
    args: Value,
    request: JudgmentRequest,
    transcript: crate::judgment::AssembledTranscript,
    posture: Posture,
    params: JudgeParams,
    task: tokio::task::JoinHandle<Review>,
}

impl Drop for JudgeSession {
    fn drop(&mut self) {
        // Reviews nobody will read: stop paying for them.
        for prefetch in self.prefetched.get_mut().unwrap().drain(..) {
            prefetch.task.abort();
        }
    }
}

impl JudgeSession {
    /// A judge already known to be eligible with `params`.
    #[cfg(test)]
    pub fn new(
        model: Arc<dyn JudgeModel>,
        params: JudgeParams,
        posture: Posture,
        history: Vec<TranscriptEntry>,
        log: Option<DecisionLog>,
        cancel: CancellationToken,
    ) -> Arc<Self> {
        Self::build(
            model,
            params,
            Some(true),
            None,
            posture,
            history,
            log,
            cancel,
        )
    }

    /// A judge whose eligibility is not known yet: `probe` runs once, at
    /// the first tool call whose outcome depends on it (see
    /// [`PermissionGate::settle`]). Until then nothing is sent to the
    /// model, so a turn without such a call never loads it for review.
    pub fn deferred(
        model: Arc<dyn JudgeModel>,
        probe: JudgeProbe,
        posture: Posture,
        history: Vec<TranscriptEntry>,
        log: Option<DecisionLog>,
        cancel: CancellationToken,
    ) -> Arc<Self> {
        Self::build(
            model,
            JudgeParams::default(),
            None,
            Some(probe),
            posture,
            history,
            log,
            cancel,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        model: Arc<dyn JudgeModel>,
        params: JudgeParams,
        eligible: Option<bool>,
        probe: Option<JudgeProbe>,
        posture: Posture,
        history: Vec<TranscriptEntry>,
        log: Option<DecisionLog>,
        cancel: CancellationToken,
    ) -> Arc<Self> {
        Arc::new(Self {
            model,
            eligible: tokio::sync::OnceCell::new_with(eligible),
            probe: Mutex::new(probe),
            params: Mutex::new(params),
            budget_key: Mutex::new(None),
            posture: Mutex::new(posture),
            history,
            budget: TranscriptBudget::default(),
            log,
            cancel,
            turn_inputs: Mutex::new(Vec::new()),
            bash_calls: Mutex::new(HashMap::new()),
            prefetched: Mutex::new(Vec::new()),
        })
    }

    /// Whether the model judges this turn, probing it on first call.
    /// Concurrent callers share one probe. An eligible probe's parameters
    /// become the session's.
    async fn resolve(&self) -> bool {
        *self
            .eligible
            .get_or_init(|| async {
                let probe = self.probe.lock().unwrap().take();
                let Some(probe) = probe else {
                    return false;
                };
                match probe(self.cancel.clone()).await {
                    Eligibility::Eligible(params) => {
                        *self.params.lock().unwrap() = params;
                        true
                    }
                    Eligibility::Ineligible { .. } => false,
                }
            })
            .await
    }

    /// Whether the model judges this turn, if already known.
    fn resolved(&self) -> Option<bool> {
        self.eligible.get().copied()
    }

    /// Name the model's eligibility-cache entry, so a raised output bound
    /// outlives this turn.
    pub fn set_budget_key(&self, key: String) {
        *self.budget_key.lock().unwrap() = Some(key);
    }

    /// Keep a larger output bound a review needed, for this turn's later
    /// reviews and (through the cache) later turns.
    fn keep_budget(&self, review: &ReviewState, max_tokens: u32) {
        let mut params = self.params.lock().unwrap();
        if max_tokens <= params.max_tokens {
            return;
        }
        params.max_tokens = max_tokens;
        if let Some(key) = self.budget_key.lock().unwrap().as_deref() {
            review.raise_budget(key, max_tokens);
        }
    }

    /// Set the MCP servers the posture names (loaded after the gate).
    pub fn set_mcp_servers(&self, servers: Vec<String>) {
        self.posture.lock().unwrap().mcp_servers = servers;
    }

    fn transcript(&self) -> crate::judgment::AssembledTranscript {
        self.transcript_with(&[])
    }

    /// The transcript once `ahead` (tool inputs not decided yet) have been
    /// decided: each call's input joins the transcript after its decision,
    /// whatever the outcome, so a later call in the same batch sees these.
    fn transcript_with(&self, ahead: &[TranscriptEntry]) -> crate::judgment::AssembledTranscript {
        let mut entries = self.history.clone();
        entries.extend(self.turn_inputs.lock().unwrap().iter().cloned());
        entries.extend(ahead.iter().cloned());
        assemble(&entries, self.budget)
    }

    /// The prefetched review of this call, if it was started from exactly
    /// the inputs a review now would use. A prefetch for the same call
    /// whose inputs changed (a session network grant, cwd drift, a raised
    /// output bound) is aborted, and the caller reviews afresh.
    fn take_prefetched(
        &self,
        tool_name: &str,
        args: &Value,
        current: Option<(
            &JudgmentRequest,
            &crate::judgment::AssembledTranscript,
            &Posture,
            &JudgeParams,
        )>,
    ) -> Option<tokio::task::JoinHandle<Review>> {
        let mut prefetched = self.prefetched.lock().unwrap();
        let index = prefetched
            .iter()
            .position(|p| p.tool_name == tool_name && &p.args == args)?;
        let prefetch = prefetched.remove(index);
        let same = current.is_some_and(|(request, transcript, posture, params)| {
            &prefetch.request == request
                && &prefetch.transcript == transcript
                && &prefetch.posture == posture
                && &prefetch.params == params
        });
        if same {
            Some(prefetch.task)
        } else {
            prefetch.task.abort();
            None
        }
    }

    fn push_turn_input(&self, tool_name: &str, args: &Value) {
        self.turn_inputs
            .lock()
            .unwrap()
            .push(TranscriptEntry::ToolInput {
                tool: tool_name.to_string(),
                input: args.clone(),
            });
    }

    fn record(&self, record: DecisionRecord) {
        let Some(log) = self.log.clone() else {
            return;
        };
        tokio::task::spawn_blocking(move || {
            if let Err(err) = log.record(&record) {
                tracing::warn!("🛡️ [auto_review] Decision log write failed: {err:#}");
            }
        });
    }
}

/// The latest bash call of a command this turn.
#[derive(Clone)]
struct BashCall {
    tool_call_id: Option<String>,
    args: Value,
}

/// The `workdir` argument of a bash call.
fn bash_workdir(args: &Value) -> Option<&str> {
    args.get("workdir").and_then(Value::as_str)
}

/// Facts about the turn the gate resolves against.
#[derive(Clone, Default)]
pub struct GateEnvironment {
    /// Conversation working directory.
    pub workspace: Option<PathBuf>,
    /// Bash runs inside the OS sandbox this turn.
    pub sandbox_available: bool,
    /// The conversation's "allow network this session" flag.
    pub network_flag: Option<Arc<AtomicBool>>,
    /// The conversation scratch directory (a jail writable root).
    pub scratch_dir: Option<PathBuf>,
    /// The auto-mode judge of an `auto` turn. A deferred judge is probed
    /// at the first tool call that needs it; `auto` without a judge, or
    /// with one that turns out ineligible, runs as `ask`.
    pub judge: Option<Arc<JudgeSession>>,
    /// Per-execution jail deltas, shared with the bash tool: authorized by
    /// a judge's allow, a run-anyway, or (jailed `ask`) an approved escape
    /// card (ADR 08 SA-3).
    pub deltas: ExecutionDeltas,
    /// The bash shell has left its launch directory (shared with the bash
    /// tool; relative write targets are then unprovable).
    pub cwd_drifted: Option<Arc<AtomicBool>>,
    /// MCP tool annotations keyed `server/tool`, filled once the turn's MCP
    /// servers have connected (after the gate is built).
    pub mcp_tool_hints: McpToolHintsHandle,
    /// The language of bash commands this turn (PowerShell on Windows,
    /// ADR 11): every bash analysis runs in it.
    pub dialect: ShellDialect,
    /// The device's remembered grants, when the host keeps them.
    pub persistent: Option<PersistentGrantStore>,
    /// The device's saved rules, when the host keeps them: read on every
    /// call, and written by "Always allow" and "Never" on a card.
    pub rules: Option<RuleStore>,
    /// The session's auto-review state (eligibility, denials, run-anyway).
    pub review: Arc<ReviewState>,
    /// Row ids for the turn's tool calls when the turn is recorded: the
    /// gate logs, emits and judges each call under the id it is saved as.
    pub call_ids: Option<crate::conversation::recorder::RowIds>,
}

/// Shared, late-filled MCP tool hints for one turn.
pub type McpToolHintsHandle = Arc<std::sync::RwLock<HashMap<String, McpToolHints>>>;

/// Remove every session grant held for `conversation_id` (conversation
/// deleted). Returns whether any grants were held.
pub fn forget_conversation_grants(grants: &GrantStore, conversation_id: &str) -> bool {
    grants.lock().unwrap().remove(conversation_id).is_some()
}

/// The user's answer to an approval request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApprovalDecision {
    AllowOnce,
    AllowSession,
    Deny,
    /// Sandbox escalation: run the command once outside the sandbox.
    RetryUnsandboxed,
    /// Sandbox escalation: allow network for the rest of the session.
    AllowNetworkSession,
    /// Save the card's proposed rules, then allow this call once.
    AllowAlways,
    /// Save the card's proposed deny rules, then deny this call.
    DenyAlways,
}

impl ApprovalDecision {
    /// Parse the wire value sent by the frontend command.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "allow-once" => Some(ApprovalDecision::AllowOnce),
            "allow-session" => Some(ApprovalDecision::AllowSession),
            "deny" => Some(ApprovalDecision::Deny),
            "retry-unsandboxed" => Some(ApprovalDecision::RetryUnsandboxed),
            "allow-network-session" => Some(ApprovalDecision::AllowNetworkSession),
            "allow-always" => Some(ApprovalDecision::AllowAlways),
            "deny-always" => Some(ApprovalDecision::DenyAlways),
            _ => None,
        }
    }
}

/// A decision plus the "remember on this device" toggle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ApprovalAnswer {
    pub decision: ApprovalDecision,
    pub remember: bool,
}

struct PendingApproval {
    conversation_id: String,
    sender: oneshot::Sender<ApprovalAnswer>,
}

/// Process-wide pending approvals, keyed by request id. The resolve
/// command and stream-end cancellation both act through this registry.
#[derive(Default)]
pub struct ApprovalRegistry {
    pending: Mutex<HashMap<String, PendingApproval>>,
}

impl ApprovalRegistry {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn register(&self, conversation_id: &str) -> (String, oneshot::Receiver<ApprovalAnswer>) {
        let (sender, receiver) = oneshot::channel();
        let request_id = Uuid::now_v7().to_string();
        self.pending.lock().unwrap().insert(
            request_id.clone(),
            PendingApproval {
                conversation_id: conversation_id.to_string(),
                sender,
            },
        );
        (request_id, receiver)
    }

    /// Deliver a decision. Returns false when the request is unknown or
    /// already answered (the hook future may have been dropped).
    pub fn resolve(&self, request_id: &str, decision: ApprovalDecision) -> bool {
        self.answer(
            request_id,
            ApprovalAnswer {
                decision,
                remember: false,
            },
        )
    }

    /// Deliver a decision with the remember toggle.
    pub fn answer(&self, request_id: &str, answer: ApprovalAnswer) -> bool {
        match self.pending.lock().unwrap().remove(request_id) {
            Some(approval) => approval.sender.send(answer).is_ok(),
            None => false,
        }
    }

    /// Close every pending approval of a conversation by dropping its
    /// sender (stream ended or was aborted) — the awaiting gate sees a
    /// cancelled receiver rather than a user denial. Returns the closed
    /// request ids so the caller can emit `permission-resolved`.
    pub fn cancel_conversation(&self, conversation_id: &str) -> Vec<String> {
        let mut pending = self.pending.lock().unwrap();
        let ids: Vec<String> = pending
            .iter()
            .filter(|(_, approval)| approval.conversation_id == conversation_id)
            .map(|(request_id, _)| request_id.clone())
            .collect();
        for request_id in &ids {
            pending.remove(request_id);
        }
        ids
    }

    /// Number of pending approvals (test/observability helper).
    pub fn pending_count(&self) -> usize {
        self.pending.lock().unwrap().len()
    }
}

/// Outcome of gating one tool call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckOutcome {
    Allow,
    Deny(String),
}

/// One turn's gate: the requested mode (`auto` settles to judged `auto`
/// or `ask` once per turn), conversation-scoped grants, and the shared
/// registry + emitter.
pub struct PermissionGate {
    conversation_id: String,
    mode: PermissionMode,
    grants: GrantStore,
    persistent: Option<PersistentGrantStore>,
    registry: Arc<ApprovalRegistry>,
    emitter: PermissionEmitter,
    timeout: Duration,
    environment: GateEnvironment,
    /// Held while a call escalates (a prompt or an auto-mode judgment), so
    /// calls that run side by side escalate one at a time: the host shows
    /// at most one approval card per conversation.
    escalation: tokio::sync::Mutex<()>,
}

impl PermissionGate {
    /// A gate with no workspace, sandbox, or network context.
    pub fn new(
        conversation_id: String,
        mode: PermissionMode,
        grants: GrantStore,
        registry: Arc<ApprovalRegistry>,
        emitter: PermissionEmitter,
    ) -> Arc<Self> {
        Self::with_environment(
            conversation_id,
            mode,
            grants,
            registry,
            emitter,
            GateEnvironment::default(),
        )
    }

    /// A gate that also knows the workspace, sandbox, and network state
    /// (needed by `auto`).
    pub fn with_environment(
        conversation_id: String,
        mode: PermissionMode,
        grants: GrantStore,
        registry: Arc<ApprovalRegistry>,
        emitter: PermissionEmitter,
        environment: GateEnvironment,
    ) -> Arc<Self> {
        let mut gate = Self::with_timeout(
            conversation_id,
            mode,
            grants,
            registry,
            emitter,
            APPROVAL_TIMEOUT,
        );
        gate.persistent = environment.persistent.clone();
        gate.environment = environment;
        Arc::new(gate)
    }

    fn with_timeout(
        conversation_id: String,
        mode: PermissionMode,
        grants: GrantStore,
        registry: Arc<ApprovalRegistry>,
        emitter: PermissionEmitter,
        timeout: Duration,
    ) -> Self {
        Self {
            conversation_id,
            mode,
            grants,
            persistent: None,
            registry,
            emitter,
            timeout,
            environment: GateEnvironment::default(),
            escalation: tokio::sync::Mutex::new(()),
        }
    }

    fn context(&self) -> GateContext {
        GateContext {
            workspace: self.environment.workspace.clone(),
            sandbox_available: self.environment.sandbox_available,
            network_allowed: self
                .environment
                .network_flag
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::SeqCst)),
            scratch_dir: self.environment.scratch_dir.clone(),
            cwd_drifted: self
                .environment
                .cwd_drifted
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::SeqCst)),
            mcp_tool_hints: self
                .environment
                .mcp_tool_hints
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone(),
            dialect: self.environment.dialect,
            rules: self
                .environment
                .rules
                .as_ref()
                .map(RuleStore::rule_set)
                .unwrap_or_default(),
        }
    }

    /// Session grants of this conversation merged with the device's
    /// remembered grants (read fresh on every check).
    fn grants_snapshot(&self) -> SessionGrants {
        let mut snapshot = self
            .grants
            .lock()
            .unwrap()
            .get(&self.conversation_id)
            .cloned()
            .unwrap_or_default();
        if let Some(store) = &self.persistent {
            match store.keys() {
                Ok(keys) => snapshot.extend_keys(keys),
                Err(err) => tracing::warn!("🛡️ [permission] Remembered grants unreadable: {err:#}"),
            }
        }
        snapshot
    }

    fn store_grant(&self, scope: &GrantScope) {
        let mut store = self.grants.lock().unwrap();
        store
            .entry(self.conversation_id.clone())
            .or_default()
            .grant_scope(scope);
    }

    async fn remember_grant(&self, tool_name: &str, scope: &GrantScope) -> bool {
        let Some(store) = self.persistent.clone() else {
            return false;
        };
        let tool = tool_name.to_string();
        let keys = scope.keys();
        let result = tokio::task::spawn_blocking(move || store.record(&tool, &keys)).await;
        match result {
            Ok(Ok(())) => true,
            Ok(Err(err)) => {
                tracing::warn!("🛡️ [permission] Could not remember grant: {err:#}");
                false
            }
            Err(err) => {
                tracing::warn!("🛡️ [permission] Remember task failed: {err}");
                false
            }
        }
    }

    fn emit_resolved(&self, request_id: &str) {
        (self.emitter)(
            PERMISSION_RESOLVED_EVENT,
            json!({ "request_id": request_id }),
        );
    }

    /// The mode this turn runs in and its judge, probing a deferred judge
    /// first: judged `auto` when the judge is eligible, else `ask`
    /// (`auto` never runs unjudged). Other modes have no judge.
    async fn settle(&self) -> (PermissionMode, Option<Arc<JudgeSession>>) {
        if self.mode != PermissionMode::Auto {
            return (self.mode, None);
        }
        let judge = match &self.environment.judge {
            Some(judge) if judge.resolve().await => Some(judge.clone()),
            _ => None,
        };
        self.settled_as(judge)
    }

    /// [`Self::settle`] without probing: `None` while a deferred judge has
    /// not been probed.
    fn settled(&self) -> Option<(PermissionMode, Option<Arc<JudgeSession>>)> {
        if self.mode != PermissionMode::Auto {
            return Some((self.mode, None));
        }
        let judge = match &self.environment.judge {
            Some(judge) => judge.resolved()?.then(|| judge.clone()),
            None => None,
        };
        Some(self.settled_as(judge))
    }

    fn settled_as(
        &self,
        judge: Option<Arc<JudgeSession>>,
    ) -> (PermissionMode, Option<Arc<JudgeSession>>) {
        let resolution = match judge {
            Some(_) => review_engine::AutoResolution::Judged,
            None => review_engine::AutoResolution::Ask,
        };
        (effective_mode(self.mode, resolution), judge)
    }

    /// Whether gating this call needs the turn's mode settled: anything
    /// `ask` and `auto` might decide differently, and every bash command
    /// (run-anyway overrides and sandbox denials go through the judge).
    /// Calls both modes allow (read-only tools, the question dialog) run
    /// without probing the judge.
    fn needs_settled_mode(
        &self,
        ctx: &GateContext,
        grants: &SessionGrants,
        tool_name: &str,
        args: &Value,
    ) -> bool {
        if tool_name == "bash" && args.get("command").and_then(Value::as_str).is_some() {
            return true;
        }
        let allowed_in = |mode| {
            matches!(
                resolve_in(mode, ctx, tool_name, args, grants),
                GateDecision::Allow
            )
        };
        !(allowed_in(PermissionMode::Ask) && allowed_in(PermissionMode::Auto))
    }

    /// Settle the turn's mode if any of `calls` needs it.
    pub async fn settle_for(&self, calls: &[(String, Value)]) {
        if self.settled().is_some() {
            return;
        }
        let ctx = self.context();
        let grants = self.grants_snapshot();
        if calls
            .iter()
            .any(|(tool_name, args)| self.needs_settled_mode(&ctx, &grants, tool_name, args))
        {
            self.settle().await;
        }
    }

    /// Gate one tool call; Prompt decisions round-trip through the UI.
    #[cfg(test)]
    pub async fn check(&self, tool_name: &str, args: &Value) -> CheckOutcome {
        self.check_call(None, tool_name, args).await
    }

    /// Gate one tool call with its id (markers attach to it), logging one
    /// INFO line for the decision.
    pub async fn check_call(
        &self,
        tool_call_id: Option<&str>,
        tool_name: &str,
        args: &Value,
    ) -> CheckOutcome {
        let row_id = match (&self.environment.call_ids, tool_call_id) {
            (Some(ids), Some(id)) => Some(ids.assign(id)),
            _ => None,
        };
        let tool_call_id = row_id.as_deref().or(tool_call_id);
        let (outcome, source) = self.decide(tool_call_id, tool_name, args).await;
        tracing::info!("{}", decision_line(tool_name, args, &outcome, &source));
        outcome
    }

    /// Gate one tool call: the outcome and where it came from.
    async fn decide(
        &self,
        tool_call_id: Option<&str>,
        tool_name: &str,
        args: &Value,
    ) -> (CheckOutcome, String) {
        // The session keeps this turn's tool inputs whether or not it
        // judges; only a settled, eligible judge decides.
        let session = self.environment.judge.clone();
        let command = (tool_name == "bash")
            .then(|| args.get("command").and_then(Value::as_str))
            .flatten();
        if let (Some(session), Some(command)) = (&session, command) {
            session.bash_calls.lock().unwrap().insert(
                command.to_string(),
                BashCall {
                    tool_call_id: tool_call_id.map(str::to_string),
                    args: args.clone(),
                },
            );
        }
        let ctx = self.context();
        let grants = self.grants_snapshot();
        let (mode, judge) = match self.settled() {
            Some(settled) => settled,
            None if self.needs_settled_mode(&ctx, &grants, tool_name, args) => self.settle().await,
            // Both modes allow this call: no need to probe the judge yet.
            None => (PermissionMode::Ask, None),
        };
        let mut decision = resolve_in(mode, &ctx, tool_name, args, &grants);
        // One escalation at a time. A call that waited decides again: an
        // approval granted meanwhile may now cover it.
        let _escalation = if matches!(
            decision,
            GateDecision::Prompt { .. } | GateDecision::Classify(_)
        ) {
            let guard = self.escalation.lock().await;
            decision = resolve_in(mode, &ctx, tool_name, args, &self.grants_snapshot());
            Some(guard)
        } else {
            None
        };
        let (outcome, source) = match decision {
            GateDecision::Allow => {
                let mut source = allow_source(mode, &ctx, tool_name, args).to_string();
                // Run-anyway on a sandbox denial: the command runs once
                // outside the sandbox.
                if let (Some(_), Some(command)) = (&judge, command)
                    && let Some(action) = self.environment.review.take_override(
                        &self.conversation_id,
                        tool_name,
                        args,
                    )
                {
                    if action.unsandboxed {
                        self.environment.deltas.authorize(
                            command,
                            bash_workdir(args),
                            ExecutionDelta {
                                unsandboxed: true,
                                ..ExecutionDelta::default()
                            },
                        );
                    }
                    self.emit_marker(
                        tool_call_id,
                        tool_name,
                        args,
                        "override",
                        None,
                        None,
                        None,
                        false,
                    );
                    source = if action.unsandboxed {
                        "run anyway, once outside the sandbox".to_string()
                    } else {
                        "run anyway".to_string()
                    };
                } else if mode != PermissionMode::Yolo
                    && let Some(command) = command
                    && let Some(delta) = crate::permission::rule_delta(&ctx, args)
                {
                    // A saved rule covers what the command needs: open it
                    // for this one run.
                    source = format!("saved rule ({})", delta.describe());
                    self.environment
                        .deltas
                        .authorize(command, bash_workdir(args), delta);
                }
                (CheckOutcome::Allow, source)
            }
            GateDecision::Deny { reason } => (CheckOutcome::Deny(reason), "policy".to_string()),
            GateDecision::Classify(request) => match &judge {
                Some(judge) => {
                    self.judged(judge, &ctx, tool_call_id, tool_name, args, *request)
                        .await
                }
                // Classify only occurs in judged `auto`, which always has a
                // judge; should that ever break, fail safe to a prompt.
                None => {
                    self.prompt(
                        tool_name,
                        args,
                        request.subject,
                        request.forced,
                        None,
                        RuleProposals::default(),
                    )
                    .await
                }
            },
            GateDecision::Prompt { subject, forced } => {
                self.ask_prompt(&ctx, tool_name, args, subject, forced)
                    .await
            }
        };
        if let Some(session) = &session {
            session.push_turn_input(tool_name, args);
        }
        (outcome, source)
    }

    /// Start the reviews of a finished model turn's tool calls at once.
    ///
    /// rig runs a turn's tool calls that may change something one by one,
    /// and each would otherwise wait for the previous call's review and
    /// execution before its own review starts. A review reads no tool output — only the transcript
    /// (history plus the tool inputs decided so far) and the call's
    /// request — so every call's review inputs are known when the turn
    /// finishes. Each is started now; the call's gate uses it only if its
    /// inputs are unchanged when the call is decided
    /// ([`JudgeSession::take_prefetched`]). Markers, the decision log, and
    /// deltas still happen at decision time, in call order. Nothing is
    /// started before the turn's mode is settled ([`Self::settle_for`]).
    pub fn prefetch_reviews(&self, calls: &[(String, Value)]) {
        let Some((mode, Some(judge))) = self.settled() else {
            return;
        };
        let ctx = self.context();
        let grants = self.grants_snapshot();
        let posture = judge.posture.lock().unwrap().clone();
        let params = judge.params.lock().unwrap().clone();
        let mut ahead: Vec<TranscriptEntry> = Vec::new();
        let mut started = Vec::new();
        for (tool_name, args) in calls {
            if let GateDecision::Classify(request) =
                resolve_in(mode, &ctx, tool_name, args, &grants)
            {
                let transcript = judge.transcript_with(&ahead);
                let task = tokio::spawn(timed_review(
                    judge.model.clone(),
                    params.clone(),
                    posture.clone(),
                    transcript.clone(),
                    (*request).clone(),
                    judge.cancel.clone(),
                    self.timeout,
                    format!("{} {}", tool_name, log_subject(tool_name, args)),
                ));
                started.push(Prefetch {
                    tool_name: tool_name.clone(),
                    args: args.clone(),
                    request: *request,
                    transcript,
                    posture: posture.clone(),
                    params: params.clone(),
                    task,
                });
            }
            ahead.push(TranscriptEntry::ToolInput {
                tool: tool_name.clone(),
                input: args.clone(),
            });
        }
        let mut prefetched = judge.prefetched.lock().unwrap();
        // A new turn: whatever the last one left unused is stale.
        for stale in prefetched.drain(..) {
            stale.task.abort();
        }
        if !started.is_empty() {
            tracing::debug!(
                "🛡️ [auto_review] Started {} review(s) with the model turn",
                started.len()
            );
        }
        *prefetched = started;
    }

    /// Route a judgment request to the auto-mode judge.
    async fn judged(
        &self,
        judge: &JudgeSession,
        ctx: &GateContext,
        tool_call_id: Option<&str>,
        tool_name: &str,
        args: &Value,
        request: JudgmentRequest,
    ) -> (CheckOutcome, String) {
        let command = args.get("command").and_then(Value::as_str);
        // Run-anyway: a human override for this exact action executes it
        // once, with the deltas an allow would have produced. No grant.
        if let Some(action) =
            self.environment
                .review
                .take_override(&self.conversation_id, tool_name, args)
        {
            if let Some(command) = command {
                let delta = if action.unsandboxed {
                    Some(ExecutionDelta {
                        unsandboxed: true,
                        ..ExecutionDelta::default()
                    })
                } else {
                    execution_delta(&request, args, ctx)
                };
                if let Some(delta) = delta {
                    self.environment
                        .deltas
                        .authorize(command, bash_workdir(args), delta);
                }
            }
            judge.take_prefetched(tool_name, args, None);
            self.emit_marker(
                tool_call_id,
                tool_name,
                args,
                "override",
                None,
                None,
                None,
                false,
            );
            return (CheckOutcome::Allow, "run anyway".to_string());
        }

        let transcript = judge.transcript();
        let posture = judge.posture.lock().unwrap().clone();
        let params = judge.params.lock().unwrap().clone();
        let prefetched = judge.take_prefetched(
            tool_name,
            args,
            Some((&request, &transcript, &posture, &params)),
        );
        let review = match prefetched {
            Some(task) => match task.await {
                Ok(review) => {
                    tracing::debug!(
                        "🛡️ [auto_review] Using the review started with the model turn for {} {}",
                        tool_name,
                        log_subject(tool_name, args)
                    );
                    Some(review)
                }
                Err(_aborted_or_panicked) => None,
            },
            None => None,
        };
        let review = match review {
            Some(review) => review,
            None => {
                timed_review(
                    judge.model.clone(),
                    params,
                    posture,
                    transcript,
                    request.clone(),
                    judge.cancel.clone(),
                    self.timeout,
                    format!("{} {}", tool_name, log_subject(tool_name, args)),
                )
                .await
            }
        };

        judge.keep_budget(&self.environment.review, review.max_tokens);
        let delta = match &review.outcome {
            ReviewOutcome::Allow { .. } => execution_delta(&request, args, ctx),
            _ => None,
        };
        if let (Some(delta), Some(command)) = (&delta, command) {
            self.environment
                .deltas
                .authorize(command, bash_workdir(args), delta.clone());
        }
        let record = DecisionRecord::from_review(
            &self.conversation_id,
            tool_call_id,
            &request,
            &review,
            delta.as_ref().map(ExecutionDelta::describe),
        );
        let decision_id = record.id.clone();
        judge.record(record);
        let suggest = self
            .environment
            .review
            .denial_counters()
            .record(&self.conversation_id, &review.outcome);
        let timing = format!(
            "{:.1}s, {} attempt(s), {}",
            review.duration.as_secs_f64(),
            review.attempts,
            review.model
        );
        let source_of = |verdict: &crate::judgment::verdict::Verdict| {
            format!(
                "auto-review: {} risk, {} authorization; {}",
                wire_name(&verdict.risk_level),
                wire_name(&verdict.user_authorization),
                timing
            )
        };
        if let ReviewOutcome::Failed { failure } = &review.outcome {
            tracing::warn!(
                "🛡️ [auto_review] Review failed for {} {}: {} ({})",
                tool_name,
                log_subject(tool_name, args),
                match failure {
                    ReviewFailure::Unavailable(_) => "unavailable",
                    ReviewFailure::Unparseable(_) => "unparseable",
                    ReviewFailure::Truncated(_) => "truncated",
                },
                timing
            );
        }

        let reason = review.outcome.model_reason();
        match &review.outcome {
            ReviewOutcome::Allow { verdict } => {
                let rules = self.marker_rule_proposals(ctx, tool_name, args, delta.as_ref());
                self.emit_marker_with_rules(
                    tool_call_id,
                    tool_name,
                    args,
                    "allowed",
                    Some(&decision_id),
                    Some(verdict),
                    Some(review.duration),
                    false,
                    rules_payload(&rules),
                );
                (CheckOutcome::Allow, source_of(verdict))
            }
            ReviewOutcome::Cancelled => (
                CheckOutcome::Deny("Auto-review was cancelled".to_string()),
                "auto-review cancelled".to_string(),
            ),
            ReviewOutcome::Block { verdict } => {
                self.remember_denial(&decision_id, tool_name, args, false);
                self.emit_marker(
                    tool_call_id,
                    tool_name,
                    args,
                    "denied",
                    Some(&decision_id),
                    Some(verdict),
                    Some(review.duration),
                    suggest,
                );
                (
                    CheckOutcome::Deny(reason.unwrap_or_default()),
                    source_of(verdict),
                )
            }
            ReviewOutcome::Failed { .. } => {
                self.remember_denial(&decision_id, tool_name, args, false);
                self.emit_marker(
                    tool_call_id,
                    tool_name,
                    args,
                    "failed",
                    Some(&decision_id),
                    None,
                    Some(review.duration),
                    suggest,
                );
                (
                    CheckOutcome::Deny(reason.unwrap_or_default()),
                    format!("auto-review failed; {timing}"),
                )
            }
        }
    }

    fn remember_denial(&self, decision_id: &str, tool_name: &str, args: &Value, unsandboxed: bool) {
        self.environment.review.remember_denial(
            decision_id,
            PendingAction {
                conversation_id: self.conversation_id.clone(),
                tool_name: tool_name.to_string(),
                args: args.clone(),
                subject: subject_for(tool_name, args),
                unsandboxed,
            },
        );
    }

    /// Emit a transcript marker for one tool call.
    #[allow(clippy::too_many_arguments)]
    fn emit_marker(
        &self,
        tool_call_id: Option<&str>,
        tool_name: &str,
        args: &Value,
        kind: &str,
        decision_id: Option<&str>,
        verdict: Option<&crate::judgment::verdict::Verdict>,
        duration: Option<Duration>,
        suggest_mode_switch: bool,
    ) {
        self.emit_marker_with_rules(
            tool_call_id,
            tool_name,
            args,
            kind,
            decision_id,
            verdict,
            duration,
            suggest_mode_switch,
            Value::Null,
        );
    }

    /// `emit_marker` plus the rules the marker's "Always allow" button
    /// would save (`rules: {allow}`), or `null`.
    #[allow(clippy::too_many_arguments)]
    fn emit_marker_with_rules(
        &self,
        tool_call_id: Option<&str>,
        tool_name: &str,
        args: &Value,
        kind: &str,
        decision_id: Option<&str>,
        verdict: Option<&crate::judgment::verdict::Verdict>,
        duration: Option<Duration>,
        suggest_mode_switch: bool,
        rules: Value,
    ) {
        (self.emitter)(
            AUTO_REVIEW_EVENT,
            json!({
                "conversation_id": self.conversation_id,
                "tool_call_id": tool_call_id,
                "decision_id": decision_id,
                "kind": kind,
                "tool_name": tool_name,
                "subject": subject_for(tool_name, args),
                "risk_level": verdict.map(|v| v.risk_level),
                "user_authorization": verdict.map(|v| v.user_authorization),
                "rationale": verdict.map(|v| v.rationale.as_str()),
                "duration_ms": duration.map(|d| d.as_millis() as u64),
                "suggest_mode_switch": suggest_mode_switch,
                "rules": rules,
            }),
        );
    }

    /// Judged auto: a sandbox denial is reported, never asked about.
    fn report_jail_denial(&self, judge: &JudgeSession, request: &EscalationRequest) {
        let call = judge
            .bash_calls
            .lock()
            .unwrap()
            .get(&request.command)
            .cloned();
        let tool_call_id = call.as_ref().and_then(|call| call.tool_call_id.clone());
        // Run-anyway must match the model's retry of the same call, so the
        // action keeps that call's arguments (its `workdir` included).
        let args = call
            .map(|call| call.args)
            .unwrap_or_else(|| json!({ "command": request.command }));
        let record = DecisionRecord::jail_denied(
            &self.conversation_id,
            tool_call_id.as_deref(),
            &request.command,
            &request.detail,
            &judge.model.label(),
        );
        let decision_id = record.id.clone();
        judge.record(record);
        tracing::info!(
            "🛡️ [permission] bash [command redacted] -> sandbox blocked {:?}, reported (run anyway available)",
            request.kind
        );
        self.remember_denial(&decision_id, "bash", &args, true);
        self.emit_marker(
            tool_call_id.as_deref(),
            "bash",
            &args,
            "jail_denied",
            Some(&decision_id),
            None,
            None,
            false,
        );
    }

    /// A prompt in `ask`. In a jail, a bash prompt is about an escape (or
    /// a forced signal): its approval authorizes the delta an `auto` allow
    /// would produce, and detected egress goes straight to the network
    /// card, so one action yields one card (ADR 08 §1).
    async fn ask_prompt(
        &self,
        ctx: &GateContext,
        tool_name: &str,
        args: &Value,
        subject: String,
        forced: Option<ForcedPrompt>,
    ) -> (CheckOutcome, String) {
        let jailed_bash = tool_name == "bash" && ctx.sandbox_available;
        match forced {
            // The network card: its answer sets the session flag (a human
            // may choose it), so the plan carries the write widening only.
            Some(ForcedPrompt {
                kind: ForcedPromptKind::Network,
                detail,
            }) if jailed_bash => {
                let plan = escape_delta(args, ctx, None);
                let forced = ForcedPrompt {
                    kind: ForcedPromptKind::Network,
                    detail: detail.clone(),
                };
                let proposals = self.rule_proposals(ctx, tool_name, args, Some(&forced), None);
                self.network_before_execution(args, subject, detail, plan, proposals)
                    .await
            }
            // Any other jailed bash card: a command flagged ahead of the
            // egress check (security -> unparsed -> egress) may contact the
            // network too. Its approval opens the network for that one run,
            // disclosed on the card, as an `auto` allow would — never a
            // second card after a network denial (ADR 08 single prompt).
            forced => {
                let plan = jailed_bash.then(|| {
                    let need = crate::shell_request::network_need(ctx.dialect, args);
                    escape_delta(args, ctx, need.as_deref())
                });
                let proposals =
                    self.rule_proposals(ctx, tool_name, args, forced.as_ref(), plan.as_ref());
                self.prompt(tool_name, args, subject, forced, plan, proposals)
                    .await
            }
        }
    }

    /// What "Always allow" and "Never" on a bash card would save (only
    /// when the host keeps rules and bash is jailed). "Always allow" is
    /// offered for network and out-of-root write escapes, never for a
    /// security signal or running outside the sandbox (INV-CX-2).
    /// An auto allow that opened the network for a jailed command offers
    /// "Always allow network for …" on its marker, so the next run of the
    /// same program needs no review. Nothing else is offered there.
    fn marker_rule_proposals(
        &self,
        ctx: &GateContext,
        tool_name: &str,
        args: &Value,
        delta: Option<&ExecutionDelta>,
    ) -> RuleProposals {
        let command = args.get("command").and_then(Value::as_str);
        let (Some(_), true, "bash", Some(command), Some(delta)) = (
            &self.environment.rules,
            ctx.sandbox_available,
            tool_name,
            command,
            delta,
        ) else {
            return RuleProposals::default();
        };
        if !delta.network || delta.unsandboxed {
            return RuleProposals::default();
        }
        let suggested = crate::shell_request::DeclaredRequest::from_args(args).suggested_rule;
        RuleProposals {
            allow: cli_rules::propose_network_rules(ctx.dialect, command, &suggested),
            deny: None,
        }
    }

    fn rule_proposals(
        &self,
        ctx: &GateContext,
        tool_name: &str,
        args: &Value,
        forced: Option<&ForcedPrompt>,
        plan: Option<&EscapePlan>,
    ) -> RuleProposals {
        let command = args.get("command").and_then(Value::as_str);
        let (Some(_), true, "bash", Some(command)) = (
            &self.environment.rules,
            ctx.sandbox_available,
            tool_name,
            command,
        ) else {
            return RuleProposals::default();
        };
        let deny = cli_rules::propose_deny_rules(ctx.dialect, command);
        let allow = match forced.map(|forced| forced.kind) {
            None | Some(ForcedPromptKind::Network) => {
                let suggested =
                    crate::shell_request::DeclaredRequest::from_args(args).suggested_rule;
                let needs_network =
                    forced.is_some() || plan.is_some_and(|plan| plan.network.is_some());
                let roots = plan
                    .and_then(|plan| plan.delta.as_ref())
                    .map(|delta| delta.writable_roots.clone())
                    .unwrap_or_default();
                let unbounded = plan.is_some_and(|plan| !plan.unbounded.is_empty());
                let mut rules: Vec<SavedRule> = Vec::new();
                let mut complete = !unbounded;
                if needs_network {
                    match cli_rules::propose_network_rules(ctx.dialect, command, &suggested) {
                        Some(found) => rules.extend(found),
                        None => complete = false,
                    }
                }
                if !roots.is_empty() {
                    match cli_rules::propose_write_rules(&roots) {
                        Some(found) => rules.extend(found),
                        None => complete = false,
                    }
                }
                (complete && !rules.is_empty()).then_some(rules)
            }
            Some(_) => None,
        };
        RuleProposals { allow, deny }
    }

    /// Proposals for a card after a sandboxed run was denied.
    fn escalation_proposals(&self, request: &EscalationRequest) -> RuleProposals {
        if self.environment.rules.is_none() {
            return RuleProposals::default();
        }
        let dialect = self.environment.dialect;
        RuleProposals {
            allow: (request.kind == EscalationKind::Network)
                .then(|| cli_rules::propose_network_rules(dialect, &request.command, &[]))
                .flatten(),
            deny: cli_rules::propose_deny_rules(dialect, &request.command),
        }
    }

    /// Save `rules` to the device's rule store (a user action on a card).
    async fn save_rules(&self, rules: &[SavedRule]) -> bool {
        let Some(store) = self.environment.rules.clone() else {
            return false;
        };
        let rules = rules.to_vec();
        match tokio::task::spawn_blocking(move || store.add(&rules)).await {
            Ok(Ok(saved)) => {
                tracing::info!("🛡️ [rules] Saved {} rule(s) from a card", saved.len());
                true
            }
            Ok(Err(err)) => {
                tracing::warn!("🛡️ [rules] Could not save rules: {err:#}");
                false
            }
            Err(err) => {
                tracing::warn!("🛡️ [rules] Save task failed: {err}");
                false
            }
        }
    }

    /// Authorize an approved escape's delta for the call's one execution.
    /// The bash tool notes the widening on the result (the audit channel).
    fn authorize_escape(&self, args: &Value, plan: &EscapePlan) {
        if let (Some(delta), Some(command)) =
            (&plan.delta, args.get("command").and_then(Value::as_str))
        {
            self.environment
                .deltas
                .authorize(command, bash_workdir(args), delta.clone());
        }
    }

    /// Pre-execution network card (jailed bash + egress). Approval sets
    /// the session flag and, for a command that also writes outside the
    /// roots, authorizes that widening too (one card, ADR 08 §1).
    async fn network_before_execution(
        &self,
        args: &Value,
        command: String,
        detail: String,
        plan: EscapePlan,
        proposals: RuleProposals,
    ) -> (CheckOutcome, String) {
        let decision = self
            .escalation_card(
                EscalationRequest {
                    command,
                    kind: EscalationKind::Network,
                    detail,
                },
                false,
                Some(&plan),
                Some(args),
                proposals,
            )
            .await;
        match decision {
            // A network rule was saved: this run gets network once, like
            // every later run the rule covers.
            EscalationDecision::RetryWithNetwork => {
                let mut delta = plan.delta.clone().unwrap_or_default();
                delta.network = true;
                self.authorize_escape(
                    args,
                    &EscapePlan {
                        delta: Some(delta),
                        ..plan
                    },
                );
                (
                    CheckOutcome::Allow,
                    "user: always allow (rule saved)".to_string(),
                )
            }
            EscalationDecision::AllowNetworkSession => {
                if let Some(flag) = &self.environment.network_flag {
                    flag.store(true, Ordering::SeqCst);
                }
                self.authorize_escape(args, &plan);
                (
                    CheckOutcome::Allow,
                    "user: allow network this session".to_string(),
                )
            }
            _ => (
                CheckOutcome::Deny(
                    "User did not allow network access for this command. Do not retry it; \
                     ask the user how to proceed."
                        .to_string(),
                ),
                "network card not allowed".to_string(),
            ),
        }
    }

    async fn prompt(
        &self,
        tool_name: &str,
        args: &Value,
        subject: String,
        forced: Option<ForcedPrompt>,
        escape: Option<EscapePlan>,
        proposals: RuleProposals,
    ) -> (CheckOutcome, String) {
        // Forced prompts are about this specific call: never offer a
        // session grant or remembering for them. Neither for a jailed bash
        // card (`escape` is set): it is about an escape, which the resolver
        // checks before any grant, so a grant would never apply.
        let (scope, remember) = match (&forced, &escape) {
            (Some(_), _) | (None, Some(_)) => (None, None),
            (None, None) => (
                grant_scope(tool_name, args, self.environment.dialect),
                self.persistent
                    .as_ref()
                    .and_then(|_| remember_scope(tool_name, args, self.environment.dialect)),
            ),
        };
        let (request_id, receiver) = self.registry.register(&self.conversation_id);
        let tier = serde_json::to_value(PermissionTier::for_tool(tool_name))
            .unwrap_or(Value::String("exec".into()));
        (self.emitter)(
            PERMISSION_REQUESTED_EVENT,
            json!({
                "conversation_id": self.conversation_id,
                "request_id": request_id,
                "tool_name": tool_name,
                "subject": subject,
                "arguments": args,
                "tier": tier,
                "warning": match &forced {
                    None => Value::Null,
                    Some(forced) => json!({ "kind": forced.kind, "detail": forced.detail }),
                },
                "grant": scope.as_ref().map_or(Value::Null, scope_payload),
                "remember": remember.as_ref().map_or(Value::Null, scope_payload),
                "escape": escape.as_ref().map_or(Value::Null, escape_payload),
                "declared": if tool_name == "bash" { declared_payload(args) } else { Value::Null },
                "rules": rules_payload(&proposals),
            }),
        );
        tracing::info!(
            "🛡️ [permission] Prompting for {} {} (request {})",
            tool_name,
            log_subject(tool_name, args),
            request_id
        );

        let answer = tokio::time::timeout(self.timeout, receiver).await;
        let remembered = if let Ok(Ok(ApprovalAnswer {
            decision: ApprovalDecision::AllowOnce | ApprovalDecision::AllowSession,
            remember: true,
        })) = &answer
            && let Some(remember) = &remember
        {
            self.remember_grant(tool_name, remember).await
        } else {
            false
        };
        let remembered_note = if remembered {
            ", remembered on this device"
        } else {
            ""
        };
        let decision = answer.map(|received| received.map(|answer| answer.decision));
        if let (
            Ok(Ok(
                ApprovalDecision::AllowOnce
                | ApprovalDecision::AllowSession
                | ApprovalDecision::AllowAlways,
            )),
            Some(plan),
        ) = (&decision, &escape)
        {
            self.authorize_escape(args, plan);
        }
        match decision {
            Ok(Ok(ApprovalDecision::AllowAlways)) => {
                let saved = match &proposals.allow {
                    Some(rules) => self.save_rules(rules).await,
                    None => false,
                };
                (
                    CheckOutcome::Allow,
                    if saved {
                        "user: always allow (rule saved)".to_string()
                    } else {
                        "user: allow once (no rule saved)".to_string()
                    },
                )
            }
            Ok(Ok(ApprovalDecision::DenyAlways)) => {
                if let Some(rules) = &proposals.deny {
                    self.save_rules(rules).await;
                }
                (
                    CheckOutcome::Deny(
                        "User denied this tool call and saved a rule to always deny it. Do not \
                         retry it; ask the user how to proceed."
                            .to_string(),
                    ),
                    "user: never (deny rule saved)".to_string(),
                )
            }
            Ok(Ok(ApprovalDecision::AllowOnce)) => (
                CheckOutcome::Allow,
                format!("user: allow once{remembered_note}"),
            ),
            Ok(Ok(ApprovalDecision::AllowSession)) => {
                if let Some(scope) = scope {
                    self.store_grant(&scope);
                }
                (
                    CheckOutcome::Allow,
                    format!("user: allow for this session{remembered_note}"),
                )
            }
            // Escalation answers never apply to a pre-execution prompt;
            // treat a mismatched answer as a denial (fail closed).
            Ok(Ok(
                ApprovalDecision::Deny
                | ApprovalDecision::RetryUnsandboxed
                | ApprovalDecision::AllowNetworkSession,
            )) => (
                CheckOutcome::Deny("User denied this tool call".to_string()),
                "user: deny".to_string(),
            ),
            Ok(Err(_dropped)) => {
                // The awaiting hook future was dropped (stream cancelled).
                self.emit_resolved(&request_id);
                (
                    CheckOutcome::Deny("Approval request cancelled".to_string()),
                    "approval cancelled".to_string(),
                )
            }
            Err(_elapsed) => {
                self.registry.resolve(&request_id, ApprovalDecision::Deny);
                self.emit_resolved(&request_id);
                (
                    CheckOutcome::Deny(TIMEOUT_DENY_REASON.to_string()),
                    "approval timed out".to_string(),
                )
            }
        }
    }
}

impl PermissionGate {
    /// Ask the user how to handle a command the OS sandbox blocked.
    /// Timeout, cancellation, and any non-escalation answer resolve to
    /// `Deny` (fail closed).
    pub async fn escalate(&self, request: EscalationRequest) -> EscalationDecision {
        // Judged auto never shows the FR-18 card: the denial becomes a
        // tool-result annotation plus a `jail-denied` marker whose
        // run-anyway retries once outside the sandbox.
        if let (_, Some(judge)) = self.settle().await {
            self.report_jail_denial(&judge, &request);
            return EscalationDecision::Reported;
        }
        let proposals = self.escalation_proposals(&request);
        self.escalation_card(request, true, None, None, proposals)
            .await
    }

    /// Show an escalation card. `retry_option` offers "run once outside
    /// the sandbox" (only meaningful after a sandboxed run failed);
    /// `escape` discloses a write widening the approval also carries;
    /// `args` (the call, before it ran) supplies its declaration.
    async fn escalation_card(
        &self,
        request: EscalationRequest,
        retry_option: bool,
        escape: Option<&EscapePlan>,
        args: Option<&Value>,
        proposals: RuleProposals,
    ) -> EscalationDecision {
        let (request_id, receiver) = self.registry.register(&self.conversation_id);
        let network = request.kind == EscalationKind::Network;
        (self.emitter)(
            PERMISSION_REQUESTED_EVENT,
            json!({
                "conversation_id": self.conversation_id,
                "request_id": request_id,
                "tool_name": "bash",
                "subject": request.command,
                "tier": "exec",
                "warning": {
                    "kind": match request.kind {
                        EscalationKind::Network => "sandbox_network",
                        EscalationKind::Credentials => "sandbox_credentials",
                        EscalationKind::Filesystem => "sandbox",
                        EscalationKind::Startup => "sandbox_startup",
                    },
                    "detail": request.detail,
                },
                "grant": Value::Null,
                "remember": Value::Null,
                "escalation": { "network_option": network, "retry_option": retry_option },
                "escape": escape.map_or(Value::Null, escape_payload),
                "declared": args.map_or(Value::Null, declared_payload),
                "rules": rules_payload(&proposals),
            }),
        );
        tracing::info!(
            "🛡️ [permission] Sandbox escalation (request {})",
            request_id
        );
        let (decision, how) = match tokio::time::timeout(self.timeout, receiver).await {
            Ok(Ok(answer)) => match answer.decision {
                ApprovalDecision::RetryUnsandboxed if retry_option => (
                    EscalationDecision::RetryUnsandboxed,
                    "user: run once outside the sandbox",
                ),
                ApprovalDecision::AllowNetworkSession if network => (
                    EscalationDecision::AllowNetworkSession,
                    "user: allow network this session",
                ),
                ApprovalDecision::AllowAlways if network && proposals.allow.is_some() => {
                    if self
                        .save_rules(proposals.allow.as_deref().unwrap_or_default())
                        .await
                    {
                        (
                            EscalationDecision::RetryWithNetwork,
                            "user: always allow network (rule saved)",
                        )
                    } else {
                        (EscalationDecision::Deny, "rule could not be saved")
                    }
                }
                ApprovalDecision::DenyAlways => {
                    if let Some(deny) = &proposals.deny {
                        self.save_rules(deny).await;
                    }
                    (EscalationDecision::Deny, "user: never (deny rule saved)")
                }
                _ => (EscalationDecision::Deny, "user: deny"),
            },
            Ok(Err(_dropped)) => {
                self.emit_resolved(&request_id);
                (EscalationDecision::Deny, "card cancelled")
            }
            Err(_elapsed) => {
                self.registry.resolve(&request_id, ApprovalDecision::Deny);
                self.emit_resolved(&request_id);
                (EscalationDecision::Deny, "card timed out")
            }
        };
        tracing::info!(
            "🛡️ [permission] Sandbox escalation (request {}) -> {}",
            request_id,
            how
        );
        decision
    }
}

/// Longest non-secret subject kept on a log line.
const LOG_TEXT_CHARS: usize = 200;

/// `text` on one line, bounded, for INFO lines.
fn log_text(text: &str) -> String {
    let flat: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let total = flat.chars().count();
    if total <= LOG_TEXT_CHARS {
        return flat;
    }
    let kept: String = flat.chars().take(LOG_TEXT_CHARS).collect();
    format!("{kept}… (+{} chars)", total - LOG_TEXT_CHARS)
}

/// The INFO line of one gate decision: what ran or not, and why.
fn decision_line(tool_name: &str, args: &Value, outcome: &CheckOutcome, source: &str) -> String {
    match outcome {
        CheckOutcome::Allow => format!(
            "🛡️ [permission] {} {} -> allowed ({})",
            tool_name,
            log_subject(tool_name, args),
            source
        ),
        CheckOutcome::Deny(_) => format!(
            "🛡️ [permission] {} {} -> denied ({})",
            tool_name,
            log_subject(tool_name, args),
            source
        ),
    }
}

/// The call's subject for log lines.
fn log_subject(tool_name: &str, args: &Value) -> String {
    // Omit payloads rather than guessing which shell arguments or URL parts
    // contain secrets. Reasons and judge rationale can echo those payloads too.
    match tool_name {
        "bash" => "[command redacted]".to_string(),
        "web_fetch" => "[URL redacted]".to_string(),
        _ => log_text(&subject_for(tool_name, args)),
    }
}

/// A verdict axis as its wire name (`high`, `unknown`, ...).
fn wire_name<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_value(value)
        .ok()
        .and_then(|v| v.as_str().map(str::to_string))
        .unwrap_or_default()
}

/// Why the resolver allowed a call without asking, for the log.
fn allow_source(
    mode: PermissionMode,
    ctx: &GateContext,
    tool_name: &str,
    args: &Value,
) -> &'static str {
    if mode == PermissionMode::Yolo {
        return "yolo mode";
    }
    if tool_name == "bash" && args.get("command").and_then(Value::as_str).is_none() {
        return "no command (the tool reports it)";
    }
    if tool_name == crate::tools::ASK_USER_TOOL_NAME {
        return "the user answers in the question dialog";
    }
    if PermissionTier::for_tool(tool_name) == PermissionTier::Read {
        return "read-only tool";
    }
    if tool_name == "bash" && ctx.sandbox_available {
        return "runs in the sandbox";
    }
    if mode == PermissionMode::Auto
        && matches!(tool_name, "edit" | "write")
        && let (Some(path), Some(workspace)) = (
            args.get("path").and_then(Value::as_str),
            ctx.workspace.as_deref(),
        )
        && crate::permission::inside_workspace(path, workspace)
    {
        return "inside the workspace";
    }
    "session or remembered grant"
}

/// [`SandboxEscalator`] backed by the conversation's approval gate.
pub struct GateEscalator(pub Arc<PermissionGate>);

impl SandboxEscalator for GateEscalator {
    fn escalate<'a>(
        &'a self,
        request: EscalationRequest,
    ) -> Pin<Box<dyn Future<Output = EscalationDecision> + Send + 'a>> {
        Box::pin(self.0.escalate(request))
    }
}

/// Wire shape of an approval's widening in `permission-requested`: the
/// directories it opens for the one execution, the egress it opens the
/// network for (that run only), and the targets no bounded widening can
/// open (they run jailed; a denial card follows).
fn escape_payload(plan: &EscapePlan) -> Value {
    let paths = |paths: &[PathBuf]| -> Vec<String> {
        paths.iter().map(|p| p.display().to_string()).collect()
    };
    let roots = plan
        .delta
        .as_ref()
        .map(|delta| paths(&delta.writable_roots))
        .unwrap_or_default();
    let outside = plan.delta.as_ref().is_some_and(|delta| delta.unsandboxed);
    if roots.is_empty() && plan.unbounded.is_empty() && plan.network.is_none() && !outside {
        return Value::Null;
    }
    json!({
        "writable_roots": roots,
        "unbounded": paths(&plan.unbounded),
        "network": plan.network,
        "outside": outside,
    })
}

/// What a card's "Always allow" and "Never" would save.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct RuleProposals {
    allow: Option<Vec<SavedRule>>,
    deny: Option<Vec<SavedRule>>,
}

/// Wire shape of a card's rule proposals; `null` when it offers neither.
fn rules_payload(proposals: &RuleProposals) -> Value {
    if proposals.allow.is_none() && proposals.deny.is_none() {
        return Value::Null;
    }
    json!({ "allow": proposals.allow, "deny": proposals.deny })
}

/// Wire shape of a shell call's declaration (`justification`, the
/// suggested rule) on a card; `null` when the call declares nothing the
/// card shows.
fn declared_payload(args: &Value) -> Value {
    let declared = crate::shell_request::DeclaredRequest::from_args(args);
    if declared.justification.is_none() && declared.suggested_rule.is_empty() {
        return Value::Null;
    }
    json!({
        "justification": declared.justification,
        "suggested_rule": declared.suggested_rule,
    })
}

/// Wire shape of a grant scope in `permission-requested`.
fn scope_payload(scope: &GrantScope) -> Value {
    match scope {
        GrantScope::BashCommands(bases) => json!({ "kind": "bash", "bases": bases }),
        GrantScope::Tool(tool) => json!({ "kind": "tool", "tool": tool }),
        GrantScope::ServerTool { server, tool } => {
            json!({ "kind": "server_tool", "server": server, "tool": tool })
        }
        GrantScope::WriteDirectory { tool, dir } => {
            json!({ "kind": "directory", "tool": tool, "dir": dir.display().to_string() })
        }
    }
}

/// One review, bounded by `timeout` (retries included). `what` names the
/// call in the timeout warning.
#[allow(clippy::too_many_arguments)]
async fn timed_review(
    model: Arc<dyn JudgeModel>,
    params: JudgeParams,
    posture: Posture,
    transcript: crate::judgment::AssembledTranscript,
    request: JudgmentRequest,
    cancel: CancellationToken,
    timeout: Duration,
    what: String,
) -> Review {
    let started = std::time::Instant::now();
    match tokio::time::timeout(
        timeout,
        review_engine::review(
            model.as_ref(),
            &params,
            &posture,
            &transcript,
            &request,
            &cancel,
        ),
    )
    .await
    {
        Ok(review) => review,
        Err(_elapsed) => {
            tracing::warn!("🛡️ [auto_review] Review of {what} exceeded {timeout:?}");
            Review {
                outcome: ReviewOutcome::Failed {
                    failure: ReviewFailure::Unavailable(
                        "the review did not finish in time".to_string(),
                    ),
                },
                attempts: 2,
                duration: started.elapsed(),
                model: model.label(),
                max_tokens: params.max_tokens,
            }
        }
    }
}

/// rig hook that routes every tool call through the gate. Attached in
/// `build_agent` when `AgentConfig.permission_gate` is set.
pub struct PermissionHook {
    gate: Arc<PermissionGate>,
}

impl PermissionHook {
    pub fn new(gate: Arc<PermissionGate>) -> Self {
        Self { gate }
    }
}

impl AgentHook for PermissionHook {
    /// The model's turn is complete and its tool calls are about to run:
    /// settle the turn's mode if they need it (the deferred
    /// judge's probe), then start their reviews together.
    fn on_model_turn_finished(
        &self,
        _ctx: &HookContext,
        event: ModelTurnFinished<'_>,
    ) -> impl Future<Output = ModelTurnAction> + Send {
        let calls: Vec<(String, Value)> = event
            .content
            .iter()
            .filter_map(|content| match content {
                rig::message::AssistantContent::ToolCall(call) => Some((
                    call.function.name.to_string(),
                    Value::Object(call.function.arguments.clone()),
                )),
                _ => None,
            })
            .collect();
        let gate = self.gate.clone();
        async move {
            if !calls.is_empty() {
                gate.settle_for(&calls).await;
                gate.prefetch_reviews(&calls);
            }
            ModelTurnAction::Continue
        }
    }

    fn on_dispatch(
        &self,
        _ctx: &HookContext,
        event: DispatchEvent<'_>,
    ) -> impl Future<Output = DispatchAction> + Send {
        let call = match (event.tool_name(), event.tool_args()) {
            (Some(name), Some(args)) => Some((
                name.to_string(),
                serde_json::from_str::<Value>(args).unwrap_or(Value::Null),
                event.call_id.map(|id| id.wire().into_owned()),
            )),
            _ => None,
        };
        let gate = self.gate.clone();
        async move {
            let Some((tool_name, args, tool_call_id)) = call else {
                return DispatchAction::Proceed;
            };
            // The gate logs every decision itself.
            let outcome = gate
                .check_call(tool_call_id.as_deref(), &tool_name, &args)
                .await;
            to_action(outcome)
        }
    }

    /// Images inside text results (`data:image/...;base64,` lines from the
    /// read tool) go to the model as image blocks, not as base64 text.
    fn on_outcome(
        &self,
        _ctx: &HookContext,
        event: OutcomeEvent<'_>,
    ) -> impl Future<Output = OutcomeAction> + Send {
        let action = event
            .tool_result()
            .and_then(|result| result.output().as_text())
            .and_then(crate::tool_images::tool_result_content)
            .and_then(|content| rig::tool::ToolOutput::content(content).ok())
            .map(|output| OutcomeAction::rewrite_tool_output(&event, output))
            .unwrap_or(OutcomeAction::Proceed);
        async move { action }
    }
}

/// Map a gate outcome onto the rig hook action. A skip delivers the
/// denial verbatim to the model as the tool result.
fn to_action(outcome: CheckOutcome) -> DispatchAction {
    match outcome {
        CheckOutcome::Allow => DispatchAction::Proceed,
        CheckOutcome::Deny(reason) => {
            DispatchAction::skip(format!("{PERMISSION_DENIED_PREFIX}{reason}"))
        }
    }
}

#[cfg(test)]
mod tests;
