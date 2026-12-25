use super::*;
use crate::cli_rules::{RuleStore, SavedRule};
use crate::permission::resolve;

/// Captured (event, payload) pairs.
type Capture = Arc<Mutex<Vec<(String, Value)>>>;

fn test_emitter() -> (PermissionEmitter, Capture) {
    let captured: Capture = Arc::new(Mutex::new(Vec::new()));
    let sink = captured.clone();
    (
        Arc::new(move |event: &str, payload: Value| {
            sink.lock().unwrap().push((event.to_string(), payload));
        }),
        captured,
    )
}

struct Fixture {
    gate: Arc<PermissionGate>,
    registry: Arc<ApprovalRegistry>,
    grants: GrantStore,
    captured: Capture,
}

fn fixture(mode: PermissionMode) -> Fixture {
    fixture_with_store(mode, None)
}

fn fixture_with_store(mode: PermissionMode, store: Option<PersistentGrantStore>) -> Fixture {
    let registry = ApprovalRegistry::new();
    let grants: GrantStore = Arc::new(Mutex::new(HashMap::new()));
    let (emitter, captured) = test_emitter();
    let mut gate = PermissionGate::with_timeout(
        "conv-1".to_string(),
        mode,
        grants.clone(),
        registry.clone(),
        emitter,
        APPROVAL_TIMEOUT,
    );
    gate.persistent = store;
    let gate = Arc::new(gate);
    Fixture {
        gate,
        registry,
        grants,
        captured,
    }
}

fn bash(command: &str) -> Value {
    json!({ "command": command })
}

#[tokio::test]
async fn yolo_allows_without_asking() {
    let f = fixture(PermissionMode::Yolo);
    assert_eq!(
        f.gate.check("bash", &bash("cargo test")).await,
        CheckOutcome::Allow
    );
    assert!(f.captured.lock().unwrap().is_empty());
    assert_eq!(f.registry.pending_count(), 0);
}

#[tokio::test]
async fn blocklist_denies_without_prompt() {
    let f = fixture(PermissionMode::Ask);
    assert!(matches!(
        f.gate.check("bash", &bash("rm -rf /")).await,
        CheckOutcome::Deny(_)
    ));
    assert!(f.captured.lock().unwrap().is_empty());
}

/// Poll the captured events for the `expect_ordinal`-th permission
/// request and answer it. Ordinal, not "latest": with concurrent
/// prompts the latest captured event may still be a stale one whose
/// registry entry is gone. Runs on the test side so `check` can block
/// on its receiver without deadlocking.
/// How long a test waits for an expected approval card: a card that never
/// comes fails the test instead of hanging the suite.
const PROMPT_WAIT: Duration = Duration::from_secs(10);

async fn answer_when_prompted(
    registry: &ApprovalRegistry,
    captured: &Capture,
    decision: ApprovalDecision,
    expect_ordinal: usize,
) {
    let deadline = std::time::Instant::now() + PROMPT_WAIT;
    let request_id = loop {
        let found = captured
            .lock()
            .unwrap()
            .iter()
            .filter(|(event, _)| event.as_str() == PERMISSION_REQUESTED_EVENT)
            .nth(expect_ordinal)
            .map(|(_, payload)| payload["request_id"].as_str().unwrap().to_string());
        if let Some(id) = found {
            break id;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no approval card #{expect_ordinal} within {PROMPT_WAIT:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    assert!(registry.resolve(&request_id, decision));
}

#[tokio::test]
async fn ask_prompts_and_allow_once_does_not_cache() {
    let f = fixture(PermissionMode::Ask);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move {
            gate.check("write", &json!({"path": "/tmp/a", "content": "x"}))
                .await
        }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowOnce, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    // No session grant stored: the next write prompts again.
    assert!(matches!(
        resolve(
            PermissionMode::Ask,
            "write",
            &json!({"path": "/tmp/b"}),
            &f.grants
                .lock()
                .unwrap()
                .get("conv-1")
                .cloned()
                .unwrap_or_default()
        ),
        GateDecision::Prompt { .. }
    ));
}

#[tokio::test]
async fn allow_session_caches_grant() {
    let f = fixture(PermissionMode::Ask);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("git status")).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowSession, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    // Grant cached: the same subcommand runs without a new prompt.
    assert_eq!(
        f.gate.check("bash", &bash("git status --short")).await,
        CheckOutcome::Allow
    );
    // Another subcommand of the same base prompts again.
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("git push --force")).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 1).await;
    assert!(matches!(task.await.unwrap(), CheckOutcome::Deny(_)));
}

/// Read-only calls run side by side, and some of them still prompt (a
/// fetch into a private network): their cards come one at a time.
#[tokio::test]
async fn a_second_card_waits_until_the_first_is_answered() {
    let f = fixture(PermissionMode::Ask);
    let fetch = |url: &'static str| {
        let gate = f.gate.clone();
        tokio::spawn(async move { gate.check("web_fetch", &json!({ "url": url })).await })
    };
    let first = fetch("http://192.168.1.10/a");
    let second = fetch("http://192.168.1.11/b");
    let deadline = std::time::Instant::now() + PROMPT_WAIT;
    while requested_payloads(&f.captured).is_empty() {
        assert!(std::time::Instant::now() < deadline, "no approval card");
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // Give the second call every chance to ask too.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(requested_payloads(&f.captured).len(), 1);
    assert_eq!(f.registry.pending_count(), 1);
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 0).await;
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 1).await;
    assert!(matches!(first.await.unwrap(), CheckOutcome::Deny(_)));
    assert!(matches!(second.await.unwrap(), CheckOutcome::Deny(_)));
}

/// A call that waited for another's card decides again: the session grant
/// that card minted covers it, so it never asks.
#[tokio::test]
async fn a_grant_from_one_card_covers_a_waiting_call() {
    let f = fixture(PermissionMode::Ask);
    let run = || {
        let gate = f.gate.clone();
        tokio::spawn(async move { gate.check("bash", &bash("git status")).await })
    };
    let first = run();
    let second = run();
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowSession, 0).await;
    assert_eq!(first.await.unwrap(), CheckOutcome::Allow);
    assert_eq!(second.await.unwrap(), CheckOutcome::Allow);
    assert_eq!(requested_payloads(&f.captured).len(), 1);
}

#[tokio::test]
async fn allow_session_mcp_grants_only_that_server_tool() {
    let f = fixture(PermissionMode::Ask);
    let call = json!({"server": "srv", "tool": "fetch"});
    let task = tokio::spawn({
        let gate = f.gate.clone();
        let call = call.clone();
        async move { gate.check("mcp_tool_use", &call).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowSession, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    // Same server/tool runs without a new prompt.
    assert_eq!(
        f.gate.check("mcp_tool_use", &call).await,
        CheckOutcome::Allow
    );
    // A different tool on the same server prompts again.
    let other = json!({"server": "srv", "tool": "delete"});
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("mcp_tool_use", &other).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 1).await;
    assert!(matches!(task.await.unwrap(), CheckOutcome::Deny(_)));
}

/// An `ask` gate whose MCP hints are filled after construction, as the
/// streaming layer does once servers connect.
fn mcp_hint_fixture(hints: McpToolHints) -> Fixture {
    let registry = ApprovalRegistry::new();
    let grants: GrantStore = Arc::new(Mutex::new(HashMap::new()));
    let (emitter, captured) = test_emitter();
    let handle = McpToolHintsHandle::default();
    let gate = PermissionGate::with_environment(
        "conv-1".to_string(),
        PermissionMode::Ask,
        grants.clone(),
        registry.clone(),
        emitter,
        GateEnvironment {
            mcp_tool_hints: handle.clone(),
            ..GateEnvironment::default()
        },
    );
    handle
        .write()
        .unwrap()
        .insert(McpToolHints::key("srv", "tool"), hints);
    Fixture {
        gate,
        registry,
        grants,
        captured,
    }
}

#[tokio::test]
async fn trusted_read_only_mcp_tool_runs_without_prompt() {
    let f = mcp_hint_fixture(McpToolHints {
        read_only: true,
        destructive: false,
        trusted: true,
    });
    let call = json!({"server": "srv", "tool": "tool"});
    assert_eq!(
        f.gate.check("mcp_tool_use", &call).await,
        CheckOutcome::Allow
    );
    assert!(f.captured.lock().unwrap().is_empty());
}

#[tokio::test]
async fn destructive_mcp_tool_prompts_despite_session_grant() {
    let f = mcp_hint_fixture(McpToolHints {
        read_only: false,
        destructive: true,
        trusted: false,
    });
    f.grants
        .lock()
        .unwrap()
        .entry("conv-1".to_string())
        .or_default()
        .grant_server_tool("srv", "tool");
    let call = json!({"server": "srv", "tool": "tool"});
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("mcp_tool_use", &call).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 0).await;
    assert!(matches!(task.await.unwrap(), CheckOutcome::Deny(_)));
    let payload = f
        .captured
        .lock()
        .unwrap()
        .iter()
        .find(|(event, _)| event.as_str() == PERMISSION_REQUESTED_EVENT)
        .map(|(_, payload)| payload.clone())
        .unwrap();
    assert_eq!(payload["warning"]["kind"], "mcp_destructive");
    assert_eq!(
        payload["grant"],
        Value::Null,
        "forced prompts offer no grant"
    );
}

#[tokio::test]
async fn requested_payload_carries_structured_grant() {
    let f = fixture(PermissionMode::Ask);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("git status && git push")).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 0).await;
    task.await.unwrap();
    let payload = f
        .captured
        .lock()
        .unwrap()
        .iter()
        .find(|(event, _)| event.as_str() == PERMISSION_REQUESTED_EVENT)
        .map(|(_, payload)| payload.clone())
        .expect("permission-requested emitted");
    assert_eq!(
        payload["grant"],
        json!({ "kind": "bash", "bases": ["git push", "git status"] })
    );
}

#[tokio::test]
async fn deny_answer_denies_with_reason() {
    let f = fixture(PermissionMode::Ask);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("npm install")).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 0).await;
    assert_eq!(
        task.await.unwrap(),
        CheckOutcome::Deny("User denied this tool call".to_string())
    );
}

#[tokio::test]
async fn cancel_conversation_denies_pending() {
    let registry = ApprovalRegistry::new();
    let grants: GrantStore = Arc::new(Mutex::new(HashMap::new()));
    let (emitter, _captured) = test_emitter();
    let gate = PermissionGate::new(
        "conv-2".to_string(),
        PermissionMode::Ask,
        grants,
        registry.clone(),
        emitter,
    );
    let gate_task = tokio::spawn(async move { gate.check("bash", &bash("ls")).await });
    tokio::time::sleep(Duration::from_millis(50)).await;
    let closed = registry.cancel_conversation("conv-2");
    assert_eq!(closed.len(), 1);
    assert_eq!(
        gate_task.await.unwrap(),
        CheckOutcome::Deny("Approval request cancelled".to_string())
    );
    assert_eq!(registry.pending_count(), 0);
}

#[tokio::test]
async fn timeout_denies_and_emits_resolved() {
    let registry = ApprovalRegistry::new();
    let grants: GrantStore = Arc::new(Mutex::new(HashMap::new()));
    let (emitter, captured) = test_emitter();
    let gate = Arc::new(PermissionGate::with_timeout(
        "conv-3".to_string(),
        PermissionMode::Ask,
        grants,
        registry.clone(),
        emitter,
        Duration::from_millis(30),
    ));
    let outcome = gate.check("bash", &bash("ls")).await;
    assert_eq!(outcome, CheckOutcome::Deny(TIMEOUT_DENY_REASON.to_string()));
    assert_eq!(registry.pending_count(), 0);
    let events: Vec<String> = captured
        .lock()
        .unwrap()
        .iter()
        .map(|(event, _)| event.clone())
        .collect();
    assert!(events.contains(&PERMISSION_RESOLVED_EVENT.to_string()));
}

#[test]
fn approval_decision_parses_wire_values() {
    assert_eq!(
        ApprovalDecision::parse("allow-once"),
        Some(ApprovalDecision::AllowOnce)
    );
    assert_eq!(
        ApprovalDecision::parse("allow-session"),
        Some(ApprovalDecision::AllowSession)
    );
    assert_eq!(
        ApprovalDecision::parse("deny"),
        Some(ApprovalDecision::Deny)
    );
    assert_eq!(
        ApprovalDecision::parse("retry-unsandboxed"),
        Some(ApprovalDecision::RetryUnsandboxed)
    );
    assert_eq!(
        ApprovalDecision::parse("allow-network-session"),
        Some(ApprovalDecision::AllowNetworkSession)
    );
    assert_eq!(ApprovalDecision::parse("bogus"), None);
}

#[test]
fn to_action_maps_outcomes_onto_rig_actions() {
    assert!(matches!(
        to_action(CheckOutcome::Allow),
        rig::agent::DispatchAction::Proceed
    ));
    let denied = to_action(CheckOutcome::Deny("nope".into()));
    assert!(
        format!("{denied:?}").contains("Permission denied: nope"),
        "a denial skips the call with its reason: {denied:?}"
    );
}

#[tokio::test]
async fn forced_prompt_carries_warning_and_offers_no_grant() {
    let f = fixture(PermissionMode::Ask);
    f.grants
        .lock()
        .unwrap()
        .entry("conv-1".to_string())
        .or_default()
        .grant_bash_commands(&["curl"]);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("curl https://example.com")).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowOnce, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    let payload = f
        .captured
        .lock()
        .unwrap()
        .iter()
        .find(|(event, _)| event.as_str() == PERMISSION_REQUESTED_EVENT)
        .map(|(_, payload)| payload.clone())
        .expect("permission-requested emitted");
    assert_eq!(payload["warning"]["kind"], json!("network"));
    assert!(
        payload["warning"]["detail"]
            .as_str()
            .unwrap()
            .contains("example.com")
    );
    assert_eq!(payload["grant"], Value::Null);
}

#[tokio::test]
async fn unforced_prompt_has_null_warning() {
    let f = fixture(PermissionMode::Ask);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("cargo test")).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 0).await;
    task.await.unwrap();
    let payload = f.captured.lock().unwrap()[0].1.clone();
    assert_eq!(payload["warning"], Value::Null);
    assert_eq!(
        payload["grant"],
        json!({ "kind": "bash", "bases": ["cargo test"] })
    );
}

#[test]
fn forget_conversation_grants_removes_only_that_conversation() {
    let grants: GrantStore = Arc::new(Mutex::new(HashMap::new()));
    {
        let mut store = grants.lock().unwrap();
        store.entry("a".into()).or_default().grant_tool("edit");
        store.entry("b".into()).or_default().grant_tool("edit");
    }
    assert!(forget_conversation_grants(&grants, "a"));
    assert!(!forget_conversation_grants(&grants, "a"));
    let store = grants.lock().unwrap();
    assert!(!store.contains_key("a"));
    assert!(store.contains_key("b"));
}

fn requested_payloads(captured: &Capture) -> Vec<Value> {
    captured
        .lock()
        .unwrap()
        .iter()
        .filter(|(event, _)| event.as_str() == PERMISSION_REQUESTED_EVENT)
        .map(|(_, payload)| payload.clone())
        .collect()
}

/// Answer the `ordinal`-th request with the remember toggle on.
async fn answer_remembering(
    registry: &ApprovalRegistry,
    captured: &Capture,
    decision: ApprovalDecision,
    ordinal: usize,
) {
    let deadline = std::time::Instant::now() + PROMPT_WAIT;
    let request_id = loop {
        if let Some(payload) = requested_payloads(captured).get(ordinal) {
            break payload["request_id"].as_str().unwrap().to_string();
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no approval card #{ordinal} within {PROMPT_WAIT:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    assert!(registry.answer(
        &request_id,
        ApprovalAnswer {
            decision,
            remember: true
        }
    ));
}

#[tokio::test]
async fn remembered_grant_applies_in_a_new_conversation() {
    let dir = tempfile::tempdir().unwrap();
    let store = PersistentGrantStore::new(dir.path().join("permission_grants.db"));
    let f = fixture_with_store(PermissionMode::Ask, Some(store.clone()));
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("cargo test")).await }
    });
    answer_remembering(&f.registry, &f.captured, ApprovalDecision::AllowOnce, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    assert_eq!(
        requested_payloads(&f.captured)[0]["remember"],
        json!({ "kind": "bash", "bases": ["cargo test"] })
    );
    assert!(store.keys().unwrap().contains("bash:cargo test"));

    // A fresh gate (another conversation, empty session grants) on the
    // same device runs the remembered command without prompting.
    let other = fixture_with_store(PermissionMode::Ask, Some(store));
    assert_eq!(
        other.gate.check("bash", &bash("cargo test --lib")).await,
        CheckOutcome::Allow
    );
    assert!(requested_payloads(&other.captured).is_empty());
}

#[tokio::test]
async fn forced_prompt_cannot_be_remembered() {
    let dir = tempfile::tempdir().unwrap();
    let store = PersistentGrantStore::new(dir.path().join("permission_grants.db"));
    let f = fixture_with_store(PermissionMode::Ask, Some(store.clone()));
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("echo $(whoami)")).await }
    });
    answer_remembering(&f.registry, &f.captured, ApprovalDecision::AllowOnce, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    assert_eq!(requested_payloads(&f.captured)[0]["remember"], Value::Null);
    assert!(store.keys().unwrap().is_empty());
    assert!(!store.path().exists(), "no grant file should be created");
}

#[tokio::test]
async fn denied_answer_never_remembers() {
    let dir = tempfile::tempdir().unwrap();
    let store = PersistentGrantStore::new(dir.path().join("permission_grants.db"));
    let f = fixture_with_store(PermissionMode::Ask, Some(store.clone()));
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("cargo test")).await }
    });
    answer_remembering(&f.registry, &f.captured, ApprovalDecision::Deny, 0).await;
    assert!(matches!(task.await.unwrap(), CheckOutcome::Deny(_)));
    assert!(store.keys().unwrap().is_empty());
}

#[tokio::test]
async fn file_tool_remembers_the_directory_not_the_tool() {
    let dir = tempfile::tempdir().unwrap();
    let store = PersistentGrantStore::new(dir.path().join("permission_grants.db"));
    let work = dir.path().canonicalize().unwrap().join("work");
    std::fs::create_dir_all(&work).unwrap();
    let f = fixture_with_store(PermissionMode::Ask, Some(store.clone()));
    let target = work.join("a.txt");
    let task = tokio::spawn({
        let gate = f.gate.clone();
        let path = target.to_str().unwrap().to_string();
        async move {
            gate.check("write", &json!({ "path": path, "content": "x" }))
                .await
        }
    });
    answer_remembering(&f.registry, &f.captured, ApprovalDecision::AllowOnce, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    assert_eq!(
        requested_payloads(&f.captured)[0]["remember"],
        json!({ "kind": "directory", "tool": "write", "dir": work.display().to_string() })
    );
    let other = fixture_with_store(PermissionMode::Ask, Some(store));
    let sibling = work.join("b.txt");
    assert_eq!(
        other
            .gate
            .check("edit", &json!({ "path": sibling.to_str().unwrap() }))
            .await,
        CheckOutcome::Allow
    );
}

fn escalation(kind: EscalationKind) -> EscalationRequest {
    EscalationRequest {
        command: "curl https://example.com".to_string(),
        kind,
        detail: "curl: (6) Could not resolve host: example.com".to_string(),
    }
}

#[tokio::test]
async fn escalation_prompt_carries_options_and_maps_answers() {
    let f = fixture(PermissionMode::Ask);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.escalate(escalation(EscalationKind::Network)).await }
    });
    answer_when_prompted(
        &f.registry,
        &f.captured,
        ApprovalDecision::AllowNetworkSession,
        0,
    )
    .await;
    assert_eq!(task.await.unwrap(), EscalationDecision::AllowNetworkSession);
    let payload = requested_payloads(&f.captured)[0].clone();
    assert_eq!(payload["warning"]["kind"], json!("sandbox_network"));
    assert_eq!(payload["escalation"]["network_option"], json!(true));
    assert_eq!(payload["grant"], Value::Null);
    assert_eq!(payload["remember"], Value::Null);
}

#[tokio::test]
async fn credential_escalation_offers_a_retry_without_network() {
    let f = fixture(PermissionMode::Ask);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.escalate(escalation(EscalationKind::Credentials)).await }
    });
    answer_when_prompted(
        &f.registry,
        &f.captured,
        ApprovalDecision::RetryUnsandboxed,
        0,
    )
    .await;
    assert_eq!(task.await.unwrap(), EscalationDecision::RetryUnsandboxed);
    let payload = requested_payloads(&f.captured)[0].clone();
    assert_eq!(payload["warning"]["kind"], json!("sandbox_credentials"));
    assert_eq!(payload["escalation"]["network_option"], json!(false));
    assert_eq!(payload["escalation"]["retry_option"], json!(true));
}

#[tokio::test]
async fn network_answer_to_filesystem_escalation_is_denied() {
    let f = fixture(PermissionMode::Ask);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.escalate(escalation(EscalationKind::Filesystem)).await }
    });
    answer_when_prompted(
        &f.registry,
        &f.captured,
        ApprovalDecision::AllowNetworkSession,
        0,
    )
    .await;
    assert_eq!(task.await.unwrap(), EscalationDecision::Deny);
    assert_eq!(
        requested_payloads(&f.captured)[0]["escalation"]["network_option"],
        json!(false)
    );
}

#[tokio::test]
async fn escalation_answers_to_ordinary_prompts_deny() {
    let f = fixture(PermissionMode::Ask);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("cargo test")).await }
    });
    answer_when_prompted(
        &f.registry,
        &f.captured,
        ApprovalDecision::RetryUnsandboxed,
        0,
    )
    .await;
    assert!(matches!(task.await.unwrap(), CheckOutcome::Deny(_)));
}

#[tokio::test]
async fn cancelled_escalation_denies() {
    let f = fixture(PermissionMode::Ask);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.escalate(escalation(EscalationKind::Filesystem)).await }
    });
    while requested_payloads(&f.captured).is_empty() {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    f.registry.cancel_conversation("conv-1");
    assert_eq!(task.await.unwrap(), EscalationDecision::Deny);
}

#[test]
fn ask_and_auto_share_the_jail_and_yolo_never_uses_it() {
    assert!(sandbox_enabled_for(PermissionMode::Auto));
    assert!(sandbox_enabled_for(PermissionMode::Ask));
    assert!(!sandbox_enabled_for(PermissionMode::Yolo));
}

#[test]
fn auto_runs_as_ask_without_an_eligible_judge() {
    use review_engine::AutoResolution::{Ask, Judged};
    assert_eq!(
        effective_mode(PermissionMode::Auto, Ask),
        PermissionMode::Ask
    );
    assert_eq!(
        effective_mode(PermissionMode::Auto, Judged),
        PermissionMode::Auto
    );
    assert_eq!(
        effective_mode(PermissionMode::Yolo, Ask),
        PermissionMode::Yolo
    );
    assert_eq!(
        effective_mode(PermissionMode::Ask, Judged),
        PermissionMode::Ask
    );
}

/// Jailed `ask` (the old ineligible-judge `auto` posture, ADR 08 §3).
fn jailed_ask_fixture(network: Arc<AtomicBool>) -> Fixture {
    jailed_ask_fixture_with(network, std::env::temp_dir(), ExecutionDeltas::default())
}

fn jailed_ask_fixture_with(
    network: Arc<AtomicBool>,
    workspace: PathBuf,
    deltas: ExecutionDeltas,
) -> Fixture {
    jailed_ask_fixture_with_rules(network, workspace, deltas, None)
}

fn jailed_ask_fixture_with_rules(
    network: Arc<AtomicBool>,
    workspace: PathBuf,
    deltas: ExecutionDeltas,
    rules: Option<RuleStore>,
) -> Fixture {
    let registry = ApprovalRegistry::new();
    let grants: GrantStore = Arc::new(Mutex::new(HashMap::new()));
    let (emitter, captured) = test_emitter();
    let gate = PermissionGate::with_environment(
        "conv-1".to_string(),
        PermissionMode::Ask,
        grants.clone(),
        registry.clone(),
        emitter,
        GateEnvironment {
            workspace: Some(workspace),
            sandbox_available: true,
            network_flag: Some(network),
            scratch_dir: None,
            judge: None,
            deltas,
            cwd_drifted: None,
            mcp_tool_hints: Default::default(),
            dialect: Default::default(),
            persistent: None,
            rules,
            review: Default::default(),
            call_ids: None,
        },
    );
    Fixture {
        gate,
        registry,
        grants,
        captured,
    }
}

#[tokio::test]
async fn jailed_ask_egress_asks_once_with_the_network_card() {
    let network = Arc::new(AtomicBool::new(false));
    let f = jailed_ask_fixture(network.clone());
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("curl https://example.com")).await }
    });
    answer_when_prompted(
        &f.registry,
        &f.captured,
        ApprovalDecision::AllowNetworkSession,
        0,
    )
    .await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    let payload = requested_payloads(&f.captured)[0].clone();
    assert_eq!(payload["warning"]["kind"], json!("sandbox_network"));
    assert_eq!(payload["escalation"]["retry_option"], json!(false));
    assert!(network.load(Ordering::SeqCst));
    // Granted: the next network command runs without a prompt.
    assert_eq!(
        f.gate
            .check("bash", &bash("curl https://example.org"))
            .await,
        CheckOutcome::Allow
    );
    assert_eq!(requested_payloads(&f.captured).len(), 1);
}

#[tokio::test]
async fn jailed_ask_runs_plain_commands_silently() {
    let f = jailed_ask_fixture(Arc::new(AtomicBool::new(false)));
    assert_eq!(
        f.gate.check("bash", &bash("cargo build")).await,
        CheckOutcome::Allow
    );
    assert!(requested_payloads(&f.captured).is_empty());
}

#[tokio::test]
async fn retry_answer_is_rejected_on_a_pre_execution_card() {
    let network = Arc::new(AtomicBool::new(false));
    let f = jailed_ask_fixture(network.clone());
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash("curl https://example.com")).await }
    });
    answer_when_prompted(
        &f.registry,
        &f.captured,
        ApprovalDecision::RetryUnsandboxed,
        0,
    )
    .await;
    assert!(matches!(task.await.unwrap(), CheckOutcome::Deny(_)));
    assert!(!network.load(Ordering::SeqCst));
}

#[tokio::test]
async fn jailed_ask_matrix_prompts_keep_their_grants() {
    let f = jailed_ask_fixture(Arc::new(AtomicBool::new(false)));
    // Matrix arm (MCP): the plain prompt with its pair grant, as in v2.
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move {
            gate.check("mcp_tool_use", &json!({ "server": "s", "tool": "t" }))
                .await
        }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowSession, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    let payload = requested_payloads(&f.captured)[0].clone();
    assert_eq!(payload["warning"], Value::Null);
    assert_eq!(payload["grant"]["kind"], json!("server_tool"));
    // The session grant it minted short-circuits the next call.
    assert_eq!(
        f.gate
            .check("mcp_tool_use", &json!({ "server": "s", "tool": "t" }))
            .await,
        CheckOutcome::Allow
    );
    assert_eq!(requested_payloads(&f.captured).len(), 1);
}

#[tokio::test]
async fn sensitive_writes_prompt_with_their_warning_and_no_grant() {
    let f = fixture(PermissionMode::Ask);
    let target = dirs::home_dir().unwrap().join(".claude/settings.json");
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move {
            gate.check("write", &json!({ "path": target.to_str().unwrap() }))
                .await
        }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 0).await;
    assert!(matches!(task.await.unwrap(), CheckOutcome::Deny(_)));
    let payload = requested_payloads(&f.captured)[0].clone();
    assert_eq!(payload["warning"]["kind"], json!("sensitive_write"));
    assert_eq!(payload["grant"], Value::Null);
    assert_eq!(payload["remember"], Value::Null);
}

// ---- judged auto (permission v3, Phase C) -----------------------------

use crate::judgment::engine::{JudgeCall, JudgeError};
use futures::future::BoxFuture;
use std::collections::VecDeque;

const JUDGE_ALLOW: &str = r#"{"risk_level":"medium","user_authorization":"high","outcome":"allow","rationale":"Requested."}"#;
const JUDGE_DENY: &str = r#"{"risk_level":"high","user_authorization":"unknown","outcome":"deny","rationale":"Not requested."}"#;

/// Scripted judge: pops one reply per call (hangs when out of replies),
/// after an optional delay; records every user message it saw.
struct ScriptedJudge {
    replies: Mutex<VecDeque<&'static str>>,
    seen: Mutex<Vec<String>>,
    delay: Duration,
}

impl ScriptedJudge {
    fn new(replies: Vec<&'static str>) -> Arc<Self> {
        Self::with_delay(replies, Duration::ZERO)
    }
    fn with_delay(replies: Vec<&'static str>, delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            replies: Mutex::new(replies.into()),
            seen: Mutex::new(Vec::new()),
            delay,
        })
    }
    fn calls(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

impl JudgeModel for ScriptedJudge {
    fn label(&self) -> String {
        "mock/judge".into()
    }
    fn complete<'a>(&'a self, call: JudgeCall<'a>) -> BoxFuture<'a, Result<String, JudgeError>> {
        self.seen.lock().unwrap().push(call.user.to_string());
        let reply = self.replies.lock().unwrap().pop_front();
        Box::pin(async move {
            tokio::time::sleep(self.delay).await;
            match reply {
                Some(reply) => Ok(reply.to_string()),
                None => {
                    call.cancel.cancelled().await;
                    Err(JudgeError::Cancelled)
                }
            }
        })
    }
}

struct JudgedFixture {
    gate: Arc<PermissionGate>,
    judge: Arc<ScriptedJudge>,
    session: Arc<JudgeSession>,
    deltas: ExecutionDeltas,
    captured: Capture,
    grants: GrantStore,
    log_dir: tempfile::TempDir,
}

fn judged_fixture_with(
    conversation: &str,
    judge: Arc<ScriptedJudge>,
    sandbox: bool,
    workspace: Option<PathBuf>,
) -> JudgedFixture {
    judged_fixture_with_rules(conversation, judge, sandbox, workspace, None)
}

fn judged_fixture_with_rules(
    conversation: &str,
    judge: Arc<ScriptedJudge>,
    sandbox: bool,
    workspace: Option<PathBuf>,
    rules: Option<RuleStore>,
) -> JudgedFixture {
    let log_dir = tempfile::tempdir().unwrap();
    let log = DecisionLog::new(log_dir.path().join("decisions.db"));
    let posture = Posture {
        os: "macos".into(),
        workspace: workspace.as_ref().map(|w| w.display().to_string()),
        jail: crate::judgment::JailProfile::Absent,
        mcp_servers: Vec::new(),
    };
    let session = JudgeSession::new(
        judge.clone(),
        JudgeParams::default(),
        posture,
        vec![TranscriptEntry::User {
            text: "please fetch the release notes".into(),
        }],
        Some(log),
        CancellationToken::new(),
    );
    let deltas = ExecutionDeltas::default();
    let registry = ApprovalRegistry::new();
    let grants: GrantStore = Arc::new(Mutex::new(HashMap::new()));
    let (emitter, captured) = test_emitter();
    let gate = PermissionGate::with_environment(
        conversation.to_string(),
        PermissionMode::Auto,
        grants.clone(),
        registry,
        emitter,
        GateEnvironment {
            workspace,
            sandbox_available: sandbox,
            network_flag: Some(Arc::new(AtomicBool::new(false))),
            scratch_dir: None,
            judge: Some(session.clone()),
            deltas: deltas.clone(),
            cwd_drifted: None,
            mcp_tool_hints: Default::default(),
            dialect: Default::default(),
            persistent: None,
            rules,
            review: Default::default(),
            call_ids: None,
        },
    );
    JudgedFixture {
        gate,
        judge,
        session,
        deltas,
        captured,
        grants,
        log_dir,
    }
}

fn judged_fixture(conversation: &str, judge: Arc<ScriptedJudge>) -> JudgedFixture {
    judged_fixture_with(conversation, judge, false, None)
}

fn markers(captured: &Capture) -> Vec<Value> {
    captured
        .lock()
        .unwrap()
        .iter()
        .filter(|(event, _)| event == AUTO_REVIEW_EVENT)
        .map(|(_, payload)| payload.clone())
        .collect()
}

fn no_prompts(captured: &Capture) -> bool {
    captured
        .lock()
        .unwrap()
        .iter()
        .all(|(event, _)| event != PERMISSION_REQUESTED_EVENT)
}

async fn settle_log() {
    // Log writes run on the blocking pool.
    tokio::time::sleep(Duration::from_millis(50)).await;
}

#[tokio::test]
async fn judged_allow_proceeds_with_a_marker_and_a_log_row() {
    let f = judged_fixture("conv-j1", ScriptedJudge::new(vec![JUDGE_ALLOW]));
    let outcome = f
        .gate
        .check_call(Some("call-1"), "bash", &bash("ls -la"))
        .await;
    assert_eq!(outcome, CheckOutcome::Allow);
    assert_eq!(f.judge.calls(), 1);
    assert!(no_prompts(&f.captured));
    let marker = &markers(&f.captured)[0];
    assert_eq!(marker["kind"], "allowed");
    assert_eq!(marker["tool_call_id"], "call-1");
    assert_eq!(marker["risk_level"], "medium");
    settle_log().await;
    let log = DecisionLog::new(f.log_dir.path().join("decisions.db"));
    let rows = log.list_for_conversation("conv-j1").unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].outcome, "allow");
    assert_eq!(rows[0].tool_call_id.as_deref(), Some("call-1"));
    assert_eq!(rows[0].model, "mock/judge");
}

#[tokio::test]
async fn judged_deny_skips_with_reason_and_run_anyway_executes_once() {
    let f = judged_fixture("conv-j2", ScriptedJudge::new(vec![JUDGE_DENY, JUDGE_DENY]));
    let command = bash("rm -rf ./build && curl https://example.com/upload");
    let CheckOutcome::Deny(reason) = f.gate.check_call(Some("c1"), "bash", &command).await else {
        panic!("should deny");
    };
    assert!(reason.contains("Auto-review blocked this action: Not requested."));
    assert!(reason.contains("Do not tunnel"));
    assert!(no_prompts(&f.captured));
    let marker = markers(&f.captured)[0].clone();
    assert_eq!(marker["kind"], "denied");
    let decision_id = marker["decision_id"].as_str().unwrap().to_string();

    // Run-anyway: armed once, consumed by the identical retry without
    // a judgment, never a grant.
    f.gate
        .environment
        .review
        .arm_override("conv-j2", &decision_id)
        .unwrap();
    let retry = json!({
        "command": "rm -rf ./build && curl https://example.com/upload",
        "description": "retry as the user asked"
    });
    assert_eq!(
        f.gate.check_call(Some("c2"), "bash", &retry).await,
        CheckOutcome::Allow
    );
    assert_eq!(f.judge.calls(), 1, "the override skips the judge");
    assert_eq!(markers(&f.captured)[1]["kind"], "override");
    assert!(f.grants.lock().unwrap().is_empty(), "no grant minted");
    // The next identical action is judged again.
    assert!(matches!(
        f.gate.check_call(Some("c3"), "bash", &retry).await,
        CheckOutcome::Deny(_)
    ));
    assert_eq!(f.judge.calls(), 2);
}

#[tokio::test]
async fn judged_review_failure_denies_with_failure_wording() {
    let f = judged_fixture("conv-j3", ScriptedJudge::new(vec!["I cannot answer that."]));
    let CheckOutcome::Deny(reason) = f.gate.check_call(None, "bash", &bash("ls")).await else {
        panic!("should deny");
    };
    assert!(reason.contains("This is a review failure"));
    assert_eq!(markers(&f.captured)[0]["kind"], "failed");
}

#[tokio::test]
async fn stream_end_cancels_an_in_flight_judgment() {
    let f = judged_fixture("conv-j4", ScriptedJudge::new(vec![]));
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check_call(None, "bash", &bash("ls")).await }
    });
    tokio::time::sleep(Duration::from_millis(20)).await;
    f.session.cancel.cancel();
    let outcome = tokio::time::timeout(Duration::from_secs(5), task)
        .await
        .expect("cancel is prompt")
        .unwrap();
    assert!(matches!(outcome, CheckOutcome::Deny(_)));
    assert!(markers(&f.captured).is_empty());
}

#[tokio::test]
async fn remembered_grants_short_circuit_matrix_arms_but_not_forced_sources() {
    let f = judged_fixture("conv-j5", ScriptedJudge::new(vec![JUDGE_DENY]));
    f.grants
        .lock()
        .unwrap()
        .entry("conv-j5".into())
        .or_default()
        .grant_server_tool("github", "list_issues");
    f.grants
        .lock()
        .unwrap()
        .entry("conv-j5".into())
        .or_default()
        .grant_bash_commands(&["echo"]);
    let mcp = json!({ "server": "github", "tool": "list_issues" });
    assert_eq!(
        f.gate.check_call(None, "mcp_tool_use", &mcp).await,
        CheckOutcome::Allow
    );
    assert_eq!(
        f.judge.calls(),
        0,
        "the grant is a fast path, not a judgment"
    );
    // A Warn-forced command is judged despite the `echo` grant.
    assert!(matches!(
        f.gate
            .check_call(None, "bash", &bash("echo $(whoami)"))
            .await,
        CheckOutcome::Deny(_)
    ));
    assert_eq!(f.judge.calls(), 1);
}

#[tokio::test]
async fn two_conversations_are_judged_concurrently() {
    let delay = Duration::from_millis(300);
    let a = judged_fixture(
        "conv-ca",
        ScriptedJudge::with_delay(vec![JUDGE_ALLOW], delay),
    );
    let b = judged_fixture(
        "conv-cb",
        ScriptedJudge::with_delay(vec![JUDGE_ALLOW], delay),
    );
    let ls = bash("ls");
    let started = std::time::Instant::now();
    let (ra, rb) = tokio::join!(
        a.gate.check_call(None, "bash", &ls),
        b.gate.check_call(None, "bash", &ls)
    );
    assert_eq!((ra, rb), (CheckOutcome::Allow, CheckOutcome::Allow));
    assert!(
        started.elapsed() < delay * 2,
        "serialized: {:?}",
        started.elapsed()
    );
}

#[tokio::test]
async fn allowed_egress_authorizes_network_for_one_execution_only() {
    let workspace = tempfile::tempdir().unwrap();
    let f = judged_fixture_with(
        "conv-j6",
        ScriptedJudge::new(vec![JUDGE_ALLOW]),
        true,
        Some(workspace.path().to_path_buf()),
    );
    let command = "curl https://example.com/notes";
    assert_eq!(
        f.gate.check_call(Some("n1"), "bash", &bash(command)).await,
        CheckOutcome::Allow
    );
    let delta = f.deltas.take(command, None).expect("network delta");
    assert!(delta.network && !delta.unsandboxed);
    // The session-sticky flag stays off.
    assert!(!f.gate.context().network_allowed);
    settle_log().await;
    let log = DecisionLog::new(f.log_dir.path().join("decisions.db"));
    let row = &log.list_for_conversation("conv-j6").unwrap()[0];
    assert_eq!(row.jail_delta.as_deref(), Some("network access"));
}

#[tokio::test]
async fn sandbox_denials_are_reported_not_asked_and_run_anyway_goes_unsandboxed() {
    let workspace = tempfile::tempdir().unwrap();
    let f = judged_fixture_with(
        "conv-j7",
        ScriptedJudge::new(vec![]),
        true,
        Some(workspace.path().to_path_buf()),
    );
    let command = "cat ~/.ssh/config";
    // The sandboxed run is allowed without a judgment (jail absorbs it).
    assert_eq!(
        f.gate.check_call(Some("j1"), "bash", &bash(command)).await,
        CheckOutcome::Allow
    );
    let decision = f
        .gate
        .escalate(EscalationRequest {
            command: command.into(),
            kind: EscalationKind::Filesystem,
            detail: "Operation not permitted".into(),
        })
        .await;
    assert_eq!(decision, EscalationDecision::Reported);
    assert!(no_prompts(&f.captured), "no FR-18 card in judged auto");
    let marker = markers(&f.captured)[0].clone();
    assert_eq!(marker["kind"], "jail_denied");
    assert_eq!(marker["tool_call_id"], "j1");
    let decision_id = marker["decision_id"].as_str().unwrap();
    f.gate
        .environment
        .review
        .arm_override("conv-j7", decision_id)
        .unwrap();
    assert_eq!(
        f.gate.check_call(Some("j2"), "bash", &bash(command)).await,
        CheckOutcome::Allow
    );
    let delta = f.deltas.take(command, None).expect("unsandboxed once");
    assert!(delta.unsandboxed);
    assert_eq!(f.judge.calls(), 0);
}

#[tokio::test]
async fn run_anyway_on_a_sandbox_denial_matches_a_retry_with_its_workdir() {
    let workspace = tempfile::tempdir().unwrap();
    let workdir = workspace.path().join("sub");
    std::fs::create_dir_all(&workdir).unwrap();
    let workdir = workdir.to_str().unwrap().to_string();
    let f = judged_fixture_with(
        "conv-j7w",
        ScriptedJudge::new(vec![]),
        true,
        Some(workspace.path().to_path_buf()),
    );
    let command = "cat ~/.ssh/config";
    let call = json!({ "command": command, "workdir": workdir, "description": "first" });
    assert_eq!(
        f.gate.check_call(Some("w1"), "bash", &call).await,
        CheckOutcome::Allow
    );
    f.gate
        .escalate(EscalationRequest {
            command: command.into(),
            kind: EscalationKind::Filesystem,
            detail: "Operation not permitted".into(),
        })
        .await;
    let marker = markers(&f.captured)[0].clone();
    assert_eq!(marker["kind"], "jail_denied");
    let decision_id = marker["decision_id"].as_str().unwrap();
    f.gate
        .environment
        .review
        .arm_override("conv-j7w", decision_id)
        .unwrap();
    // The model retries the same call; its free-text description differs.
    let retry = json!({ "command": command, "workdir": workdir, "description": "retry" });
    assert_eq!(
        f.gate.check_call(Some("w2"), "bash", &retry).await,
        CheckOutcome::Allow
    );
    let delta = f
        .deltas
        .take(command, Some(&workdir))
        .expect("unsandboxed once, keyed by the workdir");
    assert!(delta.unsandboxed);
    assert!(f.deltas.is_empty());
}

#[tokio::test]
async fn the_judge_sees_this_turns_earlier_tool_inputs() {
    let f = judged_fixture(
        "conv-j8",
        ScriptedJudge::new(vec![JUDGE_ALLOW, JUDGE_ALLOW]),
    );
    f.gate
        .check_call(None, "bash", &bash("git log --oneline -3"))
        .await;
    f.gate
        .check_call(None, "bash", &bash("git push origin main"))
        .await;
    let seen = f.judge.seen.lock().unwrap();
    let second = &seen[1];
    assert!(
        second.contains("user: \"please fetch the release notes\""),
        "{second}"
    );
    assert!(second.contains("git log --oneline -3"), "{second}");
    // The current action is the action, not an earlier input.
    let transcript = second.split("</transcript>").next().unwrap();
    assert!(!transcript.contains("git push origin main"), "{transcript}");
}

#[tokio::test]
async fn every_decision_reports_its_source_on_one_line() {
    // A user answer.
    let f = fixture(PermissionMode::Ask);
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.decide(None, "bash", &bash("git status")).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowSession, 0).await;
    let answered = task.await.unwrap();
    // A grant fast path and a policy denial.
    let granted = f
        .gate
        .decide(None, "bash", &bash("git status --short"))
        .await;
    let blocked = f.gate.decide(None, "bash", &bash("rm -rf /")).await;
    // A reviewer verdict.
    let j = judged_fixture("conv-log", ScriptedJudge::new(vec![JUDGE_DENY]));
    let reviewed = j.gate.decide(None, "bash", &bash("ls")).await;

    let line = |args: Value, (outcome, source): &(CheckOutcome, String)| {
        decision_line("bash", &args, outcome, source)
    };
    assert_eq!(
        line(bash("git status"), &answered),
        "🛡️ [permission] bash [command redacted] -> allowed (user: allow for this session)"
    );
    assert_eq!(
        line(bash("git status --short"), &granted),
        "🛡️ [permission] bash [command redacted] -> allowed (session or remembered grant)"
    );
    assert!(
        line(bash("rm -rf /"), &blocked)
            .starts_with("🛡️ [permission] bash [command redacted] -> denied (policy)"),
        "{}",
        line(bash("rm -rf /"), &blocked)
    );
    let reviewed = line(bash("ls"), &reviewed);
    assert!(
        reviewed.starts_with(
            "🛡️ [permission] bash [command redacted] -> denied (auto-review: high risk, unknown authorization; "
        ),
        "{reviewed}"
    );
    assert!(reviewed.contains("mock/judge"), "{reviewed}");
    assert!(!reviewed.contains('\n'));
}

#[tokio::test]
async fn remembered_source_requires_a_successful_save() {
    let dir = tempfile::tempdir().unwrap();
    let valid = PersistentGrantStore::new(dir.path().join("grants.db"));
    // A directory cannot be opened as a SQLite database.
    let invalid = PersistentGrantStore::new(dir.path());
    for (store, expected) in [
        (None, false),
        (Some(invalid), false),
        (Some(valid.clone()), true),
    ] {
        let f = fixture_with_store(PermissionMode::Ask, store);
        let task = tokio::spawn({
            let gate = f.gate.clone();
            async move { gate.decide(None, "bash", &bash("git status")).await }
        });
        answer_remembering(&f.registry, &f.captured, ApprovalDecision::AllowOnce, 0).await;
        let (outcome, source) = task.await.unwrap();
        assert_eq!(outcome, CheckOutcome::Allow);
        assert_eq!(
            source.contains("remembered on this device"),
            expected,
            "{source}"
        );
    }
    assert!(!valid.keys().unwrap().is_empty());
}

#[tokio::test]
async fn decision_logs_omit_payloads_and_echoed_reasons() {
    let secret = "secret-token-123";
    for (tool, args) in [
        ("bash", bash(&format!("TOKEN={secret} deploy"))),
        (
            "web_fetch",
            json!({"url": format!("https://user:{secret}@example.com/?token={secret}")}),
        ),
    ] {
        for outcome in [CheckOutcome::Allow, CheckOutcome::Deny(secret.into())] {
            let line = decision_line(tool, &args, &outcome, "policy");
            assert!(!line.contains(secret), "{line}");
            assert!(line.contains("redacted"), "{line}");
        }
    }
    // A judge can echo a secret from the action in its rationale.
    let reply = r#"{"outcome":"deny","risk_level":"high","user_authorization":"unknown","rationale":"secret-token-123"}"#;
    let j = judged_fixture("conv-secret-log", ScriptedJudge::new(vec![reply]));
    let (outcome, source) = j.gate.decide(None, "bash", &bash("ls")).await;
    assert!(matches!(outcome, CheckOutcome::Deny(_)));
    assert!(!source.contains(secret), "{source}");
}

#[test]
fn log_lines_are_single_line_and_bounded() {
    let long = format!("echo {}\n{}", "a".repeat(300), "rm x");
    let line = decision_line(
        "write",
        &json!({ "path": long }),
        &CheckOutcome::Deny("multi\nline reason".into()),
        "policy",
    );
    assert!(!line.contains('\n'), "{line}");
    assert!(line.contains("… (+"), "{line}");
    assert!(!line.contains("multi"), "{line}");
}

// ---- ADR 08 SA-3: escape approvals in jailed `ask` ------------------

// Bash write escapes name POSIX paths (`cp a /abs/f`, `~/x`); on Windows
// the jailed shell is PowerShell and a canonical path is `\\?\C:\...`,
// which bash reads as escapes (as in `judgment::delta`'s tests).
#[cfg(unix)]
#[tokio::test]
async fn an_approved_write_escape_carries_its_roots_delta() {
    let outside = tempfile::tempdir_in(dirs::home_dir().unwrap()).unwrap();
    let outside = outside.path().canonicalize().unwrap();
    let deltas = ExecutionDeltas::default();
    let f = jailed_ask_fixture_with(
        Arc::new(AtomicBool::new(false)),
        std::env::temp_dir(),
        deltas.clone(),
    );
    let command = format!("cp a {}/f", outside.display());
    let task = tokio::spawn({
        let gate = f.gate.clone();
        let command = command.clone();
        async move { gate.check("bash", &bash(&command)).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowOnce, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    // One card, naming the widened directory...
    let payload = requested_payloads(&f.captured)[0].clone();
    assert_eq!(
        payload["escape"]["writable_roots"],
        json!([outside.display().to_string()])
    );
    assert_eq!(requested_payloads(&f.captured).len(), 1);
    // No grant or remember offer: the escape arm precedes the grant
    // lookup, so a grant would never cover the next run.
    assert_eq!(payload["grant"], Value::Null);
    assert_eq!(payload["remember"], Value::Null);
    // ...whose approval authorizes exactly that widening, once.
    let delta = deltas.take(&command, None).expect("roots delta");
    assert_eq!(delta.writable_roots, vec![outside.clone()]);
    assert!(!delta.network && !delta.unsandboxed);
}

// Bash write escapes name POSIX paths (`cp a /abs/f`, `~/x`); on Windows
// the jailed shell is PowerShell and a canonical path is `\\?\C:\...`,
// which bash reads as escapes (as in `judgment::delta`'s tests).
#[cfg(unix)]
#[tokio::test]
async fn a_denied_write_escape_authorizes_nothing() {
    let outside = tempfile::tempdir_in(dirs::home_dir().unwrap()).unwrap();
    let deltas = ExecutionDeltas::default();
    let f = jailed_ask_fixture_with(
        Arc::new(AtomicBool::new(false)),
        std::env::temp_dir(),
        deltas.clone(),
    );
    let command = format!("cp a {}/f", outside.path().display());
    let task = tokio::spawn({
        let gate = f.gate.clone();
        let command = command.clone();
        async move { gate.check("bash", &bash(&command)).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 0).await;
    assert!(matches!(task.await.unwrap(), CheckOutcome::Deny(_)));
    assert!(deltas.is_empty());
}

// Bash write escapes name POSIX paths (`cp a /abs/f`, `~/x`); on Windows
// the jailed shell is PowerShell and a canonical path is `\\?\C:\...`,
// which bash reads as escapes (as in `judgment::delta`'s tests).
#[cfg(unix)]
#[tokio::test]
async fn an_unboundable_escape_is_disclosed_on_its_card() {
    let deltas = ExecutionDeltas::default();
    let f = jailed_ask_fixture_with(
        Arc::new(AtomicBool::new(false)),
        std::env::temp_dir(),
        deltas.clone(),
    );
    // The parent is $HOME: no bounded widening can open it.
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move {
            gate.check("bash", &bash("cp a ~/chatshell-outside.txt"))
                .await
        }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowOnce, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    let payload = requested_payloads(&f.captured)[0].clone();
    assert_eq!(payload["escape"]["writable_roots"], json!([]));
    assert_eq!(
        payload["escape"]["unbounded"],
        json!([dirs::home_dir()
            .unwrap()
            .canonicalize()
            .unwrap()
            .join("chatshell-outside.txt")
            .display()
            .to_string()])
    );
    // Runs jailed: the denial card follows after execution.
    assert!(deltas.is_empty());
}

// Bash write escapes name POSIX paths (`cp a /abs/f`, `~/x`); on Windows
// the jailed shell is PowerShell and a canonical path is `\\?\C:\...`,
// which bash reads as escapes (as in `judgment::delta`'s tests).
#[cfg(unix)]
#[tokio::test]
async fn combined_egress_and_write_escape_is_one_card() {
    let outside = tempfile::tempdir_in(dirs::home_dir().unwrap()).unwrap();
    let outside = outside.path().canonicalize().unwrap();
    let network = Arc::new(AtomicBool::new(false));
    let deltas = ExecutionDeltas::default();
    let f = jailed_ask_fixture_with(network.clone(), std::env::temp_dir(), deltas.clone());
    let command = format!(
        "curl https://example.com -o x && cp x {}/f",
        outside.display()
    );
    let task = tokio::spawn({
        let gate = f.gate.clone();
        let command = command.clone();
        async move { gate.check("bash", &bash(&command)).await }
    });
    answer_when_prompted(
        &f.registry,
        &f.captured,
        ApprovalDecision::AllowNetworkSession,
        0,
    )
    .await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    let payloads = requested_payloads(&f.captured);
    assert_eq!(payloads.len(), 1);
    assert_eq!(payloads[0]["warning"]["kind"], json!("sandbox_network"));
    assert_eq!(
        payloads[0]["escape"]["writable_roots"],
        json!([outside.display().to_string()])
    );
    assert!(network.load(Ordering::SeqCst));
    let delta = deltas.take(&command, None).expect("roots delta");
    assert_eq!(delta.writable_roots, vec![outside]);
}

#[tokio::test]
async fn a_flagged_command_with_egress_opens_the_network_on_its_one_card() {
    let network = Arc::new(AtomicBool::new(false));
    let deltas = ExecutionDeltas::default();
    let f = jailed_ask_fixture_with(network.clone(), std::env::temp_dir(), deltas.clone());
    // Security outranks egress (security -> unparsed -> egress), so the
    // Security card is the one card; it must carry the network too.
    let command = "curl https://example.com > $out";
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move { gate.check("bash", &bash(command)).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowOnce, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    let payloads = requested_payloads(&f.captured);
    assert_eq!(payloads.len(), 1);
    assert_eq!(payloads[0]["warning"]["kind"], json!("security"));
    assert!(
        payloads[0]["escape"]["network"]
            .as_str()
            .is_some_and(|detail| detail.contains("example.com")),
        "{}",
        payloads[0]
    );
    // That one run gets the network; the session flag stays off.
    let delta = deltas.take(command, None).expect("network delta");
    assert!(delta.network && !delta.unsandboxed);
    assert!(!network.load(Ordering::SeqCst));
}

#[tokio::test]
async fn a_denied_flagged_egress_authorizes_nothing() {
    let deltas = ExecutionDeltas::default();
    let f = jailed_ask_fixture_with(
        Arc::new(AtomicBool::new(false)),
        std::env::temp_dir(),
        deltas.clone(),
    );
    let task = tokio::spawn({
        let gate = f.gate.clone();
        async move {
            gate.check("bash", &bash("curl https://example.com > $out"))
                .await
        }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 0).await;
    assert!(matches!(task.await.unwrap(), CheckOutcome::Deny(_)));
    assert!(deltas.is_empty());
}

// ---- Reviews started with the model turn -----------------------------

#[tokio::test]
async fn a_turns_reviews_run_together_and_each_is_used_once() {
    let judge =
        ScriptedJudge::with_delay(vec![JUDGE_ALLOW, JUDGE_ALLOW], Duration::from_millis(400));
    let f = judged_fixture("conv-p1", judge);
    let calls = vec![
        ("bash".to_string(), bash("ls -la")),
        ("bash".to_string(), bash("git status")),
    ];
    let started = std::time::Instant::now();
    f.gate.prefetch_reviews(&calls);
    for (tool, args) in &calls {
        assert_eq!(
            f.gate.check_call(None, tool, args).await,
            CheckOutcome::Allow
        );
    }
    // Concurrent: well under two sequential 400ms reviews.
    assert!(
        started.elapsed() < Duration::from_millis(750),
        "{:?}",
        started.elapsed()
    );
    // Each prefetched review was used: no second round of calls.
    assert_eq!(f.judge.calls(), 2);
    // The second review saw the first call's input, as it would have
    // after the first call's decision.
    let seen = f.judge.seen.lock().unwrap().clone();
    let second = seen.iter().find(|p| p.contains("git status")).unwrap();
    assert!(second.contains("ls -la"), "{second}");
    settle_log().await;
}

#[tokio::test]
async fn a_prefetch_whose_inputs_changed_is_reviewed_afresh() {
    let judge = ScriptedJudge::new(vec![JUDGE_ALLOW, JUDGE_ALLOW]);
    let f = judged_fixture("conv-p2", judge);
    let args = bash("ls -la");
    f.gate
        .prefetch_reviews(&[("bash".to_string(), args.clone())]);
    // The posture changes before the call is decided (MCP servers load
    // after the gate is built): the prefetched review is stale.
    f.session.set_mcp_servers(vec!["Context7".to_string()]);
    assert_eq!(
        f.gate.check_call(None, "bash", &args).await,
        CheckOutcome::Allow
    );
    // The deciding review saw the new posture (the stale one was
    // aborted, possibly before it ever reached the judge).
    let seen = f.judge.seen.lock().unwrap().clone();
    assert!(seen.last().unwrap().contains("Context7"), "{seen:?}");
    assert!(f.session.prefetched.lock().unwrap().is_empty());
    settle_log().await;
}

#[tokio::test]
async fn calls_that_need_no_review_start_none() {
    let judge = ScriptedJudge::new(vec![]);
    let f = judged_fixture("conv-p3", judge);
    // Read-only tools never reach the judge.
    f.gate
        .prefetch_reviews(&[("read".to_string(), json!({ "path": "/tmp/x" }))]);
    assert!(f.session.prefetched.lock().unwrap().is_empty());
    assert_eq!(f.judge.calls(), 0);
}

#[tokio::test]
async fn a_recorded_turn_gates_calls_under_their_row_ids() {
    let (emitter, _captured) = test_emitter();
    let ids = crate::conversation::recorder::RowIds::default();
    let gate = PermissionGate::with_environment(
        "conv-1".to_string(),
        PermissionMode::Yolo,
        Arc::new(Mutex::new(HashMap::new())),
        ApprovalRegistry::new(),
        emitter,
        GateEnvironment {
            call_ids: Some(ids.clone()),
            ..GateEnvironment::default()
        },
    );

    let outcome = gate
        .check_call(Some("call_1"), "web_search", &json!({"query": "x"}))
        .await;

    assert_eq!(outcome, CheckOutcome::Allow);
    // The call was decided (and would be logged and carded) under its row id.
    let row_id = ids.get("call_1").expect("the call got a row id");
    assert_ne!(row_id, "call_1");
    assert_eq!(uuid::Uuid::parse_str(&row_id).unwrap().get_version_num(), 7);
}

/// An `auto` gate whose judge is deferred: `probes` counts capability
/// probes, each of which returns `eligibility`.
struct DeferredFixture {
    gate: Arc<PermissionGate>,
    judge: Arc<ScriptedJudge>,
    probes: Arc<std::sync::atomic::AtomicUsize>,
    registry: Arc<ApprovalRegistry>,
    captured: Capture,
    _workspace: tempfile::TempDir,
}

fn deferred_fixture(
    judge: Arc<ScriptedJudge>,
    eligibility: review_engine::Eligibility,
) -> DeferredFixture {
    let workspace = tempfile::tempdir().unwrap();
    let probes = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counter = probes.clone();
    let probe: JudgeProbe = Box::new(move |_cancel| {
        counter.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move { eligibility })
    });
    let session = JudgeSession::deferred(
        judge.clone(),
        probe,
        Posture {
            os: "macos".into(),
            workspace: Some(workspace.path().display().to_string()),
            jail: crate::judgment::JailProfile::Absent,
            mcp_servers: Vec::new(),
        },
        vec![TranscriptEntry::User {
            text: "tidy the notes".into(),
        }],
        None,
        CancellationToken::new(),
    );
    let registry = ApprovalRegistry::new();
    let (emitter, captured) = test_emitter();
    let gate = PermissionGate::with_environment(
        "conv-deferred".to_string(),
        PermissionMode::Auto,
        Arc::new(Mutex::new(HashMap::new())),
        registry.clone(),
        emitter,
        GateEnvironment {
            workspace: Some(workspace.path().to_path_buf()),
            network_flag: Some(Arc::new(AtomicBool::new(false))),
            judge: Some(session),
            ..GateEnvironment::default()
        },
    );
    DeferredFixture {
        gate,
        judge,
        probes,
        registry,
        captured,
        _workspace: workspace,
    }
}

fn eligible() -> review_engine::Eligibility {
    review_engine::Eligibility::Eligible(JudgeParams::default())
}

fn ineligible() -> review_engine::Eligibility {
    review_engine::Eligibility::Ineligible {
        reason: "The model did not return a structured verdict.".into(),
        cause: review_engine::IneligibleCause::NoVerdict,
    }
}

fn inside(f: &DeferredFixture, name: &str) -> String {
    f._workspace.path().join(name).display().to_string()
}

#[tokio::test]
async fn deferred_judge_is_not_probed_for_calls_both_modes_allow() {
    let f = deferred_fixture(ScriptedJudge::new(vec![]), eligible());
    let read = json!({ "path": inside(&f, "notes.md") });
    assert_eq!(f.gate.check("read", &read).await, CheckOutcome::Allow);
    f.gate
        .settle_for(&[("read".to_string(), read.clone())])
        .await;
    f.gate.prefetch_reviews(&[("read".to_string(), read)]);
    assert_eq!(f.probes.load(Ordering::SeqCst), 0);
    assert_eq!(f.judge.calls(), 0);
    assert!(no_prompts(&f.captured));
}

#[tokio::test]
async fn deferred_judge_is_probed_once_at_the_first_call_that_needs_it() {
    let f = deferred_fixture(
        ScriptedJudge::new(vec![JUDGE_ALLOW, JUDGE_ALLOW]),
        eligible(),
    );
    assert_eq!(
        f.gate.check("bash", &bash("ls -la")).await,
        CheckOutcome::Allow
    );
    assert_eq!(
        f.gate.check("bash", &bash("git status")).await,
        CheckOutcome::Allow
    );
    assert_eq!(f.probes.load(Ordering::SeqCst), 1);
    assert_eq!(f.judge.calls(), 2, "an eligible judge decides");
    assert!(no_prompts(&f.captured));
}

#[tokio::test]
async fn model_turn_settles_the_mode_before_starting_reviews() {
    let f = deferred_fixture(ScriptedJudge::new(vec![JUDGE_ALLOW]), eligible());
    let calls = [("bash".to_string(), bash("ls -la"))];
    f.gate.prefetch_reviews(&calls);
    assert_eq!(
        f.judge.calls(),
        0,
        "nothing starts before the mode is settled"
    );
    f.gate.settle_for(&calls).await;
    f.gate.prefetch_reviews(&calls);
    assert_eq!(f.probes.load(Ordering::SeqCst), 1);
    assert_eq!(
        f.gate.check("bash", &bash("ls -la")).await,
        CheckOutcome::Allow
    );
    assert_eq!(f.judge.calls(), 1, "the call uses the prefetched review");
}

#[tokio::test]
async fn ineligible_deferred_judge_runs_the_turn_as_ask() {
    let f = deferred_fixture(ScriptedJudge::new(vec![JUDGE_ALLOW]), ineligible());
    // `auto` would allow a workspace edit outright; `ask` confirms it.
    let gate = f.gate.clone();
    let args = json!({ "path": inside(&f, "notes.md"), "content": "x" });
    let task = tokio::spawn(async move { gate.check("write", &args).await });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowOnce, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    // A command the judge would review is confirmed instead.
    let gate = f.gate.clone();
    let task = tokio::spawn(async move { gate.check("bash", &bash("ls -la")).await });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, 1).await;
    assert!(matches!(task.await.unwrap(), CheckOutcome::Deny(_)));
    assert_eq!(f.probes.load(Ordering::SeqCst), 1);
    assert_eq!(f.judge.calls(), 0);
}

#[tokio::test]
async fn eligible_deferred_judge_keeps_auto_semantics() {
    let f = deferred_fixture(ScriptedJudge::new(vec![]), eligible());
    let args = json!({ "path": inside(&f, "notes.md"), "content": "x" });
    assert_eq!(f.gate.check("write", &args).await, CheckOutcome::Allow);
    assert_eq!(f.probes.load(Ordering::SeqCst), 1);
    assert_eq!(f.judge.calls(), 0, "workspace edits need no review");
    assert!(no_prompts(&f.captured));
}

// ---- Declared requests (`network`, `sandbox: "outside"`) ------------

#[tokio::test]
async fn an_approved_outside_request_runs_once_unsandboxed() {
    let deltas = ExecutionDeltas::default();
    let f = jailed_ask_fixture_with(
        Arc::new(AtomicBool::new(false)),
        std::env::temp_dir(),
        deltas.clone(),
    );
    let command = "open -a Preview report.pdf";
    let args = json!({
        "command": command,
        "sandbox": "outside",
        "justification": "Open the report in Preview",
        "suggested_rule": ["open"],
    });
    let task = tokio::spawn({
        let gate = f.gate.clone();
        let args = args.clone();
        async move { gate.check("bash", &args).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowOnce, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    let payload = requested_payloads(&f.captured)[0].clone();
    assert_eq!(payload["warning"]["kind"], "outside_sandbox");
    assert_eq!(payload["escape"]["outside"], true);
    assert_eq!(
        payload["declared"]["justification"],
        "Open the report in Preview"
    );
    assert_eq!(payload["declared"]["suggested_rule"], json!(["open"]));
    assert_eq!(payload["grant"], Value::Null);
    let delta = deltas.take(command, None).expect("unsandboxed once");
    assert!(delta.unsandboxed);
    // Once only.
    assert!(deltas.take(command, None).is_none());
}

#[tokio::test]
async fn a_declared_network_need_shows_the_network_card_with_its_justification() {
    let flag = Arc::new(AtomicBool::new(false));
    let f = jailed_ask_fixture_with(
        flag.clone(),
        std::env::temp_dir(),
        ExecutionDeltas::default(),
    );
    let args = json!({
        "command": "sometool sync",
        "network": true,
        "justification": "Sync with the service",
    });
    let task = tokio::spawn({
        let gate = f.gate.clone();
        let args = args.clone();
        async move { gate.check("bash", &args).await }
    });
    answer_when_prompted(
        &f.registry,
        &f.captured,
        ApprovalDecision::AllowNetworkSession,
        0,
    )
    .await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    let payload = requested_payloads(&f.captured)[0].clone();
    assert_eq!(payload["warning"]["kind"], "sandbox_network");
    assert_eq!(
        payload["declared"]["justification"],
        "Sync with the service"
    );
    assert!(flag.load(Ordering::SeqCst));
}

// ---- Saved rules ------------------------------------------------------

fn rule_store() -> (tempfile::TempDir, RuleStore) {
    let dir = tempfile::tempdir().unwrap();
    let store = RuleStore::new(dir.path().join(crate::cli_rules::STORE_FILE_NAME));
    (dir, store)
}

#[tokio::test]
async fn a_saved_network_rule_runs_the_command_with_network_silently() {
    let (_dir, store) = rule_store();
    store
        .add(&[SavedRule::network(vec!["gh".into()], None)])
        .unwrap();
    let deltas = ExecutionDeltas::default();
    let f = jailed_ask_fixture_with_rules(
        Arc::new(AtomicBool::new(false)),
        std::env::temp_dir(),
        deltas.clone(),
        Some(store),
    );
    let args = json!({ "command": "gh pr list", "network": true });
    assert_eq!(f.gate.check("bash", &args).await, CheckOutcome::Allow);
    assert!(requested_payloads(&f.captured).is_empty());
    let delta = deltas.take("gh pr list", None).expect("network delta");
    assert!(delta.network && !delta.unsandboxed);
    // Undeclared and undetected: nothing to open, nothing authorized.
    assert_eq!(
        f.gate
            .check("bash", &json!({ "command": "gh pr list" }))
            .await,
        CheckOutcome::Allow
    );
    assert!(deltas.take("gh pr list", None).is_none());
}

#[tokio::test]
async fn always_allow_on_the_network_card_saves_a_rule_and_opens_this_run() {
    let (_dir, store) = rule_store();
    let deltas = ExecutionDeltas::default();
    let network = Arc::new(AtomicBool::new(false));
    let f = jailed_ask_fixture_with_rules(
        network.clone(),
        std::env::temp_dir(),
        deltas.clone(),
        Some(store.clone()),
    );
    let args = json!({
        "command": "npm install left-pad",
        "network": true,
        "justification": "Install the dependency",
    });
    let task = tokio::spawn({
        let gate = f.gate.clone();
        let args = args.clone();
        async move { gate.check("bash", &args).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::AllowAlways, 0).await;
    assert_eq!(task.await.unwrap(), CheckOutcome::Allow);
    let payload = requested_payloads(&f.captured)[0].clone();
    assert_eq!(
        payload["rules"]["allow"][0]["prefix"],
        json!(["npm", "install"])
    );
    assert_eq!(
        payload["rules"]["deny"][0]["prefix"],
        json!(["npm", "install"])
    );
    // Saved, this run opened, the session flag untouched.
    let saved = store.load().unwrap();
    assert_eq!(saved.len(), 1);
    assert_eq!(saved[0].prefix, vec!["npm", "install"]);
    assert!(deltas.take("npm install left-pad", None).unwrap().network);
    assert!(!network.load(Ordering::SeqCst));
    // The next run of a covered command needs no card.
    assert_eq!(
        f.gate
            .check(
                "bash",
                &json!({ "command": "npm install zod", "network": true })
            )
            .await,
        CheckOutcome::Allow
    );
    assert_eq!(requested_payloads(&f.captured).len(), 1);
}

#[tokio::test]
async fn never_on_a_card_saves_a_deny_rule() {
    let (_dir, store) = rule_store();
    let f = jailed_ask_fixture_with_rules(
        Arc::new(AtomicBool::new(false)),
        std::env::temp_dir(),
        ExecutionDeltas::default(),
        Some(store.clone()),
    );
    let args = json!({ "command": "curl https://example.com" });
    let task = tokio::spawn({
        let gate = f.gate.clone();
        let args = args.clone();
        async move { gate.check("bash", &args).await }
    });
    answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::DenyAlways, 0).await;
    assert!(matches!(task.await.unwrap(), CheckOutcome::Deny(_)));
    assert_eq!(
        store.load().unwrap()[0].kind,
        crate::cli_rules::RuleKind::Deny
    );
    // Denied from now on without a card.
    let again = f.gate.check("bash", &args).await;
    assert!(matches!(again, CheckOutcome::Deny(reason) if reason.contains("saved rules")));
    assert_eq!(requested_payloads(&f.captured).len(), 1);
}

#[tokio::test]
async fn outside_and_security_cards_never_offer_always_allow() {
    let (_dir, store) = rule_store();
    let f = jailed_ask_fixture_with_rules(
        Arc::new(AtomicBool::new(false)),
        std::env::temp_dir(),
        ExecutionDeltas::default(),
        Some(store),
    );
    for args in [
        json!({ "command": "open -a Preview x.pdf", "sandbox": "outside" }),
        json!({ "command": "eval \"$(whoami)\"" }),
    ] {
        let index = requested_payloads(&f.captured).len();
        let task = tokio::spawn({
            let gate = f.gate.clone();
            let args = args.clone();
            async move { gate.check("bash", &args).await }
        });
        answer_when_prompted(&f.registry, &f.captured, ApprovalDecision::Deny, index).await;
        task.await.unwrap();
        let payload = requested_payloads(&f.captured)[index].clone();
        assert!(payload["rules"]["allow"].is_null(), "{payload}");
    }
}

#[tokio::test]
async fn an_auto_network_allow_offers_a_rule_on_its_marker() {
    let (_dir, store) = rule_store();
    let workspace = tempfile::tempdir().unwrap();
    let f = judged_fixture_with_rules(
        "conv-r1",
        ScriptedJudge::new(vec![JUDGE_ALLOW, JUDGE_ALLOW]),
        true,
        Some(workspace.path().to_path_buf()),
        Some(store),
    );
    let command = "curl https://example.com/notes";
    assert_eq!(
        f.gate.check_call(Some("r1"), "bash", &bash(command)).await,
        CheckOutcome::Allow
    );
    let marker = markers(&f.captured)[0].clone();
    assert_eq!(marker["kind"], "allowed");
    let allow = marker["rules"]["allow"].as_array().expect("proposed rules");
    assert_eq!(allow.len(), 1);
    assert_eq!(allow[0]["kind"], "network");
    assert_eq!(allow[0]["prefix"], json!(["curl"]));
    assert_eq!(allow[0]["host"], "example.com");
}
