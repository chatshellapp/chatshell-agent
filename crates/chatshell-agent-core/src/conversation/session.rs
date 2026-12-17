//! A host's long-lived entry point: runs turns on a runtime and hands back
//! cancellable handles. Hosts observe every turn through one callback that
//! ends with exactly one terminal event ([`SessionEvent::Finished`] or
//! [`SessionEvent::Failed`]). A recorded turn saves its reply as it runs
//! ([`TurnRecorder`]); its terminal event follows the last write.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures::FutureExt;
use std::panic::AssertUnwindSafe;
use tokio_util::sync::CancellationToken;

use super::TurnResult;
use super::mcp::{McpTurnEvent, TurnMcp};
use super::permission::{AutoModeResolution, GateEvent, SessionGate, TurnPermission};
use super::platform::PlatformToolExecutor;
use super::recorder::{RecordedReply, TurnRecorder};
use super::request::{RequestEvent, RequestObserver, TurnRequest, run_request_gated};
use crate::types::AgentError;

/// Everything a session reports for one turn, in order.
#[derive(Debug, Clone, PartialEq)]
pub enum SessionEvent {
    Request(RequestEvent),
    /// The turn's MCP servers connected, failed or reported progress.
    Mcp(McpTurnEvent),
    /// How `auto` resolved for the turn's judge (gated `auto` turns only,
    /// before any tool call).
    AutoMode(AutoModeResolution),
    /// A prompt, a closed prompt, or an auto-review card from the gate.
    Gate(GateEvent),
    /// The model asked the user (`ask_user`), or such a request closed.
    AskUser(super::ask_user::AskUserEvent),
    /// A recorded turn's reply is saved (or its empty placeholder removed);
    /// the terminal event follows.
    Recorded(RecordedReply),
    /// The turn settled (including cancelled and interrupted turns).
    Finished(TurnResult),
    /// The turn failed before producing output.
    Failed(AgentError),
}

pub type SessionObserver = Arc<dyn Fn(SessionEvent) + Send + Sync>;

/// Runs turns for one host and keeps what outlives a turn: pending
/// approvals, chat grants and the auto-review state.
pub struct Session {
    runtime: tokio::runtime::Handle,
    gate: Arc<SessionGate>,
    ask_user: Arc<super::ask_user::AskUserBroker>,
}

impl Session {
    pub fn new(runtime: tokio::runtime::Handle) -> Self {
        Self {
            runtime,
            gate: Arc::new(SessionGate::new()),
            ask_user: Arc::default(),
        }
    }

    /// The session's gate state (answers, run-anyway, eligibility).
    pub fn gate(&self) -> &Arc<SessionGate> {
        &self.gate
    }

    /// Answer an `ask_user` request. `false` when it is unknown or already
    /// closed.
    pub fn answer_ask_user(
        &self,
        request_id: &str,
        outcome: crate::tools::ask_user::AskUserOutcome,
    ) -> bool {
        self.ask_user.answer(request_id, outcome)
    }

    /// The runtime turns run on.
    pub fn runtime(&self) -> &tokio::runtime::Handle {
        &self.runtime
    }

    /// Start a turn. Returns immediately; events arrive on `observer` from a
    /// runtime thread. With `permission`, every tool call goes through the
    /// approval gate first; `executor` runs the platform tools.
    pub fn start_turn(
        &self,
        request: TurnRequest,
        permission: Option<TurnPermission>,
        executor: Option<Arc<dyn PlatformToolExecutor>>,
        observer: SessionObserver,
    ) -> TurnHandle {
        self.start_recorded_turn(request, permission, executor, None, None, None, observer)
    }

    /// [`Session::start_turn`], saving the reply through `recorder` while
    /// the turn runs (the terminal event is sent once the reply is saved),
    /// with `mcp`'s servers connected for the turn and their tools offered
    /// beside the platform tools, and `skills` offered through core's
    /// `skill` tool.
    #[allow(clippy::too_many_arguments)]
    pub fn start_recorded_turn(
        &self,
        request: TurnRequest,
        permission: Option<TurnPermission>,
        executor: Option<Arc<dyn PlatformToolExecutor>>,
        recorder: Option<TurnRecorder>,
        mcp: Option<TurnMcp>,
        skills: Option<super::skills::TurnSkills>,
        observer: SessionObserver,
    ) -> TurnHandle {
        let cancellation = CancellationToken::new();
        let finished = Arc::new(AtomicBool::new(false));
        let handle = TurnHandle {
            cancellation: cancellation.clone(),
            finished: finished.clone(),
        };
        let session_gate = self.gate.clone();
        let ask_user = self.ask_user.clone();
        // A recorded turn reports its tool calls under their row ids.
        let row_ids = recorder.as_ref().map(TurnRecorder::row_ids);
        let executor = match (&row_ids, executor) {
            (Some(ids), Some(executor)) => Some(ids.executor(executor)),
            (_, executor) => executor,
        };
        self.runtime.spawn(async move {
            // The recorder writes on its own task, in event order, so a slow
            // write never holds up the stream.
            let (record_tx, recording) = match recorder {
                Some(mut recorder) => {
                    let (tx, mut rx) =
                        tokio::sync::mpsc::unbounded_channel::<Option<RequestEvent>>();
                    let task = tokio::spawn(async move {
                        while let Some(Some(event)) = rx.recv().await {
                            recorder.record(&event).await;
                        }
                        recorder
                    });
                    (Some(tx), Some(task))
                }
                None => (None, None),
            };
            let request_observer: RequestObserver = {
                let observer = observer.clone();
                let record_tx = record_tx.clone();
                let row_ids = row_ids.clone();
                Arc::new(move |event: RequestEvent| {
                    let event = match &row_ids {
                        Some(ids) => ids.map_event(event),
                        None => event,
                    };
                    if let Some(tx) = &record_tx {
                        let _ = tx.send(Some(event.clone()));
                    }
                    observer(SessionEvent::Request(event))
                })
            };
            let emit_gate: Arc<dyn Fn(GateEvent) + Send + Sync> = {
                let observer = observer.clone();
                let row_ids = row_ids.clone();
                Arc::new(move |event| {
                    let event = match &row_ids {
                        Some(ids) => ids.map_gate(event),
                        None => event,
                    };
                    observer(SessionEvent::Gate(event))
                })
            };
            let conversation_id = permission.as_ref().map(|p| p.conversation_id.clone());
            // A panic inside the turn must still end it with one terminal
            // event; otherwise the host waits forever.
            let turn = async {
                // MCP first: its tools' annotations feed the gate.
                let mut permission = permission;
                let mut core_tools = Vec::new();
                if let Some(mcp) = &mcp {
                    let emit: Arc<dyn Fn(McpTurnEvent) + Send + Sync> = {
                        let observer = observer.clone();
                        Arc::new(move |event| observer(SessionEvent::Mcp(event)))
                    };
                    let prepared = super::mcp::prepare(mcp, emit).await;
                    if let Some(permission) = permission.as_mut() {
                        permission.mcp_tool_hints.extend(prepared.hints);
                        if permission.mcp_servers.is_empty() {
                            permission.mcp_servers = prepared.server_names;
                        }
                    }
                    core_tools = prepared.tools;
                }
                if let Some(skills) = &skills
                    && let Some(tool) = skills.prepare().await
                {
                    core_tools.push(crate::tool_registry::dynamic_tool(tool));
                }
                if let Some(tool) = &request.web.search {
                    core_tools.push(crate::tool_registry::dynamic_tool(tool.clone()));
                }
                if let Some(tool) = &request.web.fetch {
                    core_tools.push(crate::tool_registry::dynamic_tool(tool.clone()));
                }
                if request.ask_user {
                    let emit: super::ask_user::AskUserEmitter = {
                        let observer = observer.clone();
                        Arc::new(move |event| observer(SessionEvent::AskUser(event)))
                    };
                    core_tools.push(crate::tool_registry::dynamic_tool(ask_user.tool(emit)));
                }
                let gate = match permission {
                    Some(permission) => Some(
                        session_gate
                            .prepare_recorded(
                                permission,
                                &cancellation,
                                emit_gate.clone(),
                                {
                                    let observer = observer.clone();
                                    move |mode| observer(SessionEvent::AutoMode(mode))
                                },
                                row_ids.clone(),
                            )
                            .await,
                    ),
                    None => None,
                };
                run_request_gated(
                    request,
                    executor,
                    gate,
                    core_tools,
                    &cancellation,
                    request_observer,
                )
                .await
            };
            let result = match AssertUnwindSafe(turn).catch_unwind().await {
                Ok(result) => result,
                Err(panic) => {
                    let message = panic_message(panic.as_ref());
                    tracing::error!("turn panicked: {message}");
                    Err(AgentError::Provider(format!("internal error: {message}")))
                }
            };
            if let Some(conversation_id) = conversation_id {
                session_gate.finish(&conversation_id, &|event| emit_gate(event));
            }
            if let (Some(tx), Some(task)) = (record_tx, recording) {
                let _ = tx.send(None);
                match task.await {
                    Ok(recorder) => {
                        let recorded = recorder.finish(result.as_ref().ok()).await;
                        observer(SessionEvent::Recorded(recorded));
                    }
                    Err(error) => tracing::error!("turn recorder stopped: {error}"),
                }
            }
            finished.store(true, Ordering::SeqCst);
            observer(match result {
                Ok(result) => SessionEvent::Finished(result),
                Err(error) => SessionEvent::Failed(error),
            });
        });
        handle
    }
}

fn panic_message(panic: &(dyn std::any::Any + Send)) -> String {
    panic
        .downcast_ref::<&str>()
        .map(|s| (*s).to_string())
        .or_else(|| panic.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "unknown panic".to_string())
}

/// Controls one running turn. Dropping the handle does not cancel the turn.
#[derive(Clone)]
pub struct TurnHandle {
    cancellation: CancellationToken,
    finished: Arc<AtomicBool>,
}

impl TurnHandle {
    /// Stop the turn; it finishes with `cancelled` set and the output so far.
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }

    /// The terminal event has been (or is being) delivered.
    pub fn is_finished(&self) -> bool {
        self.finished.load(Ordering::SeqCst)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::types::{ChatMessage, MessageRole, ProviderConfig};

    #[test]
    fn panic_payloads_become_readable_messages() {
        let text = std::panic::catch_unwind(|| panic!("boom")).unwrap_err();
        assert_eq!(panic_message(text.as_ref()), "boom");
        let formatted = std::panic::catch_unwind(|| panic!("code {}", 7)).unwrap_err();
        assert_eq!(panic_message(formatted.as_ref()), "code 7");
        let other = std::panic::catch_unwind(|| std::panic::panic_any(3_u8)).unwrap_err();
        assert_eq!(panic_message(other.as_ref()), "unknown panic");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_failed_turn_ends_with_one_terminal_event() {
        let session = Session::new(tokio::runtime::Handle::current());
        let events: Arc<Mutex<Vec<SessionEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let done_tx = Mutex::new(Some(done_tx));
        let recorded = events.clone();
        let handle = session.start_turn(
            TurnRequest {
                provider: ProviderConfig {
                    provider_type: "openrouter".into(),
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
                parameters: Default::default(),
                platform_tools: vec![],
                max_turns: 8,
                stream_errors: crate::conversation::StreamErrors::Log,
                ask_user: false,
                web: Default::default(),
            },
            None,
            None,
            Arc::new(move |event| {
                let terminal = matches!(event, SessionEvent::Finished(_) | SessionEvent::Failed(_));
                recorded.lock().unwrap().push(event);
                if terminal && let Some(tx) = done_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
            }),
        );
        done_rx.await.unwrap();
        assert!(handle.is_finished());
        let events = events.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert!(matches!(
            events[0],
            SessionEvent::Failed(AgentError::MissingApiKey(_))
        ));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_recorded_turn_that_fails_removes_its_placeholder_before_ending() {
        use crate::store::Database;
        use crate::store::models::{CreateConversationRequest, CreateMessageRequest};

        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        let conversation = db
            .create_conversation(CreateConversationRequest {
                id: None,
                title: "c".into(),
            })
            .await
            .unwrap();
        let reply = db
            .create_message(CreateMessageRequest {
                conversation_id: Some(conversation.id.clone()),
                parent_id: None,
                sender_type: "model".into(),
                sender_id: None,
                content: String::new(),
                tokens: None,
            })
            .await
            .unwrap();

        let session = Session::new(tokio::runtime::Handle::current());
        let events: Arc<Mutex<Vec<SessionEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let done_tx = Mutex::new(Some(done_tx));
        let recorded = events.clone();
        session.start_recorded_turn(
            TurnRequest {
                provider: ProviderConfig {
                    provider_type: "openrouter".into(),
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
                parameters: Default::default(),
                platform_tools: vec![],
                max_turns: 8,
                stream_errors: crate::conversation::StreamErrors::Log,
                ask_user: false,
                web: Default::default(),
            },
            None,
            None,
            Some(TurnRecorder::new(db.clone(), reply.id.clone())),
            None,
            None,
            Arc::new(move |event| {
                let terminal = matches!(event, SessionEvent::Finished(_) | SessionEvent::Failed(_));
                recorded.lock().unwrap().push(event);
                if terminal && let Some(tx) = done_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
            }),
        );
        done_rx.await.unwrap();

        let events = events.lock().unwrap().clone();
        assert_eq!(events.len(), 2);
        assert!(matches!(
            &events[0],
            SessionEvent::Recorded(RecordedReply {
                discarded: true,
                ..
            })
        ));
        assert!(matches!(events[1], SessionEvent::Failed(_)));
        assert!(db.get_message(&reply.id).await.unwrap().is_none());
    }
}
