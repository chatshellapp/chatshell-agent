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
use super::recorder::{RecordedReply, TurnEnd, TurnRecorder};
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
        let session_gate = self.gate.clone();
        let ask_user = self.ask_user.clone();
        // A recorded turn reports its tool calls under their row ids.
        let row_ids = recorder.as_ref().map(TurnRecorder::row_ids);
        let executor = match (&row_ids, executor) {
            (Some(ids), Some(executor)) => Some(ids.executor(executor)),
            (_, executor) => executor,
        };
        let conversation_id = permission.as_ref().map(|p| p.conversation_id.clone());
        self.spawn_turn(
            recorder,
            CancellationToken::new(),
            conversation_id,
            None,
            observer.clone(),
            move |turn| async move {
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
                if let Some(tool) = &request.read {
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
                                &turn.cancellation,
                                turn.emit_gate.clone(),
                                {
                                    let observer = observer.clone();
                                    move |mode| observer(SessionEvent::AutoMode(mode))
                                },
                                row_ids,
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
                    &turn.cancellation,
                    turn.events,
                )
                .await
            },
        )
    }

    /// Run a turn on an agent the host builds itself (desktop: its own
    /// tools, gate and prompt), with the same bookkeeping as every other
    /// turn: calls reported under their row ids, the reply recorded as it
    /// streams, the conversation's leftover prompts closed at the end, and
    /// one terminal event after [`SessionEvent::Recorded`].
    ///
    /// `build` receives the turn's progress hook (attach it to the agent)
    /// and returns the agent; a build error fails the turn. With a
    /// [`AgentTurn::reasoning`] target, a provider rejecting the reasoning
    /// value before the turn produced anything moves the target to its
    /// next value ([`crate::reasoning_level::note_rejection`]) and the turn
    /// runs again on a freshly built agent.
    pub fn start_agent_turn(
        &self,
        turn: AgentTurn,
        build: AgentBuild,
        observer: SessionObserver,
    ) -> TurnHandle {
        let AgentTurn {
            prompt,
            history,
            recorder,
            conversation_id,
            cancellation,
            options,
            map_event,
            reasoning,
        } = turn;
        if let Some(conversation_id) = &conversation_id {
            self.gate.begin(conversation_id);
        }
        self.spawn_turn(
            recorder,
            cancellation,
            conversation_id,
            map_event,
            observer,
            move |turn| async move {
                loop {
                    let (hook, _) =
                        super::request::turn_tooling(Vec::new(), None, turn.events.clone());
                    let agent = build(hook).await?;
                    let events = turn.events.clone();
                    let mut emitted = false;
                    let mut sink = |event: super::TurnEvent| {
                        emitted = true;
                        events(RequestEvent::Turn(event));
                        true
                    };
                    let result = super::run_turn(
                        agent,
                        prompt.clone(),
                        history.clone(),
                        &turn.cancellation,
                        &options,
                        &mut sink,
                    )
                    .await;
                    // Retry only a turn that showed nothing yet: no text,
                    // reasoning or tool call to repeat.
                    if !super::request::retry_reasoning(
                        reasoning.as_ref(),
                        &result,
                        emitted,
                        &turn.cancellation,
                    ) {
                        return result;
                    }
                }
            },
        )
    }

    /// Spawn one turn: the recorder on its own task, request events mapped
    /// to row ids (then by `map_event`), recorded and observed; a panic
    /// ends the turn as failed; the conversation's gate closes, the reply
    /// is finished, and the terminal event goes out last.
    fn spawn_turn<F, Fut>(
        &self,
        recorder: Option<TurnRecorder>,
        cancellation: CancellationToken,
        conversation_id: Option<String>,
        map_event: Option<EventMap>,
        observer: SessionObserver,
        run: F,
    ) -> TurnHandle
    where
        F: FnOnce(SpawnedTurn) -> Fut + Send + 'static,
        Fut: std::future::Future<Output = Result<TurnResult, AgentError>> + Send,
    {
        let finished = Arc::new(AtomicBool::new(false));
        let system_stop = Arc::new(AtomicBool::new(false));
        let handle = TurnHandle {
            cancellation: cancellation.clone(),
            finished: finished.clone(),
            system_stop: system_stop.clone(),
        };
        let session_gate = self.gate.clone();
        let row_ids = recorder.as_ref().map(TurnRecorder::row_ids);
        // A continuation's text is joined to the reply it continues.
        let seam = recorder
            .as_ref()
            .and_then(TurnRecorder::continuation_seam)
            .map(|seam| Arc::new(std::sync::Mutex::new(seam)));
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
            let deliver: RequestObserver = {
                let observer = observer.clone();
                let record_tx = record_tx.clone();
                Arc::new(move |event: RequestEvent| {
                    if let Some(tx) = &record_tx {
                        let _ = tx.send(Some(event.clone()));
                    }
                    observer(SessionEvent::Request(event))
                })
            };
            let events: RequestObserver = {
                let deliver = deliver.clone();
                let row_ids = row_ids.clone();
                let seam = seam.clone();
                Arc::new(move |event: RequestEvent| {
                    let event = match &row_ids {
                        Some(ids) => ids.map_event(event),
                        None => event,
                    };
                    let event = match &map_event {
                        Some(map) => map(event),
                        None => event,
                    };
                    match &seam {
                        Some(seam) => through_seam(seam, event, &deliver),
                        None => deliver(event),
                    }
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
            let turn = run(SpawnedTurn {
                events,
                emit_gate: emit_gate.clone(),
                cancellation: cancellation.clone(),
            });
            // A panic inside the turn must still end it with one terminal
            // event; otherwise the host waits forever.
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
            if let Some(seam) = &seam {
                flush_seam(seam, &deliver);
            }
            if let (Some(tx), Some(task)) = (record_tx, recording) {
                let _ = tx.send(None);
                match task.await {
                    Ok(mut recorder) => {
                        if system_stop.load(Ordering::SeqCst) {
                            recorder.mark_system_stop();
                        }
                        let end = match &result {
                            Ok(result) => TurnEnd::Settled(result),
                            Err(AgentError::Cancelled) => TurnEnd::Stopped,
                            Err(_) if cancellation.is_cancelled() => TurnEnd::Stopped,
                            Err(_) => TurnEnd::Failed,
                        };
                        let recorded = recorder.finish(end).await;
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

/// Pass `event` through a continuation's seam: text deltas until the seam is
/// behind are fixed (and may be held back); any other output first lets out
/// what is held. Thinking passes by: it streams before the text.
fn through_seam(
    seam: &std::sync::Mutex<super::continuation_seam::ContinuationSeam>,
    event: RequestEvent,
    deliver: &RequestObserver,
) {
    let held = {
        let mut seam = seam.lock().unwrap_or_else(|e| e.into_inner());
        if seam.is_done() {
            None
        } else {
            match &event {
                RequestEvent::Turn(super::TurnEvent::TextDelta { text }) => {
                    let text = seam.push(text);
                    if !text.is_empty() {
                        deliver(RequestEvent::Turn(super::TurnEvent::TextDelta { text }));
                    }
                    return;
                }
                RequestEvent::Turn(super::TurnEvent::ReasoningDelta { .. }) => None,
                _ => Some(seam.flush()),
            }
        }
    };
    if let Some(text) = held.filter(|text| !text.is_empty()) {
        deliver(RequestEvent::Turn(super::TurnEvent::TextDelta { text }));
    }
    deliver(event)
}

/// The turn is over: what the seam still holds goes out.
fn flush_seam(
    seam: &std::sync::Mutex<super::continuation_seam::ContinuationSeam>,
    deliver: &RequestObserver,
) {
    let text = seam.lock().unwrap_or_else(|e| e.into_inner()).flush();
    if !text.is_empty() {
        deliver(RequestEvent::Turn(super::TurnEvent::TextDelta { text }));
    }
}

/// Rewrites a turn's request events before they are recorded and observed
/// (desktop names MCP calls by server and tool).
pub type EventMap = Arc<dyn Fn(RequestEvent) -> RequestEvent + Send + Sync>;

/// Builds a host turn's agent around the turn's progress hook.
/// Called again when the turn is retried (see
/// [`Session::start_agent_turn`]).
pub type AgentBuild = Box<
    dyn Fn(
            super::progress::ToolProgressHook,
        ) -> futures::future::BoxFuture<'static, Result<rig::agent::Agent, AgentError>>
        + Send,
>;

/// A turn on a host-built agent (see [`Session::start_agent_turn`]).
pub struct AgentTurn {
    pub prompt: rig::completion::Message,
    pub history: Vec<rig::completion::Message>,
    pub recorder: Option<TurnRecorder>,
    /// The conversation whose gate the agent's calls go through: its
    /// prompts still open when the turn ends are closed (and its run-anyway
    /// overrides dropped) through the session's gate.
    pub conversation_id: Option<String>,
    /// Stops the turn (the host may share it, e.g. with its stop command).
    pub cancellation: CancellationToken,
    pub options: super::TurnOptions,
    pub map_event: Option<EventMap>,
    /// Where the conversation's reasoning level goes, when the agent sends
    /// one: a rejection of its value retries the turn with the next value.
    pub reasoning: Option<crate::reasoning_level::ReasoningTarget>,
}

/// What a spawned turn's body runs with.
struct SpawnedTurn {
    events: RequestObserver,
    emit_gate: Arc<dyn Fn(GateEvent) + Send + Sync>,
    cancellation: CancellationToken,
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
    system_stop: Arc<AtomicBool>,
}

impl TurnHandle {
    /// Stop the turn; it finishes with `cancelled` set and the output so far.
    pub fn cancel(&self) {
        self.cancellation.cancel();
    }

    /// Stop the turn for the host's own reasons (background time ran out,
    /// the app is going away), not the user's: like [`TurnHandle::cancel`],
    /// but a recorded reply is saved as interrupted, so it can be continued.
    pub fn interrupt(&self) {
        self.system_stop.store(true, Ordering::SeqCst);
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
    async fn a_host_built_agent_runs_with_the_turn_bookkeeping() {
        use super::super::test_support::*;
        let session = Session::new(tokio::runtime::Handle::current());
        let events: Arc<Mutex<Vec<SessionEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let done_tx = Mutex::new(Some(done_tx));
        let seen = events.clone();
        let map: EventMap = Arc::new(|event| match event {
            RequestEvent::Turn(super::super::TurnEvent::ToolCallQueued {
                id,
                call_id,
                arguments_json,
                ..
            }) => RequestEvent::Turn(super::super::TurnEvent::ToolCallQueued {
                id,
                call_id,
                name: "shown".into(),
                arguments_json,
            }),
            other => other,
        });
        let handle = session.start_agent_turn(
            AgentTurn {
                prompt: rig::completion::Message::user("hi"),
                history: Vec::new(),
                recorder: None,
                conversation_id: Some("conv-host".into()),
                cancellation: CancellationToken::new(),
                options: super::super::TurnOptions::new(8, "host"),
                map_event: Some(map),
                reasoning: None,
            },
            Box::new(|hook| {
                Box::pin(async move {
                    let model = scripted_model(vec![
                        vec![
                            tool_call_event("c1", "echo", serde_json::json!({"text": "x"})),
                            final_event(),
                        ],
                        vec![text_event("done"), final_event()],
                    ]);
                    Ok(rig::agent::AgentBuilder::new(model)
                        .add_hook(hook)
                        .tool(EchoTool)
                        .build())
                })
            }),
            Arc::new(move |event| {
                let terminal = matches!(event, SessionEvent::Finished(_) | SessionEvent::Failed(_));
                seen.lock().unwrap().push(event);
                if terminal && let Some(tx) = done_tx.lock().unwrap().take() {
                    let _ = tx.send(());
                }
            }),
        );
        done_rx.await.unwrap();
        assert!(handle.is_finished());
        let events = events.lock().unwrap().clone();
        let has = |want: &dyn Fn(&SessionEvent) -> bool| events.iter().any(want);
        assert!(has(&|e| matches!(
            e,
            SessionEvent::Request(RequestEvent::Turn(super::super::TurnEvent::ToolCallQueued { name, .. })) if name == "shown"
        )));
        // The turn's own progress hook reports the call.
        assert!(has(&|e| matches!(
            e,
            SessionEvent::Request(RequestEvent::ToolCallRunning { .. })
        )));
        assert!(has(&|e| matches!(
            e,
            SessionEvent::Request(RequestEvent::ToolCallFinished { .. })
        )));
        assert!(matches!(
            events.last(),
            Some(SessionEvent::Finished(result)) if result.content == "done"
        ));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_host_agent_that_fails_to_build_fails_the_turn() {
        let session = Session::new(tokio::runtime::Handle::current());
        let (tx, rx) = tokio::sync::oneshot::channel();
        let tx = Mutex::new(Some(tx));
        session.start_agent_turn(
            AgentTurn {
                prompt: rig::completion::Message::user("hi"),
                history: Vec::new(),
                recorder: None,
                conversation_id: None,
                cancellation: CancellationToken::new(),
                options: super::super::TurnOptions::new(8, "host"),
                map_event: None,
                reasoning: None,
            },
            Box::new(|_hook| Box::pin(async { Err(AgentError::InvalidProvider("no key".into())) })),
            Arc::new(move |event| {
                if let Some(tx) = tx.lock().unwrap().take() {
                    let _ = tx.send(event);
                }
            }),
        );
        assert!(matches!(
            rx.await.unwrap(),
            SessionEvent::Failed(AgentError::InvalidProvider(_))
        ));
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_rejected_reasoning_value_retries_the_turn_on_a_fresh_agent() {
        use super::super::test_support::*;
        use crate::reasoning_level::{ReasoningLevel, ReasoningTarget, current_step};
        let session = Session::new(tokio::runtime::Handle::current());
        let target = ReasoningTarget::new(
            &ProviderConfig {
                provider_type: "openai".into(),
                api_key: None,
                base_url: Some("https://session-retry.test/v1".into()),
                api_style: None,
            },
            "retry-model",
            ReasoningLevel::Off,
        );
        let builds = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (tx, rx) = tokio::sync::oneshot::channel();
        let tx = Mutex::new(Some(tx));
        session.start_agent_turn(
            AgentTurn {
                prompt: rig::completion::Message::user("hi"),
                history: Vec::new(),
                recorder: None,
                conversation_id: None,
                cancellation: CancellationToken::new(),
                options: super::super::TurnOptions::new(8, "host"),
                map_event: None,
                reasoning: Some(target.clone()),
            },
            Box::new({
                let builds = builds.clone();
                move |_hook| {
                    let first = builds.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0;
                    Box::pin(async move {
                        let call = if first {
                            vec![error_event(
                                "400 Bad Request: Unsupported value: 'none' for reasoning_effort",
                            )]
                        } else {
                            vec![text_event("done"), final_event()]
                        };
                        Ok(rig::agent::AgentBuilder::new(scripted_model(vec![call])).build())
                    })
                }
            }),
            Arc::new(move |event| {
                if matches!(event, SessionEvent::Finished(_) | SessionEvent::Failed(_))
                    && let Some(tx) = tx.lock().unwrap().take()
                {
                    let _ = tx.send(event);
                }
            }),
        );
        assert!(matches!(
            rx.await.unwrap(),
            SessionEvent::Finished(result) if result.content == "done"
        ));
        assert_eq!(builds.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert_eq!(current_step(&target), 1);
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
                read: None,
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
                read: None,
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
