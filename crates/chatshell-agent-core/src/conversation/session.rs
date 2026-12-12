//! A host's long-lived entry point: runs turns on a runtime and hands back
//! cancellable handles. Hosts observe every turn through one callback that
//! ends with exactly one terminal event ([`SessionEvent::Finished`] or
//! [`SessionEvent::Failed`]).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use futures::FutureExt;
use std::panic::AssertUnwindSafe;
use tokio_util::sync::CancellationToken;

use super::TurnResult;
use super::platform::PlatformToolExecutor;
use super::request::{RequestEvent, RequestObserver, TurnRequest, run_request};
use crate::types::AgentError;

/// Everything a session reports for one turn, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionEvent {
    Request(RequestEvent),
    /// The turn settled (including cancelled and interrupted turns).
    Finished(TurnResult),
    /// The turn failed before producing output.
    Failed(AgentError),
}

pub type SessionObserver = Arc<dyn Fn(SessionEvent) + Send + Sync>;

/// Runs turns for one host.
pub struct Session {
    runtime: tokio::runtime::Handle,
    executor: Option<Arc<dyn PlatformToolExecutor>>,
}

impl Session {
    pub fn new(
        runtime: tokio::runtime::Handle,
        executor: Option<Arc<dyn PlatformToolExecutor>>,
    ) -> Self {
        Self { runtime, executor }
    }

    /// Start a turn. Returns immediately; events arrive on `observer` from a
    /// runtime thread.
    pub fn start_turn(&self, request: TurnRequest, observer: SessionObserver) -> TurnHandle {
        let cancellation = CancellationToken::new();
        let finished = Arc::new(AtomicBool::new(false));
        let handle = TurnHandle {
            cancellation: cancellation.clone(),
            finished: finished.clone(),
        };
        let executor = self.executor.clone();
        self.runtime.spawn(async move {
            let request_observer: RequestObserver = {
                let observer = observer.clone();
                Arc::new(move |event| observer(SessionEvent::Request(event)))
            };
            // A panic inside the turn must still end it with one terminal
            // event; otherwise the host waits forever.
            let turn = run_request(request, executor, &cancellation, request_observer);
            let result = match AssertUnwindSafe(turn).catch_unwind().await {
                Ok(result) => result,
                Err(panic) => {
                    let message = panic_message(panic.as_ref());
                    tracing::error!("turn panicked: {message}");
                    Err(AgentError::Provider(format!("internal error: {message}")))
                }
            };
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
    use crate::types::{ChatMessage, MessageRole, ProviderConfig, ProviderKind};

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
        let session = Session::new(tokio::runtime::Handle::current(), None);
        let events: Arc<Mutex<Vec<SessionEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let done_tx = Mutex::new(Some(done_tx));
        let recorded = events.clone();
        let handle = session.start_turn(
            TurnRequest {
                provider: ProviderConfig {
                    kind: ProviderKind::OpenRouter,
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
            },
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
}
