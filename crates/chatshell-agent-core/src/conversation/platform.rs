//! Host-executed ("platform") tools inside the shared turn loop.
//!
//! Some tools must run in the host: they need a platform WebView (bot-walled
//! search, JS-rendered fetch), the host's attachment store, a bundled skill
//! catalog, or native UI. The host describes them as
//! [`ClientToolDefinition`]s and executes them through a
//! [`PlatformToolExecutor`]; core wraps each one as a rig [`DynamicTool`] so
//! rig's multi-turn loop runs them exactly like its own tools.
//!
//! The executor reports back through a [`ToolCompletion`] instead of
//! returning a future: the Rust side awaits a oneshot internally, so no
//! foreign future ever crosses the FFI boundary.

use std::sync::{Arc, Mutex};

use rig::tool::{DynamicTool, ToolExecutionError, ToolOutput};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::types::ClientToolDefinition;

/// One host tool invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformToolCall {
    /// The tool call id, matching the turn's `ToolCallQueued` event. Empty
    /// only if the call ran outside a tracked turn.
    pub id: String,
    pub name: String,
    pub arguments_json: String,
}

/// Executes host tools. Implementations must eventually call exactly one of
/// [`ToolCompletion::succeed`] or [`ToolCompletion::fail`]; they may do so
/// from any thread, synchronously or later.
pub trait PlatformToolExecutor: Send + Sync + 'static {
    fn execute(&self, call: PlatformToolCall, completion: Arc<ToolCompletion>);
}

/// The reply channel for one host tool call.
pub struct ToolCompletion {
    sender: Mutex<Option<oneshot::Sender<Result<String, String>>>>,
    cancellation: CancellationToken,
}

impl ToolCompletion {
    fn new() -> (
        Arc<Self>,
        oneshot::Receiver<Result<String, String>>,
        CancellationToken,
    ) {
        let (sender, receiver) = oneshot::channel();
        let cancellation = CancellationToken::new();
        let completion = Arc::new(Self {
            sender: Mutex::new(Some(sender)),
            cancellation: cancellation.clone(),
        });
        (completion, receiver, cancellation)
    }

    fn send(&self, result: Result<String, String>) -> bool {
        let sender = self.sender.lock().ok().and_then(|mut slot| slot.take());
        match sender {
            Some(sender) => sender.send(result).is_ok(),
            None => {
                tracing::warn!("platform tool completed more than once; ignoring");
                false
            }
        }
    }

    /// Deliver the tool's output. Returns `false` when the call was already
    /// completed or the turn no longer waits for it.
    pub fn succeed(&self, output: String) -> bool {
        self.send(Ok(output))
    }

    /// Deliver a failure message; the model sees it as the tool's error.
    pub fn fail(&self, message: String) -> bool {
        self.send(Err(message))
    }

    /// The turn was cancelled or stopped waiting; the host may abandon work.
    pub fn is_cancelled(&self) -> bool {
        self.cancellation.is_cancelled()
    }
}

/// The id of the tool call rig is executing right now. rig runs a batch's
/// calls one after another, and the progress hook records each id just
/// before its call executes, so the platform callback can read it.
#[derive(Clone, Default)]
pub struct CurrentToolCall(Arc<Mutex<Option<String>>>);

impl CurrentToolCall {
    pub fn set(&self, id: &str) {
        if let Ok(mut slot) = self.0.lock() {
            *slot = Some(id.to_string());
        }
    }

    pub fn get(&self) -> String {
        self.0
            .lock()
            .ok()
            .and_then(|slot| slot.clone())
            .unwrap_or_default()
    }
}

/// Wrap host tool definitions as rig dynamic tools dispatching to `executor`.
pub fn platform_tools(
    definitions: Vec<ClientToolDefinition>,
    executor: Arc<dyn PlatformToolExecutor>,
    current: CurrentToolCall,
) -> Vec<DynamicTool> {
    definitions
        .into_iter()
        .filter_map(|definition| {
            let parameters = serde_json::from_str(&definition.parameters_json)
                .unwrap_or_else(|_| serde_json::json!({ "type": "object", "properties": {} }));
            let name = definition.name.clone();
            let executor = executor.clone();
            let current = current.clone();
            let Ok(tool_name) = rig::message::ToolName::new(definition.name) else {
                return None;
            };
            Some(DynamicTool::new(
                tool_name,
                definition.description,
                parameters,
                move |arguments| {
                    let call = PlatformToolCall {
                        id: current.get(),
                        name: name.clone(),
                        arguments_json: arguments.to_string(),
                    };
                    let executor = executor.clone();
                    Box::pin(async move { dispatch(executor.as_ref(), call).await })
                },
            ))
        })
        .collect()
}

async fn dispatch(
    executor: &dyn PlatformToolExecutor,
    call: PlatformToolCall,
) -> Result<ToolOutput, ToolExecutionError> {
    let name = call.name.clone();
    let (completion, receiver, cancellation) = ToolCompletion::new();
    // Dropping this future (turn cancelled) marks the completion cancelled.
    let _guard = cancellation.drop_guard();
    executor.execute(call, completion);
    match receiver.await {
        Ok(Ok(output)) => Ok(ToolOutput::text(output)),
        Ok(Err(message)) => Err(ToolExecutionError::other(message)),
        Err(_) => Err(ToolExecutionError::other(format!(
            "platform tool `{name}` was dropped without a result"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Recording {
        calls: Mutex<Vec<PlatformToolCall>>,
        reply: fn(&PlatformToolCall, Arc<ToolCompletion>),
    }

    impl PlatformToolExecutor for Recording {
        fn execute(&self, call: PlatformToolCall, completion: Arc<ToolCompletion>) {
            self.calls.lock().unwrap().push(call.clone());
            (self.reply)(&call, completion);
        }
    }

    fn call(name: &str) -> PlatformToolCall {
        PlatformToolCall {
            id: "id-1".into(),
            name: name.into(),
            arguments_json: "{}".into(),
        }
    }

    #[tokio::test]
    async fn success_and_failure_reach_the_loop() {
        let ok = Recording {
            calls: Mutex::new(Vec::new()),
            reply: |call, completion| {
                assert!(completion.succeed(format!("ran {}", call.name)));
            },
        };
        let output = dispatch(&ok, call("search")).await.expect("succeeds");
        assert_eq!(output, ToolOutput::text("ran search"));

        let failing = Recording {
            calls: Mutex::new(Vec::new()),
            reply: |_, completion| {
                completion.fail("offline".into());
            },
        };
        let error = dispatch(&failing, call("search")).await.unwrap_err();
        assert!(error.to_string().contains("offline"), "{error}");
    }

    #[tokio::test]
    async fn completing_twice_is_ignored_and_late_completion_is_harmless() {
        let twice = Recording {
            calls: Mutex::new(Vec::new()),
            reply: |_, completion| {
                assert!(completion.succeed("first".into()));
                assert!(!completion.succeed("second".into()));
            },
        };
        let output = dispatch(&twice, call("t")).await.unwrap();
        assert_eq!(output, ToolOutput::text("first"));
    }

    #[tokio::test]
    async fn dropping_the_call_marks_the_completion_cancelled() {
        let stash: Arc<Mutex<Option<Arc<ToolCompletion>>>> = Arc::new(Mutex::new(None));
        struct Stash(Arc<Mutex<Option<Arc<ToolCompletion>>>>);
        impl PlatformToolExecutor for Stash {
            fn execute(&self, _call: PlatformToolCall, completion: Arc<ToolCompletion>) {
                *self.0.lock().unwrap() = Some(completion);
            }
        }
        let executor = Stash(stash.clone());
        let pending = dispatch(&executor, call("slow"));
        // Poll once so the executor runs, then drop the call like a
        // cancelled turn does.
        let mut pending = Box::pin(pending);
        assert!(futures::poll!(pending.as_mut()).is_pending());
        drop(pending);
        let completion = stash.lock().unwrap().take().expect("executor ran");
        assert!(completion.is_cancelled());
        assert!(!completion.succeed("too late".into()));
    }

    #[test]
    fn current_call_tracks_the_latest_id() {
        let current = CurrentToolCall::default();
        assert_eq!(current.get(), "");
        current.set("a");
        current.set("b");
        assert_eq!(current.get(), "b");
    }
}
