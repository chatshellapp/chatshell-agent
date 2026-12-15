//! Per-tool progress from inside rig's tool execution.
//!
//! rig announces a model call's tool calls up front, runs them one after
//! another, and surfaces their results only after the whole batch settled
//! (`rig-agent` `drive_tool_calls`: "the tool batch commits and surfaces
//! atomically"). The stream therefore says nothing about which call is
//! running or how long each took. This hook does: `on_dispatch` fires right
//! before a call executes (after earlier hooks such as the permission gate
//! allowed it) and `on_outcome` right after it resolves.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rig::agent::{
    AgentHook, DispatchAction, DispatchEvent, HookContext, OutcomeAction, OutcomeEvent,
};
use rig::effect::EffectKind;

/// One tool call's progress.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolProgressEvent {
    /// The call starts executing now.
    Running { tool_call_id: String },
    /// The call resolved (ran, failed, or was skipped); `duration_ms` is
    /// measured from its own `Running`, absent when it never ran.
    Finished {
        tool_call_id: String,
        duration_ms: Option<u64>,
    },
}

pub type ToolProgressSink = Arc<dyn Fn(ToolProgressEvent) + Send + Sync>;

/// rig hook reporting [`ToolProgressEvent`]s. Attach it after the permission
/// hook, so a call's time starts once it is allowed to run.
#[derive(Clone)]
pub struct ToolProgressHook {
    sink: ToolProgressSink,
    started: Arc<Mutex<HashMap<String, Instant>>>,
}

impl ToolProgressHook {
    pub fn new(sink: ToolProgressSink) -> Self {
        Self {
            sink,
            started: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    pub fn running(&self, id: &str, at: Instant) {
        if let Ok(mut started) = self.started.lock() {
            started.insert(id.to_string(), at);
        }
        (self.sink)(ToolProgressEvent::Running {
            tool_call_id: id.to_string(),
        });
    }

    pub fn finished(&self, id: &str, at: Instant) {
        let began = self.started.lock().ok().and_then(|mut s| s.remove(id));
        let duration_ms = began.map(|began| {
            u64::try_from(at.saturating_duration_since(began).as_millis()).unwrap_or(u64::MAX)
        });
        (self.sink)(ToolProgressEvent::Finished {
            tool_call_id: id.to_string(),
            duration_ms,
        });
    }
}

impl AgentHook for ToolProgressHook {
    fn on_dispatch(
        &self,
        _ctx: &HookContext,
        event: DispatchEvent<'_>,
    ) -> impl Future<Output = DispatchAction> + Send {
        if let (EffectKind::ToolCall { .. }, Some(id)) = (event.kind, event.call_id) {
            self.running(&id.wire(), Instant::now());
        }
        async { DispatchAction::Proceed }
    }

    fn on_outcome(
        &self,
        _ctx: &HookContext,
        event: OutcomeEvent<'_>,
    ) -> impl Future<Output = OutcomeAction> + Send {
        if let (EffectKind::ToolCall { .. }, Some(id)) = (event.kind, event.call_id) {
            self.finished(&id.wire(), Instant::now());
        }
        async { OutcomeAction::Proceed }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn capture() -> (ToolProgressHook, Arc<Mutex<Vec<ToolProgressEvent>>>) {
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink_events = events.clone();
        let hook = ToolProgressHook::new(Arc::new(move |event| {
            sink_events.lock().unwrap().push(event);
        }));
        (hook, events)
    }

    #[test]
    fn reports_each_call_with_its_own_duration() {
        let (hook, events) = capture();
        let t0 = Instant::now();
        hook.running("a", t0);
        hook.finished("a", t0 + Duration::from_millis(300));
        hook.running("b", t0 + Duration::from_millis(300));
        hook.finished("b", t0 + Duration::from_millis(1_000));

        assert_eq!(
            *events.lock().unwrap(),
            vec![
                ToolProgressEvent::Running {
                    tool_call_id: "a".into()
                },
                ToolProgressEvent::Finished {
                    tool_call_id: "a".into(),
                    duration_ms: Some(300)
                },
                ToolProgressEvent::Running {
                    tool_call_id: "b".into()
                },
                ToolProgressEvent::Finished {
                    tool_call_id: "b".into(),
                    duration_ms: Some(700)
                },
            ]
        );
    }

    #[test]
    fn a_call_that_never_ran_has_no_duration() {
        let (hook, events) = capture();
        hook.finished("skipped", Instant::now());
        assert_eq!(
            *events.lock().unwrap(),
            vec![ToolProgressEvent::Finished {
                tool_call_id: "skipped".into(),
                duration_ms: None
            }]
        );
    }
}
