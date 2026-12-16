//! A call to a tool the turn does not offer is answered with an error
//! result, so the model sees what went wrong and can carry on, instead of
//! the run failing. A model that keeps calling unknown tools still ends the
//! run once it has made [`MAX_UNKNOWN_TOOL_CALLS`] such calls.

use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};

use rig::agent::{
    AgentHook, HookContext, InvalidToolCallAction, InvalidToolCallContext, InvalidToolCallReason,
};

/// Unknown-tool calls answered per turn before the run fails.
pub(crate) const MAX_UNKNOWN_TOOL_CALLS: usize = 3;

/// Prefix of the error result the model gets.
pub(crate) const UNKNOWN_TOOL_PREFIX: &str = "Error: unknown tool";

/// The error result the model gets for a call to `name`.
pub(crate) fn unknown_tool_message(name: &str, available: &[String]) -> String {
    if available.is_empty() {
        format!("{UNKNOWN_TOOL_PREFIX} '{name}'. No tools are available; answer without tools.")
    } else {
        format!(
            "{UNKNOWN_TOOL_PREFIX} '{name}'. Available tools: {}. Call one of these or answer without tools.",
            available.join(", ")
        )
    }
}

/// Rig hook that answers unknown tool calls with an error result.
#[derive(Default)]
pub(crate) struct UnknownToolHook {
    answered: AtomicUsize,
}

impl AgentHook for UnknownToolHook {
    fn on_invalid_tool_call(
        &self,
        _ctx: &HookContext,
        event: &InvalidToolCallContext,
    ) -> impl Future<Output = Option<InvalidToolCallAction>> + Send {
        let action = match event.reason {
            InvalidToolCallReason::UnknownTool => {
                let answered = self.answered.fetch_add(1, Ordering::Relaxed);
                if answered >= MAX_UNKNOWN_TOOL_CALLS {
                    tracing::warn!(
                        "🔧 Model called unknown tool '{}' again ({} calls); ending the turn",
                        event.tool_name,
                        answered + 1
                    );
                    Some(InvalidToolCallAction::fail())
                } else {
                    tracing::warn!(
                        "🔧 Model called unknown tool '{}'; answering with an error",
                        event.tool_name
                    );
                    Some(InvalidToolCallAction::skip(unknown_tool_message(
                        &event.tool_name,
                        &event.available_tools,
                    )))
                }
            }
            // A disallowed choice is the final call's business
            // (`FinalCallHook`); malformed arguments get rig's own feedback.
            _ => None,
        };
        async move { action }
    }
}
