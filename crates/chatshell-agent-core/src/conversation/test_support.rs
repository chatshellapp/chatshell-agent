//! Offline scripted model and helpers for turn-loop tests.

use std::convert::Infallible;

use rig::__core::test_utils::{MockCompletionModel, MockError, MockStreamEvent, mock_final};
use rig::agent::{Agent, AgentBuilder};
use rig::completion::{FinishReason, Usage};
use rig::tool::{Tool, ToolContext};
use serde::Deserialize;
use serde_json::json;

/// One scripted provider event, yielded by the scripted model in order.
pub type MockEvent = MockStreamEvent;

/// Deterministic offline completion model: each model call consumes the
/// next scripted call; being called more times than scripted fails the
/// call. Clones share the script and the recorded requests
/// (`requests()`).
pub type ScriptedModel = MockCompletionModel;

pub fn scripted_model(calls: Vec<Vec<MockEvent>>) -> ScriptedModel {
    MockCompletionModel::from_stream_turns(calls)
}

pub fn text_event(text: &str) -> MockEvent {
    MockStreamEvent::text(text)
}

pub fn reasoning_delta_event(id: &str, text: &str) -> MockEvent {
    MockStreamEvent::reasoning_delta_with_id(id, text)
}

/// A whole reasoning block restating the part streamed under `id`: the
/// shape Anthropic emits at `content_block_stop` after thinking deltas.
pub fn reasoning_restatement_event(id: &str, text: &str) -> MockEvent {
    MockStreamEvent::Reasoning {
        id: id.to_string(),
        text: text.to_string(),
    }
}

/// A standalone whole reasoning block, with no deltas before it.
pub fn reasoning_block_event(id: &str, text: &str) -> MockEvent {
    MockStreamEvent::Reasoning {
        id: id.to_string(),
        text: text.to_string(),
    }
}

pub fn tool_call_event(call_id: &str, name: &str, arguments: serde_json::Value) -> MockEvent {
    MockStreamEvent::ToolCall {
        id: call_id.to_string(),
        name: name.to_string(),
        arguments,
        call_id: Some(call_id.to_string()),
    }
}

pub fn final_event() -> MockEvent {
    MockStreamEvent::FinalResponse(mock_final(Usage::default()))
}

/// The end of a model call that reports its token usage.
pub fn final_event_with_usage(input_tokens: u64, output_tokens: u64) -> MockEvent {
    let mut usage = Usage::default();
    usage.input_tokens = Some(input_tokens);
    usage.output_tokens = Some(output_tokens);
    usage.total_tokens = Some(input_tokens + output_tokens);
    MockStreamEvent::FinalResponse(mock_final(usage))
}

pub fn length_final_event() -> MockEvent {
    let mut finish = mock_final(Usage::default());
    finish.reason = Some(FinishReason::Length);
    MockStreamEvent::FinalResponse(finish)
}

/// The end of a model call the provider's content filter stopped (an
/// Anthropic `refusal`, an OpenAI `content_filter`).
pub fn content_filter_final_event() -> MockEvent {
    let mut finish = mock_final(Usage::default());
    finish.reason = Some(FinishReason::ContentFilter);
    MockStreamEvent::FinalResponse(finish)
}

/// The end of a model call with a finish reason rig does not know (a
/// compatible server's own value).
pub fn unknown_final_event(reason: &str) -> MockEvent {
    let mut finish = mock_final(Usage::default());
    finish.reason = Some(FinishReason::Other(reason.to_owned()));
    MockStreamEvent::FinalResponse(finish)
}

pub fn error_event(message: &str) -> MockEvent {
    MockStreamEvent::Error(MockError::provider(message))
}

#[derive(Deserialize)]
pub struct EchoArgs {
    text: String,
}

/// Minimal registered tool whose result ("echo: <text>") is recognizable.
pub struct EchoTool;

impl Tool for EchoTool {
    const NAME: &'static str = "echo";
    type Args = EchoArgs;
    type Output = String;
    type Error = Infallible;

    fn description(&self) -> String {
        "Echo the text argument back".to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": { "text": { "type": "string" } },
            "required": ["text"]
        })
    }

    async fn call(&self, _context: &mut ToolContext, args: EchoArgs) -> Result<String, Infallible> {
        Ok(format!("echo: {}", args.text))
    }
}

pub fn scripted_agent(calls: Vec<Vec<MockEvent>>, with_echo_tool: bool) -> Agent {
    let model = scripted_model(calls);
    if with_echo_tool {
        AgentBuilder::new(model).tool(EchoTool).build()
    } else {
        AgentBuilder::new(model).build()
    }
}
