//! Offline scripted model and helpers for turn-loop tests.

use std::collections::VecDeque;
use std::convert::Infallible;
use std::sync::{Arc, Mutex};

use rig::agent::{Agent, AgentBuilder};
use rig::completion::{
    CompletionError, CompletionModel, CompletionRequest, CompletionResponse, FinishReason, Usage,
};
use rig::message::{Reasoning, ReasoningContent};
use rig::streaming::{
    RawStreamingChoice, RawStreamingToolCall, StreamFinal, StreamPartId,
    StreamingCompletionResponse, WireId,
};
use rig::tool::{Tool, ToolContext};
use serde::Deserialize;
use serde_json::json;

/// One raw provider event, yielded by the scripted model in order.
pub type MockEvent = Result<RawStreamingChoice, CompletionError>;

pub fn text_event(text: &str) -> MockEvent {
    Ok(RawStreamingChoice::Message(text.to_string()))
}

pub fn reasoning_delta_event(id: &str, text: &str) -> MockEvent {
    Ok(RawStreamingChoice::ReasoningDelta {
        id: StreamPartId::wire(id),
        provider_id: None,
        reasoning: text.to_string(),
    })
}

/// A wire-sent reasoning block end restating the whole block text: the
/// shape Anthropic emits at `content_block_stop` after thinking deltas.
pub fn reasoning_restatement_event(id: &str, text: &str) -> MockEvent {
    Ok(RawStreamingChoice::ReasoningEnd {
        id: StreamPartId::wire(id),
        reasoning: Some(Reasoning {
            id: None,
            content: vec![ReasoningContent::Text {
                text: text.to_string(),
                signature: None,
            }],
        }),
        signature: None,
        wire_sent: true,
    })
}

pub fn reasoning_block_event(id: &str, content: ReasoningContent) -> MockEvent {
    Ok(RawStreamingChoice::Reasoning {
        id: StreamPartId::wire(id),
        provider_id: None,
        content,
    })
}

pub fn tool_call_event(call_id: &str, name: &str, arguments: serde_json::Value) -> MockEvent {
    Ok(RawStreamingChoice::ToolCall(RawStreamingToolCall {
        id: StreamPartId::wire(call_id),
        tool_id: WireId::new(call_id),
        internal_call_id: format!("internal-{call_id}"),
        call_id: Some(call_id.to_string()),
        name: name.to_string(),
        arguments,
        signature: None,
        additional_params: None,
    }))
}

pub fn final_event() -> MockEvent {
    Ok(RawStreamingChoice::FinalResponse(StreamFinal::new(
        "mock",
        Usage::new(),
    )))
}

/// The end of a model call that reports its token usage.
pub fn final_event_with_usage(input_tokens: u64, output_tokens: u64) -> MockEvent {
    let mut usage = Usage::new();
    usage.input_tokens = input_tokens;
    usage.output_tokens = output_tokens;
    usage.total_tokens = input_tokens + output_tokens;
    Ok(RawStreamingChoice::FinalResponse(StreamFinal::new(
        "mock", usage,
    )))
}

pub fn length_final_event() -> MockEvent {
    Ok(RawStreamingChoice::FinalResponse(
        StreamFinal::new("mock", Usage::new()).with_finish_reason(FinishReason::Length),
    ))
}

pub fn error_event(message: &str) -> MockEvent {
    Err(CompletionError::ProviderError(message.to_string()))
}

/// Deterministic offline completion model: each model call pops the next
/// scripted call of raw provider events. Being called more times than
/// scripted fails the test.
pub struct ScriptedModel {
    pub calls: Arc<Mutex<VecDeque<Vec<MockEvent>>>>,
    /// Every streamed request, in call order.
    pub requests: Arc<Mutex<Vec<CompletionRequest>>>,
}

impl ScriptedModel {
    pub fn new(calls: Vec<Vec<MockEvent>>) -> Self {
        Self {
            calls: Arc::new(Mutex::new(calls.into())),
            requests: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl CompletionModel for ScriptedModel {
    async fn completion(
        &self,
        _request: CompletionRequest,
    ) -> Result<CompletionResponse, CompletionError> {
        Err(CompletionError::ResponseError(
            "non-streaming completion is not scripted".to_string(),
        ))
    }

    async fn stream(
        &self,
        request: CompletionRequest,
    ) -> Result<StreamingCompletionResponse, CompletionError> {
        self.requests.lock().unwrap().push(request);
        let events = self
            .calls
            .lock()
            .unwrap()
            .pop_front()
            .expect("scripted model was called more times than scripted");
        Ok(StreamingCompletionResponse::stream(
            "mock",
            Box::pin(futures::stream::iter(events)),
        ))
    }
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
    let model = ScriptedModel::new(calls);
    if with_echo_tool {
        AgentBuilder::new(model).tool(EchoTool).build()
    } else {
        AgentBuilder::new(model).build()
    }
}
