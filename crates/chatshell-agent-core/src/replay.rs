//! Replayed conversation history as rig messages, for every host.
//!
//! A host walks its stored messages and hands each to a [`Replay`]: user
//! messages it builds itself (attachments differ per platform), assistant
//! turns with their tool calls, and tool results. The replay names each
//! result after the call it answers and merges consecutive results into one
//! rig message, the shape rig's own multi-turn loop produces: kept apart,
//! anything a wire moves out of a result (tool-result images become user
//! content on Chat Completions) lands between the results, and strict
//! endpoints (MiniMax, DeepSeek) reject an assistant `tool_calls` message
//! not followed by all of its tool messages.

use std::collections::HashMap;

use rig::completion::Message;
use rig::message::{
    AssistantContent, AssistantMessage, CallId, ToolCall, ToolFunction, ToolName,
    ToolResultContent, UserContent,
};

/// Stand-in for a tool name the history did not keep: rig requires a
/// non-empty name on every call and result.
pub const UNKNOWN_TOOL_NAME: &str = "tool";

/// `name` as a rig tool name, or [`UNKNOWN_TOOL_NAME`] when it is empty.
pub fn tool_name(name: &str) -> ToolName {
    ToolName::new(name)
        .or_else(|_| ToolName::new(UNKNOWN_TOOL_NAME))
        .expect("the stand-in tool name is non-empty")
}

/// The one id a call and the result answering it share: the replay
/// correlator (`call_id`, OpenAI Responses) when the provider issued one,
/// else the call's id.
pub fn call_identity(id: &str, call_id: Option<&str>) -> CallId {
    CallId::from_wire(call_id.filter(|call_id| !call_id.is_empty()).unwrap_or(id))
}

/// One stored tool call of an assistant turn.
#[derive(Debug, Clone, Copy)]
pub struct ReplayedCall<'a> {
    pub id: &'a str,
    pub call_id: Option<&'a str>,
    pub name: &'a str,
    /// The arguments as the model sent them; text that is not a JSON
    /// object is kept as invalid arguments rather than dropped.
    pub arguments_json: &'a str,
}

/// An assistant turn: reasoning, text (left out when empty), then its tool
/// calls.
pub fn assistant_message(text: &str, reasoning: Option<&str>, calls: &[ReplayedCall]) -> Message {
    let mut content = Vec::new();
    if let Some(reasoning) = reasoning.filter(|r| !r.is_empty()) {
        content.push(AssistantContent::reasoning(reasoning));
    }
    if !text.is_empty() {
        content.push(AssistantContent::text(text));
    }
    for call in calls {
        content.push(AssistantContent::ToolCall(ToolCall::new(
            call_identity(call.id, call.call_id),
            ToolFunction::parse(tool_name(call.name), call.arguments_json),
        )));
    }
    if content.is_empty() {
        content.push(AssistantContent::text(""));
    }
    Message::Assistant(AssistantMessage::new(content))
}

/// A tool result. Images a host returned as `data:image/...;base64,` lines
/// (read tool pages, video frames) go back as image blocks, as in the live
/// turn.
pub fn tool_result_message(
    tool_call_id: &str,
    call_id: Option<&str>,
    name: &str,
    output: &str,
) -> Message {
    let content = crate::tool_images::tool_result_content(output)
        .unwrap_or_else(|| vec![ToolResultContent::text(output)]);
    Message::User {
        content: vec![UserContent::tool_result(
            call_identity(tool_call_id, call_id),
            tool_name(name),
            content,
        )],
    }
}

/// Builds the replayed message list; see the module docs.
#[derive(Debug, Default)]
pub struct Replay {
    messages: Vec<Message>,
    call_names: HashMap<String, String>,
    previous_was_tool: bool,
}

impl Replay {
    pub fn new() -> Self {
        Self::default()
    }

    /// A message the host built (a user turn with its attachments).
    pub fn push(&mut self, message: Message) {
        self.messages.push(message);
        self.previous_was_tool = false;
    }

    pub fn assistant(&mut self, text: &str, reasoning: Option<&str>, calls: &[ReplayedCall]) {
        for call in calls {
            self.call_names
                .insert(call.id.to_string(), call.name.to_string());
            if let Some(call_id) = call.call_id.filter(|id| !id.is_empty()) {
                self.call_names
                    .insert(call_id.to_string(), call.name.to_string());
            }
        }
        self.push(assistant_message(text, reasoning, calls));
    }

    /// A tool result, named after the call it answers and merged with the
    /// results just before it.
    pub fn tool_result(&mut self, tool_call_id: &str, call_id: Option<&str>, output: &str) {
        let name = call_id
            .filter(|id| !id.is_empty())
            .and_then(|id| self.call_names.get(id))
            .or_else(|| self.call_names.get(tool_call_id))
            .map(String::as_str)
            .unwrap_or(UNKNOWN_TOOL_NAME);
        let message = tool_result_message(tool_call_id, call_id, name, output);
        match (self.previous_was_tool, self.messages.last_mut(), message) {
            (true, Some(Message::User { content: group }), Message::User { content }) => {
                group.extend(content);
            }
            (_, _, message) => self.messages.push(message),
        }
        self.previous_was_tool = true;
    }

    pub fn finish(self) -> Vec<Message> {
        self.messages
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call<'a>(id: &'a str, call_id: Option<&'a str>, name: &'a str) -> ReplayedCall<'a> {
        ReplayedCall {
            id,
            call_id,
            name,
            arguments_json: r#"{"path":"a.txt"}"#,
        }
    }

    fn result_names(message: &Message) -> Vec<(String, String)> {
        let Message::User { content } = message else {
            panic!("{message:?}")
        };
        content
            .iter()
            .map(|c| match c {
                UserContent::ToolResult(r) => (r.call.wire().to_string(), r.name.to_string()),
                other => panic!("{other:?}"),
            })
            .collect()
    }

    #[test]
    fn consecutive_results_merge_and_are_named_after_their_calls() {
        let mut replay = Replay::new();
        replay.push(Message::user("read both"));
        replay.assistant(
            "",
            Some("thinking"),
            &[
                call("tc1", None, "read"),
                call("tc2", Some("resp2"), "grep"),
            ],
        );
        replay.tool_result("tc1", None, "one");
        replay.tool_result("tc2", Some("resp2"), "two");
        replay.assistant("done", None, &[]);
        replay.tool_result("orphan", None, "lost");
        let messages = replay.finish();
        assert_eq!(messages.len(), 5);
        assert_eq!(
            result_names(&messages[2]),
            [
                ("tc1".to_string(), "read".to_string()),
                ("resp2".to_string(), "grep".to_string())
            ]
        );
        assert_eq!(
            result_names(&messages[4]),
            [("orphan".to_string(), UNKNOWN_TOOL_NAME.to_string())]
        );
    }

    #[test]
    fn assistant_turns_skip_empty_text_and_keep_invalid_arguments() {
        let Message::Assistant(message) = assistant_message("", Some("r"), &[]) else {
            panic!()
        };
        assert_eq!(message.content.len(), 1, "reasoning only: {message:?}");

        let broken = ReplayedCall {
            arguments_json: "not json",
            ..call("tc", None, "")
        };
        let Message::Assistant(message) = assistant_message("", None, &[broken]) else {
            panic!()
        };
        let Some(AssistantContent::ToolCall(tool_call)) = message.content.first() else {
            panic!("{message:?}")
        };
        assert_eq!(tool_call.function.name.as_str(), UNKNOWN_TOOL_NAME);
        assert!(
            format!("{:?}", tool_call.function).contains("not json"),
            "{tool_call:?}"
        );

        let Message::Assistant(message) = assistant_message("", None, &[]) else {
            panic!()
        };
        assert_eq!(message.content.len(), 1, "never empty");
    }

    #[test]
    fn calls_and_results_key_on_the_provider_call_id_when_kept() {
        let Message::Assistant(message) = assistant_message(
            "answer",
            Some("because"),
            &[call("tc_1", Some("call_9"), "web_search")],
        ) else {
            panic!()
        };
        let content: Vec<_> = message.content.iter().collect();
        assert!(matches!(content[0], AssistantContent::Reasoning(_)));
        assert!(matches!(content[1], AssistantContent::Text(t) if t.text == "answer"));
        let AssistantContent::ToolCall(tool_call) = content[2] else {
            panic!("{content:?}")
        };
        assert_eq!(tool_call.id.wire(), "call_9");
        assert_eq!(
            serde_json::Value::Object(tool_call.function.arguments.clone()),
            serde_json::json!({"path": "a.txt"})
        );

        let with_call_id = tool_result_message("tc_1", Some("call_9"), "read", "x");
        assert_eq!(
            result_names(&with_call_id),
            [("call_9".to_string(), "read".to_string())]
        );
        let empty_call_id = tool_result_message("tc_4", Some(""), "read", "x");
        assert_eq!(
            result_names(&empty_call_id),
            [("tc_4".to_string(), "read".to_string())]
        );
    }
}
