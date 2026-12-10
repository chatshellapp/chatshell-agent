//! Client-side tool results (one tool-role message per call, as the mobile
//! clients send them) reach Chat Completions wires as one contiguous run of
//! `tool` messages after the assistant `tool_calls` message, even when a
//! result carries an image that the wire moves into user content. Strict
//! endpoints (MiniMax, DeepSeek) reject a `tool_calls` message whose tool
//! messages are interrupted.

use chatshell_agent_core::run_generation;
use chatshell_agent_core::types::{
    AgentEvent, AgentRequest, ChatMessage, ChatToolCall, ClientToolDefinition, MessageRole,
    ProviderConfig, ProviderKind, SamplingParameters,
};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

/// Serve one SSE reply and return the request body the server received.
fn serve_capture() -> (u16, std::sync::mpsc::Receiver<String>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut buf = Vec::new();
        let mut chunk = [0u8; 65536];
        loop {
            let Ok(n) = stream.read(&mut chunk) else {
                return;
            };
            if n == 0 {
                return;
            }
            buf.extend_from_slice(&chunk[..n]);
            let text = String::from_utf8_lossy(&buf).to_string();
            if let Some(end) = text.find("\r\n\r\n") {
                let length: usize = text[..end]
                    .lines()
                    .find_map(|line| {
                        line.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .and_then(|v| v.trim().parse().ok())
                    })
                    .unwrap_or(0);
                if buf.len() >= end + 4 + length {
                    let _ = tx.send(text[end + 4..].to_string());
                    break;
                }
            }
        }
        let body = "data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
        std::thread::sleep(std::time::Duration::from_millis(300));
    });
    (port, rx)
}

fn message(role: MessageRole, content: &str) -> ChatMessage {
    ChatMessage {
        role,
        content: content.into(),
        reasoning_content: None,
        images: vec![],
        tool_calls: vec![],
        tool_call_id: None,
        tool_result_call_id: None,
    }
}

fn tool_call(id: &str) -> ChatToolCall {
    ChatToolCall {
        id: id.into(),
        call_id: Some(id.into()),
        name: "mcp_tool_use".into(),
        arguments_json: "{}".into(),
    }
}

fn tool_result(id: &str, content: &str) -> ChatMessage {
    let mut result = message(MessageRole::Tool, content);
    result.tool_call_id = Some(id.into());
    result.tool_result_call_id = Some(id.into());
    result
}

/// Send `messages` over the Chat Completions wire; return the wire messages.
async fn wire_messages(messages: Vec<ChatMessage>) -> Vec<Value> {
    let (port, body) = serve_capture();
    let request = AgentRequest {
        provider: ProviderConfig {
            kind: ProviderKind::OpenAi,
            api_key: Some("k".into()),
            base_url: Some(format!("http://127.0.0.1:{port}/v1")),
            api_style: Some("chat_completions".into()),
        },
        model: "m".into(),
        messages,
        parameters: SamplingParameters::default(),
        tools: vec![ClientToolDefinition {
            name: "mcp_tool_use".into(),
            description: "Call an MCP tool".into(),
            parameters_json: r#"{"type":"object","properties":{}}"#.into(),
        }],
    };
    let (tx, mut rx) = tokio::sync::mpsc::channel(64);
    let run = tokio::spawn(run_generation(request, tx, CancellationToken::new()));
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        while let Some(event) = rx.recv().await {
            if matches!(event, Ok(AgentEvent::Completed { .. })) {
                break;
            }
        }
    })
    .await
    .expect("stream timed out");
    run.await.unwrap().expect("generation failed");
    let body: Value = serde_json::from_str(&body.recv().unwrap()).unwrap();
    body["messages"].as_array().unwrap().clone()
}

/// Every assistant `tool_calls` message is followed directly by one tool
/// message per call id.
fn assert_tool_results_contiguous(wire: &[Value]) {
    for (index, entry) in wire.iter().enumerate() {
        let Some(calls) = entry["tool_calls"].as_array() else {
            continue;
        };
        let expected: Vec<&str> = calls.iter().map(|c| c["id"].as_str().unwrap()).collect();
        let following: Vec<&str> = wire[index + 1..]
            .iter()
            .take(expected.len())
            .map(|m| {
                assert_eq!(m["role"], "tool", "tool_calls interrupted: {wire:#?}");
                m["tool_call_id"].as_str().unwrap()
            })
            .collect();
        assert_eq!(following, expected);
    }
}

const IMAGE_RESULT: &str = "screenshot\ndata:image/png;base64,iVBORw0KGgo=";

fn tool_turn() -> Vec<ChatMessage> {
    let mut assistant = message(MessageRole::Assistant, "");
    assistant.tool_calls = vec![tool_call("call_a"), tool_call("call_b")];
    vec![
        message(MessageRole::System, "sys"),
        message(MessageRole::User, "hi"),
        assistant,
        tool_result("call_a", IMAGE_RESULT),
        tool_result("call_b", "text result"),
    ]
}

#[tokio::test]
async fn in_loop_image_result_keeps_tool_messages_contiguous() {
    let wire = wire_messages(tool_turn()).await;
    assert_tool_results_contiguous(&wire);
    // The lifted image still reaches the model, after the tool messages.
    let last = wire.last().unwrap();
    assert_eq!(last["role"], "user");
    assert!(last.to_string().contains("image_url"), "{last}");
}

#[tokio::test]
async fn replayed_image_result_keeps_tool_messages_contiguous() {
    let mut messages = tool_turn();
    messages.push(message(MessageRole::Assistant, "done"));
    messages.push(message(MessageRole::User, "next"));
    let wire = wire_messages(messages).await;
    assert_tool_results_contiguous(&wire);
}
