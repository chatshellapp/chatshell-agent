//! Regressions for OpenAI-compatible gateways' streams, run end to end:
//! the agent a request builds streams a scripted SSE reply from a local
//! server through a whole turn.

use std::io::{Read, Write};

use rig::completion::Message;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::*;
use crate::conversation::{TurnEvent, TurnOptions, TurnResult, run_turn};
use crate::types::{ProviderConfig, SamplingParameters};

/// Serves one HTTP request with `events` as an SSE stream; returns the
/// base URL (`http://127.0.0.1:<port>/v1`).
fn serve_sse(events: Vec<Value>, done_marker: bool) -> String {
    serve_sse_capturing(events, done_marker).0
}

/// [`serve_sse`], also handing over the raw request it received.
fn serve_sse_capturing(
    events: Vec<Value>,
    done_marker: bool,
) -> (String, std::sync::mpsc::Receiver<String>) {
    let (request_tx, request_rx) = std::sync::mpsc::channel();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut raw = Vec::new();
        let mut buf = [0u8; 8192];
        // Read the headers and the body its Content-Length announces.
        loop {
            let n = stream.read(&mut buf).unwrap_or(0);
            if n == 0 {
                break;
            }
            raw.extend_from_slice(&buf[..n]);
            if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&raw[..end]).to_ascii_lowercase();
                let length = head
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                if raw.len() >= end + 4 + length {
                    break;
                }
            }
        }
        let _ = request_tx.send(String::from_utf8_lossy(&raw).into_owned());
        let mut body = String::new();
        for event in events {
            let kind = event["type"].as_str().map(str::to_owned);
            if let Some(kind) = kind {
                body.push_str(&format!("event: {kind}\n"));
            }
            body.push_str(&format!("data: {event}\n\n"));
        }
        if done_marker {
            body.push_str("data: [DONE]\n\n");
        }
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let _ = stream.write_all(response.as_bytes());
        let _ = stream.flush();
    });
    (format!("http://127.0.0.1:{port}/v1"), request_rx)
}

async fn turn(base_url: String, api_style: Option<&str>) -> (TurnResult, Vec<TurnEvent>) {
    let request = AgentRequest {
        provider: ProviderConfig {
            provider_type: "custom_openai".into(),
            api_key: Some("sk-test".into()),
            base_url: Some(base_url),
            api_style: api_style.map(str::to_owned),
        },
        model: "e2e-minimax".into(),
        messages: vec![],
        parameters: SamplingParameters::default(),
    };
    let agent = create_agent(&request, None, AgentExtras::default())
        .await
        .expect("the agent builds")
        .agent;
    let mut events = Vec::new();
    let mut sink = |event: TurnEvent| {
        events.push(event);
        true
    };
    let result = run_turn(
        agent,
        Message::user("hi"),
        Vec::new(),
        &CancellationToken::new(),
        &TurnOptions::new(4, "wire-test"),
        &mut sink,
    )
    .await
    .expect("the turn succeeds");
    (result, events)
}

/// LiteLLM's Responses stream (captured from a MiniMax deployment) ends
/// with `"text": {}`: no `format`. rig 0.42/0.43 failed the whole stream
/// to decode on it, and on the `"tools": null` some gateways send in
/// `response.created` for a tool-free request.
#[tokio::test]
async fn responses_stream_without_text_format_completes() {
    let item = "msg_1";
    let response = |status: &str, output: Value| {
        json!({
            "id": "resp_1", "object": "response", "created_at": 1797333246,
            "model": "e2e-minimax", "status": status, "output": output,
            "parallel_tool_calls": true, "tool_choice": "auto", "tools": [],
            "reasoning": {"effort": null, "summary": null}, "store": true
        })
    };
    let message = json!({
        "id": item, "type": "message", "role": "assistant", "status": "completed",
        "content": [{"type": "output_text", "text": "Hi there", "annotations": []}]
    });
    let mut completed = response("completed", json!([message.clone()]));
    completed["text"] = json!({});
    completed["usage"] = json!({
        "input_tokens": 204, "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 11, "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 215
    });
    let mut created = response("in_progress", json!([]));
    created["tools"] = Value::Null;
    let base_url = serve_sse(
        vec![
            json!({"type": "response.created", "sequence_number": 0, "response": created}),
            json!({"type": "response.output_item.added", "sequence_number": 1, "output_index": 0,
                   "item": {"id": item, "type": "message", "role": "assistant", "status": "in_progress", "content": []}}),
            json!({"type": "response.content_part.added", "sequence_number": 2, "item_id": item,
                   "output_index": 0, "content_index": 0,
                   "part": {"type": "output_text", "text": "", "annotations": []}}),
            json!({"type": "response.output_text.delta", "sequence_number": 3, "item_id": item,
                   "output_index": 0, "content_index": 0, "delta": "Hi there"}),
            json!({"type": "response.output_text.done", "sequence_number": 4, "item_id": item,
                   "output_index": 0, "content_index": 0, "text": "Hi there"}),
            json!({"type": "response.output_item.done", "sequence_number": 5, "output_index": 0, "item": message}),
            json!({"type": "response.completed", "sequence_number": 6, "response": completed}),
        ],
        false,
    );
    let (result, events) = turn(base_url, None).await;
    assert_eq!(result.content, "Hi there");
    assert_eq!(result.interrupted, None);
    assert_eq!(result.usage.input_tokens, 204);
    assert_eq!(result.usage.output_tokens, 11);
    assert_eq!(
        events,
        vec![TurnEvent::TextDelta {
            text: "Hi there".into()
        }]
    );
}

/// MiniMax's abnormal terminal Chat Completions chunk carries a `usage`
/// object without `prompt_tokens`; it must not fail the turn.
#[tokio::test]
async fn chat_stream_with_usage_missing_prompt_tokens_completes() {
    let chunk = |delta: Value, finish: Value| {
        json!({
            "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1797333246,
            "model": "e2e-minimax",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]
        })
    };
    let mut last = chunk(json!({}), json!("stop"));
    last["usage"] = json!({"completion_tokens": 3, "total_tokens": 3});
    let base_url = serve_sse(
        vec![
            chunk(
                json!({"role": "assistant", "content": "Hello"}),
                Value::Null,
            ),
            chunk(json!({"content": " world"}), Value::Null),
            last,
        ],
        true,
    );
    let (result, _) = turn(base_url, Some("chat_completions")).await;
    assert_eq!(result.content, "Hello world");
    assert_eq!(result.interrupted, None);
    assert_eq!(result.usage.output_tokens, 3);
    assert_eq!(result.usage.input_tokens, 0, "an unreported count is zero");
}

/// The `detail` a user image goes out with on Chat Completions: the wire's
/// `auto` by default, `high` for MiniMax, which rejects `auto`.
#[tokio::test]
async fn user_images_take_the_detail_their_provider_accepts() {
    for (provider_type, expected) in [("custom_openai", "auto"), ("minimax", "high")] {
        let reply = json!({
            "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1797333246,
            "model": "vision",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "A dot."},
                         "finish_reason": "stop"}]
        });
        let (base_url, request) = serve_sse_capturing(vec![reply], true);
        let agent = create_agent(
            &AgentRequest {
                provider: ProviderConfig {
                    provider_type: provider_type.into(),
                    api_key: Some("sk-test".into()),
                    base_url: Some(base_url),
                    api_style: Some("chat_completions".into()),
                },
                model: "vision".into(),
                messages: vec![],
                parameters: SamplingParameters::default(),
            },
            None,
            AgentExtras::default(),
        )
        .await
        .expect("the agent builds")
        .agent;
        let image = crate::types::ChatMessageImage {
            media_type: "image/png".into(),
            base64: "iVBORw0KGgo=".into(),
        };
        let prompt = Message::User {
            content: user_content("what is this?", &[image], &[]),
        };
        let mut sink = |_: TurnEvent| true;
        run_turn(
            agent,
            prompt,
            Vec::new(),
            &CancellationToken::new(),
            &TurnOptions::new(4, "wire-test"),
            &mut sink,
        )
        .await
        .expect("the turn succeeds");

        let raw = request.recv().unwrap();
        let body: Value = serde_json::from_str(&raw[raw.find("\r\n\r\n").unwrap() + 4..]).unwrap();
        let detail = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|message| message["content"].as_array().cloned().unwrap_or_default())
            .find_map(|part| part["image_url"]["detail"].as_str().map(str::to_owned));
        assert_eq!(detail.as_deref(), Some(expected), "{provider_type}");
    }
}

/// A provider rejecting Off's first value (`none`) runs the turn again with
/// the next one (`minimal`), on the phones' request path.
#[tokio::test]
async fn a_rejected_reasoning_value_is_retried_with_the_next_one() {
    use crate::conversation::request::{TurnRequest, run_request};
    use crate::reasoning_level::ReasoningLevel;

    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (request_tx, request_rx) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        let reply = json!({
            "id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1797333246,
            "model": "e2e-reasoning",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"},
                         "finish_reason": "stop"}]
        });
        let responses = [
            {
                let body = r#"{"error":{"message":"Unsupported value: 'none' is not supported with this model. Supported values for reasoning_effort are: 'minimal', 'low'.","type":"invalid_request_error"}}"#;
                format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            },
            {
                let body = format!("data: {reply}\n\ndata: [DONE]\n\n");
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            },
        ];
        for response in responses {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut raw = Vec::new();
            let mut buf = [0u8; 8192];
            loop {
                let n = stream.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&raw[..end]).to_ascii_lowercase();
                    let length = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(0);
                    if raw.len() >= end + 4 + length {
                        break;
                    }
                }
            }
            let _ = request_tx.send(String::from_utf8_lossy(&raw).into_owned());
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        }
    });

    let request = TurnRequest {
        provider: ProviderConfig {
            provider_type: "custom_openai".into(),
            api_key: Some("sk-test".into()),
            base_url: Some(format!("http://127.0.0.1:{port}/v1")),
            api_style: Some("chat_completions".into()),
        },
        model: "e2e-reasoning".into(),
        messages: vec![crate::types::ChatMessage {
            role: crate::types::MessageRole::User,
            content: "hi".into(),
            reasoning_content: None,
            images: vec![],
            tool_calls: vec![],
            tool_call_id: None,
            tool_result_call_id: None,
        }],
        parameters: SamplingParameters {
            reasoning_level: Some(ReasoningLevel::Off),
            ..Default::default()
        },
        platform_tools: vec![],
        max_turns: 4,
        stream_errors: crate::conversation::StreamErrors::Log,
        ask_user: false,
        web: Default::default(),
        read: None,
    };
    let result = run_request(
        request,
        None,
        &CancellationToken::new(),
        std::sync::Arc::new(|_| {}),
    )
    .await
    .expect("the retried turn succeeds");
    assert_eq!(result.content, "ok");
    let first = request_rx.recv().unwrap();
    let second = request_rx.recv().unwrap();
    assert!(first.contains(r#""reasoning_effort":"none""#), "{first}");
    assert!(
        second.contains(r#""reasoning_effort":"minimal""#),
        "{second}"
    );
}
