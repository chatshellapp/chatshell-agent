//! Probe: a full shared-loop turn against a raw TCP SSE server.

use std::sync::{Arc, Mutex};

use chatshell_agent_core::conversation::StreamErrors;
use chatshell_agent_core::conversation::TurnEvent;
use chatshell_agent_core::conversation::request::{
    RequestEvent, RequestObserver, TurnRequest, run_request,
};
use chatshell_agent_core::types::{ChatMessage, MessageRole, ProviderConfig, SamplingParameters};
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn streams_against_raw_sse_server() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    std::thread::spawn(move || {
        if let Ok((stream, _)) = listener.accept() {
            let mut stream = stream;
            use std::io::{Read, Write};
            // Read the request first: closing with unread input resets the
            // connection before the client finished sending.
            let mut request = [0u8; 16 * 1024];
            let _ = stream.read(&mut request);
            let mut body = String::new();
            for word in ["Hello", " world"] {
                body.push_str(&format!("data: {{\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{word}\"}},\"finish_reason\":null}}]}}\n\n"));
            }
            body.push_str("data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"model\":\"m\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n");
            body.push_str("data: [DONE]\n\n");
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });

    let request = TurnRequest {
        provider: ProviderConfig {
            provider_type: "custom_openai".into(),
            api_key: Some("k".into()),
            base_url: Some(format!("http://127.0.0.1:{port}/v1")),
            api_style: Some("chat_completions".into()),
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
        parameters: SamplingParameters::default(),
        platform_tools: vec![],
        max_turns: 8,
        stream_errors: StreamErrors::Log,
        ask_user: false,
        web: Default::default(),
        read: None,
    };
    let deltas: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let recorded = deltas.clone();
    let observer: RequestObserver = Arc::new(move |event| {
        if let RequestEvent::Turn(TurnEvent::TextDelta { text }) = event {
            recorded.lock().unwrap().push_str(&text);
        }
    });
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        run_request(request, None, &CancellationToken::new(), observer),
    )
    .await
    .expect("probe timed out")
    .expect("turn succeeds");
    assert_eq!(result.content, "Hello world");
    assert_eq!(*deltas.lock().unwrap(), "Hello world");
}
