use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use chatshell_agent_core::conversation::StreamErrors;
use chatshell_agent_core::conversation::request::{RequestObserver, TurnRequest, run_request};
use chatshell_agent_core::types::{
    ChatMessage, MessageRole, ProviderConfig, ProviderKind, SamplingParameters,
};
use tokio_util::sync::CancellationToken;

#[tokio::test]
async fn probe_401() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let count = Arc::new(AtomicUsize::new(0));
    let c = count.clone();
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        for stream in listener.incoming() {
            let mut stream = stream.unwrap();
            c.fetch_add(1, Ordering::SeqCst);
            let mut buf = [0u8; 65536];
            let _ = stream.read(&mut buf);
            let body = "{\"error\":{\"message\":\"invalid key\"}}";
            let _ = write!(
                stream,
                "HTTP/1.1 401 Unauthorized\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
        }
    });
    let request = TurnRequest {
        provider: ProviderConfig {
            kind: ProviderKind::CustomOpenAi,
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
    };
    let observer: RequestObserver = Arc::new(|e| eprintln!("EVENT {e:?}"));
    let r = tokio::time::timeout(
        std::time::Duration::from_secs(15),
        run_request(request, None, &CancellationToken::new(), observer),
    )
    .await;
    eprintln!("RESULT {r:?} connections={}", count.load(Ordering::SeqCst));
}
