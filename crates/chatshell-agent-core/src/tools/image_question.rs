//! Vision-model question answering for image reads.
//!
//! `read` with a `question` argument loads the image, hands it to an
//! [`ImageQuestionResponder`], and returns the answer as text instead of
//! inlining pixels. [`VisionModelResponder`] is the responder every app
//! uses: one call to the user's auxiliary vision model with
//! [`SYSTEM_PROMPT`]. The mobile apps, whose `read` runs in the app, reach
//! it through [`ask_vision_model`]. The answer
//! replaces the image in context (cheaper than raw image tokens) and works
//! even when the conversation's main model cannot accept images at all.

use futures::future::BoxFuture;
use tokio_util::sync::CancellationToken;

use crate::types::{
    AgentRequest, ChatMessage, ChatMessageImage, MessageRole, ProviderConfig, SamplingParameters,
};

/// System prompt for one image question.
pub const SYSTEM_PROMPT: &str = "You analyze images on behalf of a chat assistant. \
Answer the user's question about the image accurately and concisely, in the same language as the \
question. Describe only what is visible; state uncertainty explicitly instead of guessing. \
If the image cannot be interpreted (corrupt, blank, unsupported), say so.";

/// An image loaded by the read tool, ready for a one-shot vision call.
#[derive(Debug, Clone)]
pub struct ImageInput {
    /// Raw image bytes (already size-capped by the read tool).
    pub bytes: Vec<u8>,
    /// MIME type (e.g. `image/png`).
    pub mime_type: String,
}

/// Host-provided one-shot vision-model call.
///
/// Implementations resolve a vision-capable model themselves and return the
/// answer text for the given question. Errors are surfaced to the caller as
/// a failed image question (the read tool adds recovery guidance).
pub trait ImageQuestionResponder: Send + Sync {
    /// Answer `question` about `image`.
    fn answer(
        &self,
        image: ImageInput,
        question: String,
    ) -> BoxFuture<'static, Result<String, String>>;
}

/// Ask `model` of `provider` one `question` about `image`.
pub async fn ask_vision_model(
    provider: &ProviderConfig,
    model: &str,
    image: ImageInput,
    question: &str,
) -> Result<String, String> {
    let base64 = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &image.bytes);
    let request = AgentRequest {
        provider: provider.clone(),
        model: model.to_string(),
        messages: vec![ChatMessage {
            role: MessageRole::User,
            content: question.to_string(),
            reasoning_content: None,
            images: vec![ChatMessageImage {
                base64,
                media_type: image.mime_type,
            }],
            tool_calls: vec![],
            tool_call_id: None,
            tool_result_call_id: None,
        }],
        parameters: SamplingParameters::default(),
    };
    let agent = crate::agent::create_agent(
        &request,
        Some(SYSTEM_PROMPT),
        crate::agent::AgentExtras::default(),
    )
    .await
    .map_err(|e| e.to_string())?;
    let (prompt, history, _) =
        crate::agent::build_messages(&request.messages).map_err(|e| e.to_string())?;
    let options = crate::conversation::TurnOptions::new(1, "image-question");
    let mut ignore = |_event| true;
    let result = crate::conversation::run_turn(
        agent.agent,
        prompt,
        history,
        &CancellationToken::new(),
        &options,
        &mut ignore,
    )
    .await
    .map_err(|e| e.to_string())?;
    let answer = result.content.trim().to_string();
    match (answer.is_empty(), result.interrupted) {
        (true, Some(error)) => Err(error),
        (true, None) => Err("the vision model returned no answer".to_string()),
        (false, interrupted) => {
            // A cut-off answer still says something about the image.
            if let Some(error) = interrupted {
                tracing::warn!("image question: answer cut off: {error}");
            }
            Ok(answer)
        }
    }
}

/// The responder over one resolved vision model.
#[derive(Debug, Clone)]
pub struct VisionModelResponder {
    provider: ProviderConfig,
    model: String,
}

impl VisionModelResponder {
    pub fn new(provider: ProviderConfig, model: String) -> Self {
        Self { provider, model }
    }
}

impl ImageQuestionResponder for VisionModelResponder {
    fn answer(
        &self,
        image: ImageInput,
        question: String,
    ) -> BoxFuture<'static, Result<String, String>> {
        let responder = self.clone();
        Box::pin(async move {
            ask_vision_model(&responder.provider, &responder.model, image, &question).await
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    /// Serve exactly one request with `status`/`body`, capturing the raw
    /// request bytes (headers + body) for assertions.
    async fn serve_one(status: &'static str, body: &'static str) -> (String, Arc<Mutex<Vec<u8>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let sink = captured.clone();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = Vec::new();
            let mut chunk = [0u8; 8192];
            let header_end = loop {
                let n = socket.read(&mut chunk).await.unwrap();
                if n == 0 {
                    break 0;
                }
                request.extend_from_slice(&chunk[..n]);
                if let Some(pos) = find_subsequence(&request, b"\r\n\r\n") {
                    break pos + 4;
                }
            };
            let headers = String::from_utf8_lossy(&request[..header_end]).to_string();
            let content_length: usize = headers
                .lines()
                .filter_map(|l| l.split_once(':'))
                .find(|(k, _)| k.trim().eq_ignore_ascii_case("content-length"))
                .and_then(|(_, v)| v.trim().parse().ok())
                .unwrap_or(0);
            while request.len() < header_end + content_length {
                match socket.read(&mut chunk).await {
                    Ok(0) | Err(_) => break,
                    Ok(n) => request.extend_from_slice(&chunk[..n]),
                }
            }
            *sink.lock().unwrap() = request;
            let response = format!(
                "HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        (format!("http://{address}"), captured)
    }

    fn test_responder(base_url: String) -> VisionModelResponder {
        VisionModelResponder::new(
            ProviderConfig {
                provider_type: "custom_openai".to_string(),
                api_key: Some("test-key".to_string()),
                base_url: Some(base_url),
                api_style: Some("chat_completions".to_string()),
            },
            "vision-x".to_string(),
        )
    }

    #[tokio::test]
    async fn answer_sends_image_and_question_and_returns_the_reply() {
        let sse = concat!(
            "data: {\"id\":\"1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,",
            "\"delta\":{\"role\":\"assistant\",\"content\":\"A bar chart of revenue.\"},",
            "\"finish_reason\":null}]}\n\n",
            "data: [DONE]\n\n"
        );
        let (base_url, captured) = serve_one("200 OK", sse).await;
        let responder = test_responder(base_url);

        let bytes = vec![0x89, b'P', b'N', b'G', 0x01, 0x02, 0x03];
        let answer = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            responder.answer(
                ImageInput {
                    bytes: bytes.clone(),
                    mime_type: "image/png".to_string(),
                },
                "What does the chart show?".to_string(),
            ),
        )
        .await
        .expect("responder must finish")
        .expect("provider call must succeed");

        assert_eq!(answer, "A bar chart of revenue.");

        let request = String::from_utf8(captured.lock().unwrap().clone()).unwrap();
        assert!(
            request.contains("Bearer test-key"),
            "api key must ride the request: {request}"
        );
        assert!(
            request.contains("\"model\":\"vision-x\""),
            "model id must be sent: {request}"
        );
        assert!(
            request.contains("What does the chart show?"),
            "question must be sent: {request}"
        );
        assert!(
            request.contains("You analyze images"),
            "system prompt must be sent: {request}"
        );
        let encoded = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, &bytes);
        assert!(
            request.contains(&format!("data:image/png;base64,{encoded}")),
            "image bytes must be embedded as a data URL: {request}"
        );
    }

    #[tokio::test]
    async fn provider_failure_surfaces_as_an_answer_error() {
        let (base_url, _captured) = serve_one("500 Internal Server Error", "boom").await;
        let responder = test_responder(base_url);

        let result = tokio::time::timeout(
            std::time::Duration::from_secs(30),
            responder.answer(
                ImageInput {
                    bytes: vec![1, 2, 3],
                    mime_type: "image/png".to_string(),
                },
                "q".to_string(),
            ),
        )
        .await
        .expect("responder must finish");

        assert!(
            result.is_err(),
            "HTTP 500 must propagate as an error, got {:?}",
            result
        );
    }
}
