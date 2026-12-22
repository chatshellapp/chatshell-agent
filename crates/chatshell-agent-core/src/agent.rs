use rig::agent::{Agent, AgentBuilder};
use rig::completion::{GenerationOptions, Message, OnUnsupported};
use rig::http_client::{DynHttpClient, ReqwestClient};
use rig::message::{
    DocumentContent, DocumentData, DocumentMediaType, DocumentSourceKind, Image, ImageMediaType,
    UserContent,
};

use crate::types::{
    AgentError, AgentRequest, ChatMessage, ChatMessageDocument, ChatMessageImage, MessageRole,
    SamplingParameters,
};

/// The sampling parameters of an Anthropic request: the caller's, plus a
/// model-sized `max_tokens` (required by the API) and a readable-thinking
/// default when the caller set neither (see [`crate::anthropic_models`]).
pub(crate) fn anthropic_sampling_parameters(
    model_id: &str,
    parameters: &SamplingParameters,
) -> Result<SamplingParameters, AgentError> {
    let additional = parameters
        .additional_params_json
        .as_deref()
        .map(serde_json::from_str::<serde_json::Value>)
        .transpose()
        .map_err(|error| AgentError::InvalidProvider(error.to_string()))?;
    let additional = crate::anthropic_models::with_anthropic_thinking_default(
        model_id,
        parameters.temperature,
        additional,
    );
    Ok(SamplingParameters {
        temperature: parameters.temperature,
        max_tokens: Some(
            parameters
                .max_tokens
                .unwrap_or_else(|| crate::anthropic_models::anthropic_default_max_tokens(model_id)),
        ),
        additional_params_json: additional.map(|value| value.to_string()),
        reasoning_level: None,
    })
}

/// A provider agent built from a request.
pub(crate) struct ProviderAgent {
    pub(crate) agent: Agent,
}

/// Tools and hooks attached to a provider agent beyond its model settings.
#[derive(Default)]
pub struct AgentExtras {
    /// Server-side tools rig executes inside the multi-turn loop.
    pub tools: Vec<rig::tool::DynamicTool>,
    /// Per-tool progress reporting.
    pub progress: Option<crate::conversation::progress::ToolProgressHook>,
    /// Approval gate; intercepts every tool call before it runs.
    pub gate: Option<std::sync::Arc<crate::gate::PermissionGate>>,
}

pub(crate) async fn create_agent(
    request: &AgentRequest,
    system_prompt: Option<&str>,
    extras: AgentExtras,
) -> Result<ProviderAgent, AgentError> {
    let provider =
        crate::provider_model::completion_model(&request.provider, &request.model).await?;
    let parameters = provider.parameters(
        &request.model,
        &request.parameters,
        !extras.tools.is_empty(),
    )?;
    let agent = build_agent(provider.agent_builder(), system_prompt, &parameters, extras)?;
    Ok(ProviderAgent { agent })
}

/// The URL OpenRouter files ChatShell's usage under. Changing it starts a
/// new, empty listing on openrouter.ai/apps.
const APP_URL: &str = "https://chatshell.app";
/// The app name shown on OpenRouter and other gateways.
const APP_TITLE: &str = "ChatShell";
/// OpenRouter app categories, comma-separated.
const OPENROUTER_CATEGORIES: &str = "personal-agent,general-chat";

/// Which app attribution headers a provider's requests carry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attribution {
    /// OpenRouter: `HTTP-Referer`, `X-OpenRouter-Title` and
    /// `X-OpenRouter-Categories`.
    OpenRouter,
    /// Every other provider: `HTTP-Referer` and `X-Title`.
    Default,
}

impl Attribution {
    /// The attribution for a `providers.provider_type`.
    pub fn for_provider_type(provider_type: &str) -> Self {
        if provider_type == "openrouter" {
            Self::OpenRouter
        } else {
            Self::Default
        }
    }

    /// The attribution headers, as name and value.
    pub fn headers(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::OpenRouter => &[
                ("HTTP-Referer", APP_URL),
                ("X-OpenRouter-Title", APP_TITLE),
                ("X-OpenRouter-Categories", OPENROUTER_CATEGORIES),
            ],
            Self::Default => &[("HTTP-Referer", APP_URL), ("X-Title", APP_TITLE)],
        }
    }
}

/// Create the shared HTTP client for provider requests, with the default
/// attribution headers. See [`create_http_client_for`].
pub fn create_http_client() -> reqwest::Client {
    create_http_client_for(Attribution::Default)
}

/// Create an HTTP client for provider requests.
///
/// Carries the app attribution headers of `attribution` and an explicit
/// `Content-Type` - rig's streaming path does not set one on its own, and
/// without it providers like Anthropic reject the request with "unsupported
/// content type". Re-exported for desktop so both clients send identical
/// header sets.
pub fn create_http_client_for(attribution: Attribution) -> reqwest::Client {
    let mut headers = reqwest::header::HeaderMap::new();
    for &(name, value) in attribution.headers() {
        headers.insert(name, reqwest::header::HeaderValue::from_static(value));
    }
    headers.insert(
        reqwest::header::CONTENT_TYPE,
        reqwest::header::HeaderValue::from_static("application/json"),
    );
    reqwest::Client::builder()
        .user_agent("ChatShell/0.1")
        .default_headers(headers)
        .build()
        .unwrap_or_default()
}

/// The transport provider requests send through, with the default
/// attribution headers.
pub fn http_transport() -> DynHttpClient {
    http_transport_for(Attribution::Default)
}

/// The transport a provider's model sends through, carrying `attribution`.
pub fn http_transport_for(attribution: Attribution) -> DynHttpClient {
    DynHttpClient::new(ReqwestClient::from(create_http_client_for(attribution)))
}

/// The typed generation options for a request whose raw provider
/// parameters are `additional`. Set before any sampling setting: rig's
/// `options` replaces them all.
///
/// - rig 0.47 refuses an option a model's catalog entry rejects; the
///   request keeps going without it instead, as before the upgrade.
/// - A request that turns thinking off (`"thinking": {"type": "disabled"}`)
///   says so in the typed reasoning too. rig checks sampling against that,
///   and would otherwise take a model that reasons by default as reasoning
///   and drop the temperature.
pub fn generation_options(additional: Option<&serde_json::Value>) -> GenerationOptions {
    let options = GenerationOptions::default().on_unsupported(OnUnsupported::Ignore);
    let thinking_off = additional
        .and_then(|params| params.pointer("/thinking/type"))
        .and_then(serde_json::Value::as_str)
        == Some("disabled");
    if thinking_off {
        options.reasoning(rig::completion::Reasoning::Off)
    } else {
        options
    }
}

/// Finish a provider agent: generation options, the system prompt, the
/// sampling settings, the gate and progress hooks, and the tools. Shared by
/// core's turns and desktop's agent builder.
pub fn build_agent(
    mut builder: AgentBuilder,
    system_prompt: Option<&str>,
    parameters: &SamplingParameters,
    extras: AgentExtras,
) -> Result<Agent, AgentError> {
    let additional = parameters
        .additional_params_json
        .as_deref()
        .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok());
    builder = builder.options(generation_options(additional.as_ref()));
    // A finish reason outside rig's vocabulary (a compatible server's own
    // value) ends the call as a stop, as before rig 0.47, which fails the
    // turn on one by default. A filtered reply still fails.
    builder = builder.accept_unknown_finish_reasons(true);
    if let Some(prompt) = system_prompt {
        builder = builder.preamble(prompt);
    }
    if let Some(temperature) = parameters.temperature {
        builder = builder.temperature(temperature);
    }
    if let Some(max_tokens) = parameters.max_tokens {
        builder = builder.max_tokens(max_tokens);
    }
    if let Some(json) = parameters.additional_params_json.as_deref() {
        let value = serde_json::from_str(json)
            .map_err(|error| AgentError::InvalidProvider(error.to_string()))?;
        builder = builder.additional_params(value);
    }
    // The gate's hook goes first, as on desktop: a skipped call never
    // reports progress as running.
    if let Some(gate) = extras.gate {
        builder = builder.add_hook(crate::gate::PermissionHook::new(gate));
    }
    if let Some(progress) = extras.progress {
        builder = builder.add_hook(progress);
    }
    if extras.tools.is_empty() {
        Ok(builder.build())
    } else {
        Ok(builder.dynamic_tools(extras.tools).build())
    }
}

pub(crate) fn build_messages(
    messages: &[ChatMessage],
) -> Result<(Message, Vec<Message>, Option<String>), AgentError> {
    let system_prompt = messages
        .iter()
        .find(|message| message.role == MessageRole::System)
        .map(|message| message.content.clone());

    let mut replay = crate::replay::Replay::new();
    for message in messages {
        match message.role {
            MessageRole::System => {}
            MessageRole::User => replay.push(user_message(message)),
            MessageRole::Assistant => {
                let calls: Vec<_> = message
                    .tool_calls
                    .iter()
                    .map(|tc| crate::replay::ReplayedCall {
                        id: &tc.id,
                        call_id: tc.call_id.as_deref(),
                        name: &tc.name,
                        arguments_json: &tc.arguments_json,
                    })
                    .collect();
                replay.assistant(
                    &message.content,
                    message.reasoning_content.as_deref(),
                    &calls,
                );
            }
            MessageRole::Tool => replay.tool_result(
                message.tool_call_id.as_deref().unwrap_or_default(),
                message.tool_result_call_id.as_deref(),
                &message.content,
            ),
        }
    }
    let mut converted = replay.finish();

    // The last message is the prompt; everything before it becomes history.
    // This supports both the normal path (last message is the user's input)
    // and the client-side tool path (last message holds the tool results).
    let prompt = converted.pop().ok_or(AgentError::MissingUserMessage)?;
    Ok((prompt, converted, system_prompt))
}

/// A user message with its images.
fn user_message(message: &ChatMessage) -> Message {
    Message::User {
        content: user_content(&message.content, &message.images, &[]),
    }
}

/// A user turn's content for every host: the text, then each attached
/// document as text, then the images. Images of a type no provider takes
/// are left out rather than failing the request.
pub fn user_content(
    text: &str,
    images: &[ChatMessageImage],
    documents: &[ChatMessageDocument],
) -> Vec<UserContent> {
    let mut contents: Vec<UserContent> = Vec::new();
    contents.push(UserContent::text(text));
    for document in documents {
        contents.push(UserContent::Document(DocumentContent {
            data: DocumentData::Text(format!(
                "<document>\n<filename>{}</filename>\n<content>\n{}\n</content>\n</document>",
                document.name, document.content
            )),
            media_type: Some(document_media_type(&document.media_type)),
            additional_params: None,
        }));
    }
    for image in images {
        if let Some(media_type) = mime_to_image_media_type(&image.media_type) {
            contents.push(UserContent::Image(Image {
                data: DocumentSourceKind::Base64(image.base64.clone()),
                media_type: Some(media_type),
                // The wire's default (`auto` on OpenAI-style wires); a
                // provider that rejects it gets its level from
                // `image_detail::ImageDetailHook`.
                detail: None,
                native: None,
            }));
        }
    }
    contents
}

/// The media type a text document is sent as. Documents carry text, so a
/// PDF (its extracted text) and unknown types go as plain text: rig's Chat
/// Completions adapter rejects a `String` source declared as PDF ("PDF
/// documents must be base64-encoded"), and text-only providers drop it.
fn document_media_type(mime: &str) -> DocumentMediaType {
    match mime.to_ascii_lowercase().as_str() {
        "text/markdown" => DocumentMediaType::MARKDOWN,
        "text/html" => DocumentMediaType::HTML,
        "text/css" => DocumentMediaType::CSS,
        "text/csv" => DocumentMediaType::CSV,
        "application/xml" | "text/xml" => DocumentMediaType::XML,
        "text/javascript" | "application/javascript" => DocumentMediaType::Javascript,
        "text/x-python" => DocumentMediaType::Python,
        _ => DocumentMediaType::TXT,
    }
}

/// Convert a MIME string (e.g. `image/png`) to rig's `ImageMediaType`.
/// Returns `None` for unsupported types so unknown formats are skipped
/// rather than aborting the whole request.
fn mime_to_image_media_type(mime: &str) -> Option<ImageMediaType> {
    match mime.to_ascii_lowercase().as_str() {
        "image/jpeg" | "image/jpg" => Some(ImageMediaType::JPEG),
        "image/png" => Some(ImageMediaType::PNG),
        "image/gif" => Some(ImageMediaType::GIF),
        "image/webp" => Some(ImageMediaType::WEBP),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ProviderConfig;
    use rig::message::AssistantContent;

    /// The header lines of one request `client` sends, lowercased.
    async fn sent_headers(client: reqwest::Client) -> Vec<String> {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/models", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut received = Vec::new();
            let mut buffer = [0u8; 4096];
            while !received.windows(4).any(|window| window == b"\r\n\r\n") {
                let read = socket.read(&mut buffer).await.unwrap();
                if read == 0 {
                    break;
                }
                received.extend_from_slice(&buffer[..read]);
            }
            socket
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n")
                .await
                .unwrap();
            String::from_utf8_lossy(&received).to_lowercase()
        });
        client.get(url).send().await.unwrap();
        let request = server.await.unwrap();
        request.lines().skip(1).map(str::to_owned).collect()
    }

    #[tokio::test]
    async fn openrouter_requests_carry_openrouter_attribution() {
        let attribution = Attribution::for_provider_type("openrouter");
        assert_eq!(attribution, Attribution::OpenRouter);
        let headers = sent_headers(create_http_client_for(attribution)).await;
        assert!(headers.contains(&"http-referer: https://chatshell.app".to_owned()));
        assert!(headers.contains(&"x-openrouter-title: chatshell".to_owned()));
        assert!(
            headers.contains(&"x-openrouter-categories: personal-agent,general-chat".to_owned())
        );
        assert!(headers.contains(&"content-type: application/json".to_owned()));
        assert!(!headers.iter().any(|line| line.starts_with("x-title:")));
    }

    #[tokio::test]
    async fn other_providers_keep_referer_and_title() {
        for provider_type in ["openai", "anthropic", "ollama", "custom_openai"] {
            assert_eq!(
                Attribution::for_provider_type(provider_type),
                Attribution::Default
            );
        }
        let headers = sent_headers(create_http_client()).await;
        assert!(headers.contains(&"http-referer: https://chatshell.app".to_owned()));
        assert!(headers.contains(&"x-title: chatshell".to_owned()));
        assert!(headers.contains(&"content-type: application/json".to_owned()));
        assert!(!headers.iter().any(|line| line.starts_with("x-openrouter-")));
    }

    /// One message as the replayed prompt.
    fn convert(message: &ChatMessage) -> Message {
        build_messages(std::slice::from_ref(message)).unwrap().0
    }

    #[test]
    fn selects_last_user_message_as_prompt() {
        let messages = vec![
            ChatMessage {
                role: MessageRole::System,
                content: "Be concise".into(),
                reasoning_content: None,
                images: vec![],
                tool_calls: vec![],
                tool_call_id: None,
                tool_result_call_id: None,
            },
            ChatMessage {
                role: MessageRole::User,
                content: "First".into(),
                reasoning_content: None,
                images: vec![],
                tool_calls: vec![],
                tool_call_id: None,
                tool_result_call_id: None,
            },
            ChatMessage {
                role: MessageRole::Assistant,
                content: "Reply".into(),
                reasoning_content: None,
                images: vec![],
                tool_calls: vec![],
                tool_call_id: None,
                tool_result_call_id: None,
            },
            ChatMessage {
                role: MessageRole::User,
                content: "Second".into(),
                reasoning_content: None,
                images: vec![],
                tool_calls: vec![],
                tool_call_id: None,
                tool_result_call_id: None,
            },
        ];

        let (_, history, system) = build_messages(&messages).unwrap();
        assert_eq!(history.len(), 2);
        assert_eq!(system.as_deref(), Some("Be concise"));
    }

    fn request(provider: ProviderConfig, model: &str) -> AgentRequest {
        AgentRequest {
            provider,
            model: model.into(),
            messages: vec![],
            parameters: SamplingParameters::default(),
        }
    }

    #[tokio::test]
    async fn rejects_missing_api_key() {
        let error = create_agent(
            &request(ProviderConfig::new("openai", None), "gpt-4o"),
            None,
            AgentExtras::default(),
        )
        .await
        .err()
        .unwrap();
        assert_eq!(error, AgentError::MissingApiKey("OpenAI"));
    }

    #[tokio::test]
    async fn builds_every_api_style_offline() {
        let mut provider = ProviderConfig::new("custom_openai", Some("sk-test".into()));
        provider.base_url = Some("https://api.deepseek.com".into());
        assert!(
            create_agent(
                &request(provider.clone(), "m"),
                None,
                AgentExtras::default()
            )
            .await
            .is_ok()
        );
        provider.api_style = Some("chat_completions".into());
        assert!(
            create_agent(&request(provider, "m"), None, AgentExtras::default())
                .await
                .is_ok()
        );
    }

    #[test]
    fn converts_tool_result_message_to_user() {
        let message = ChatMessage {
            role: MessageRole::Tool,
            content: "result text".into(),
            reasoning_content: None,
            images: vec![],
            tool_calls: vec![],
            tool_call_id: Some("call_1".into()),
            tool_result_call_id: Some("call_1".into()),
        };
        let rig_message = convert(&message);
        assert!(
            matches!(rig_message, Message::User { .. }),
            "tool result should map to a User message"
        );
    }

    #[test]
    fn tool_result_image_lines_become_image_blocks() {
        let message = ChatMessage {
            role: MessageRole::Tool,
            content: "Page 1\ndata:image/png;base64,iVBORw0KGgo=".into(),
            reasoning_content: None,
            images: vec![],
            tool_calls: vec![],
            tool_call_id: Some("call_1".into()),
            tool_result_call_id: Some("call_1".into()),
        };
        let Message::User { content } = convert(&message) else {
            panic!("tool result should map to a User message");
        };
        let Some(UserContent::ToolResult(result)) = content.first() else {
            panic!("expected a tool result");
        };
        let blocks: Vec<_> = result.content.iter().collect();
        assert_eq!(blocks.len(), 2, "text plus one image block");
        assert!(matches!(
            blocks[1],
            rig::message::ToolResultContent::Image(_)
        ));
    }

    #[test]
    fn converts_assistant_tool_calls_with_call_id() {
        let message = ChatMessage {
            role: MessageRole::Assistant,
            content: String::new(),
            reasoning_content: None,
            images: vec![],
            tool_calls: vec![crate::types::ChatToolCall {
                id: "fc_123".into(),
                call_id: Some("call_abc".into()),
                name: "web_search".into(),
                arguments_json: r#"{"query":"rust"}"#.into(),
            }],
            tool_call_id: None,
            tool_result_call_id: None,
        };
        let rig_message = convert(&message);
        match rig_message {
            Message::Assistant(assistant) => {
                let content = &assistant.content;
                let tool_call = content.iter().find_map(|item| match item {
                    AssistantContent::ToolCall(tool_call) => Some(tool_call),
                    _ => None,
                });
                let tool_call = tool_call.expect("expected tool call content");
                // The provider call id is the call's single identity.
                assert_eq!(tool_call.id.wire(), "call_abc");
            }
            _ => panic!("expected Assistant message"),
        }
    }

    #[test]
    fn converts_assistant_message_with_tool_calls() {
        let message = ChatMessage {
            role: MessageRole::Assistant,
            content: String::new(),
            reasoning_content: None,
            images: vec![],
            tool_calls: vec![crate::types::ChatToolCall {
                id: "call_1".into(),
                call_id: None,
                name: "web_search".into(),
                arguments_json: r#"{"query":"rust"}"#.into(),
            }],
            tool_call_id: None,
            tool_result_call_id: None,
        };
        let rig_message = convert(&message);
        match rig_message {
            Message::Assistant(assistant) => {
                let content = &assistant.content;
                let has_tool_call = content
                    .iter()
                    .any(|c| matches!(c, AssistantContent::ToolCall(_)));
                assert!(
                    has_tool_call,
                    "assistant tool-call message should carry the tool call"
                );
            }
            _ => panic!("expected Assistant message"),
        }
    }

    #[test]
    fn image_media_types_ignore_case_and_skip_unsupported_formats() {
        assert_eq!(
            mime_to_image_media_type("image/jpeg"),
            Some(ImageMediaType::JPEG)
        );
        assert_eq!(
            mime_to_image_media_type("image/jpg"),
            Some(ImageMediaType::JPEG)
        );
        assert_eq!(
            mime_to_image_media_type("IMAGE/JPEG"),
            Some(ImageMediaType::JPEG)
        );
        assert_eq!(
            mime_to_image_media_type("Image/Png"),
            Some(ImageMediaType::PNG)
        );
        assert_eq!(
            mime_to_image_media_type("image/gif"),
            Some(ImageMediaType::GIF)
        );
        assert_eq!(
            mime_to_image_media_type("image/webp"),
            Some(ImageMediaType::WEBP)
        );
        assert_eq!(mime_to_image_media_type("image/bmp"), None);
        assert_eq!(mime_to_image_media_type("application/pdf"), None);
    }

    #[test]
    fn document_media_types_map_text_formats_and_default_to_plain_text() {
        for (mime, expected) in [
            ("text/markdown", DocumentMediaType::MARKDOWN),
            ("TEXT/HTML", DocumentMediaType::HTML),
            ("text/css", DocumentMediaType::CSS),
            ("text/csv", DocumentMediaType::CSV),
            ("application/xml", DocumentMediaType::XML),
            ("text/xml", DocumentMediaType::XML),
            ("text/javascript", DocumentMediaType::Javascript),
            ("application/javascript", DocumentMediaType::Javascript),
            ("text/x-python", DocumentMediaType::Python),
            ("text/plain", DocumentMediaType::TXT),
            // A PDF's extracted text goes as plain text (rig rejects a
            // string source declared as PDF), as do unknown types.
            ("application/pdf", DocumentMediaType::TXT),
            ("application/x-unknown", DocumentMediaType::TXT),
        ] {
            assert_eq!(document_media_type(mime), expected, "{mime}");
        }
    }
}

#[cfg(test)]
#[path = "agent_wire_tests.rs"]
mod wire_tests;
