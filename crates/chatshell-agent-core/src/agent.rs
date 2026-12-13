use rig::agent::{Agent, AgentBuilder, ModelHandle};
use rig::client::{CompletionClient, Nothing};
use rig::completion::{CompletionModel, Message};
use rig::message::{
    AssistantContent, DocumentSourceKind, Image, ImageDetail, ImageMediaType, UserContent,
};
use rig::providers::{anthropic, ollama, openai, openrouter};

use crate::types::{
    AgentError, AgentRequest, ChatMessage, MessageRole, ProviderKind, SamplingParameters,
};

/// Create an Anthropic completion model with prompt caching enabled.
///
/// The single construction site shared by core's turn requests and
/// desktop's `create_anthropic_agent`: same HTTP client (attribution +
/// explicit Content-Type headers), same default base URL from the provider
/// catalog, same `with_prompt_caching()` wiring.
pub fn create_anthropic_completion_model(
    api_key: &str,
    base_url: Option<&str>,
    model_id: &str,
) -> Result<anthropic::completion::CompletionModel, AgentError> {
    let http_client = create_http_client();
    let client = anthropic::Client::<reqwest::Client>::builder()
        .api_key(api_key)
        .base_url(base_url.unwrap_or(kind_default_url(crate::types::ProviderKind::Anthropic)))
        .http_client(http_client)
        .build()
        .map_err(provider_error)?;
    Ok(client.completion_model(model_id).with_prompt_caching())
}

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
    })
}

/// A provider agent built from a request.
pub(crate) struct ProviderAgent {
    pub(crate) agent: Agent,
}

/// Tools and hooks attached to a provider agent beyond its model settings.
#[derive(Default)]
pub(crate) struct AgentExtras {
    /// Server-side tools rig executes inside the multi-turn loop.
    pub tools: Vec<rig::tool::DynamicTool>,
    /// Per-tool progress reporting.
    pub progress: Option<crate::conversation::progress::ToolProgressHook>,
    /// Approval gate; intercepts every tool call before it runs.
    pub gate: Option<std::sync::Arc<crate::gate::PermissionGate>>,
}

pub(crate) fn create_agent(
    request: &AgentRequest,
    system_prompt: Option<&str>,
    extras: AgentExtras,
) -> Result<ProviderAgent, AgentError> {
    let http_client = create_http_client();
    let model = request.model.as_str();
    let parameters = &request.parameters;
    let kind = request.provider.kind;

    match kind {
        ProviderKind::OpenAi | ProviderKind::CustomOpenAi => {
            let key = required_key(request, "OpenAI-compatible")?;
            let base_url = request
                .provider
                .base_url
                .as_deref()
                .unwrap_or(kind_default_url(crate::types::ProviderKind::OpenAi));
            if request.provider.api_style.as_deref() == Some("chat_completions") {
                // Chat Completions API - for OpenAI-compatible providers that
                // do not implement the Responses API (e.g. MiniMax, DeepSeek).
                let client = crate::openai_compat::client(base_url, key, http_client)
                    .map_err(provider_error)?;
                let model = crate::openai_compat::CompletionModel::new(client, model);
                build_provider_agent(model, system_prompt, parameters, extras)
            } else {
                // Responses API - default for OpenAI and custom_openai,
                // matching desktop's `create_openai_agent`.
                let client = openai::Client::<reqwest::Client>::builder()
                    .api_key(key)
                    .base_url(base_url)
                    .http_client(http_client)
                    .build()
                    .map_err(provider_error)?;
                let model = client.completion_model(model);
                build_provider_agent(model, system_prompt, parameters, extras)
            }
        }
        ProviderKind::Anthropic => {
            let key = required_key(request, "Anthropic")?;
            let model = create_anthropic_completion_model(
                key,
                request.provider.base_url.as_deref(),
                model,
            )?;
            let anthropic_parameters = anthropic_sampling_parameters(&request.model, parameters)?;
            build_provider_agent(model, system_prompt, &anthropic_parameters, extras)
        }
        ProviderKind::OpenRouter => {
            let key = required_key(request, "OpenRouter")?;
            let base_url = request
                .provider
                .base_url
                .as_deref()
                .unwrap_or(kind_default_url(crate::types::ProviderKind::OpenRouter));
            let client = openrouter::Client::<reqwest::Client>::builder()
                .api_key(key)
                .base_url(base_url)
                .http_client(http_client)
                .build()
                .map_err(provider_error)?;
            // Tool results must be text on this wire; images move out.
            let model = crate::tool_images::ToolResultImagesAsUserContent::new(
                client.completion_model(model),
            );
            build_provider_agent(model, system_prompt, parameters, extras)
        }
        ProviderKind::Ollama => {
            let base_url = request
                .provider
                .base_url
                .as_deref()
                .unwrap_or(kind_default_url(crate::types::ProviderKind::Ollama));
            let client = ollama::Client::<reqwest::Client>::builder()
                .api_key(Nothing)
                .base_url(base_url)
                .http_client(http_client)
                .build()
                .map_err(provider_error)?;
            // Tool results must be text on this wire; images move out.
            let model = crate::tool_images::ToolResultImagesAsUserContent::new(
                client.completion_model(model),
            );
            build_provider_agent(model, system_prompt, parameters, extras)
        }
    }
}

/// Erase a concrete model into an [`Agent`], applying the shared sampling
/// parameters and the extras.
fn build_provider_agent<M>(
    model: M,
    system_prompt: Option<&str>,
    parameters: &SamplingParameters,
    extras: AgentExtras,
) -> Result<ProviderAgent, AgentError>
where
    M: CompletionModel + 'static,
{
    let agent = build_agent(
        AgentBuilder::new(ModelHandle::new(model)),
        system_prompt,
        parameters,
        extras,
    )?;
    Ok(ProviderAgent { agent })
}

/// Default base URL for a named provider kind, sourced from the shared
/// provider catalog (single home for URL knowledge).
fn kind_default_url(kind: crate::types::ProviderKind) -> &'static str {
    crate::provider_catalog::default_base_url_for_kind(kind).expect("named kind has default url")
}

/// Create the shared HTTP client for provider requests.
///
/// Carries app attribution headers (OpenRouter attribution) and an explicit
/// `Content-Type` - rig's streaming path does not set one on its own, and
/// without it providers like Anthropic reject the request with "unsupported
/// content type". Re-exported for desktop so both clients send identical
/// header sets.
pub fn create_http_client() -> reqwest::Client {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        "HTTP-Referer",
        reqwest::header::HeaderValue::from_static("https://chatshell.app"),
    );
    headers.insert(
        "X-Title",
        reqwest::header::HeaderValue::from_static("ChatShell"),
    );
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

fn required_key<'a>(
    request: &'a AgentRequest,
    provider_name: &'static str,
) -> Result<&'a str, AgentError> {
    request
        .provider
        .api_key
        .as_deref()
        .filter(|key| !key.is_empty())
        .ok_or(AgentError::MissingApiKey(provider_name))
}

fn build_agent(
    mut builder: AgentBuilder,
    system_prompt: Option<&str>,
    parameters: &SamplingParameters,
    extras: AgentExtras,
) -> Result<Agent, AgentError> {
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

    // Consecutive tool-role messages answer one assistant turn, so they merge
    // into a single rig message holding every tool result - the shape rig's
    // own multi-turn loop produces. Kept apart, each result converts on its
    // own, and anything a wire moves out of a result (tool-result images
    // become user content on Chat Completions) lands between the results:
    // strict endpoints (MiniMax, DeepSeek) reject an assistant `tool_calls`
    // message not followed by all of its tool messages.
    let mut converted: Vec<Message> = Vec::new();
    let mut previous_was_tool = false;
    for message in messages {
        if message.role == MessageRole::System {
            continue;
        }
        let is_tool = message.role == MessageRole::Tool;
        let rig_message = to_rig_message(message);
        match (
            previous_was_tool && is_tool,
            converted.last_mut(),
            rig_message,
        ) {
            (true, Some(Message::User { content: group }), Message::User { content }) => {
                group.extend(content);
            }
            (_, _, rig_message) => converted.push(rig_message),
        }
        previous_was_tool = is_tool;
    }

    // The last message is the prompt; everything before it becomes history.
    // This supports both the normal path (last message is the user's input)
    // and the client-side tool path (last message holds the tool results).
    let prompt = converted.pop().ok_or(AgentError::MissingUserMessage)?;
    Ok((prompt, converted, system_prompt))
}

fn to_rig_message(message: &ChatMessage) -> Message {
    match message.role {
        MessageRole::User | MessageRole::System => {
            let mut contents: Vec<UserContent> = Vec::new();
            contents.push(UserContent::text(message.content.clone()));
            for image in &message.images {
                if let Some(media_type) = mime_to_image_media_type(&image.media_type) {
                    contents.push(UserContent::Image(Image {
                        data: DocumentSourceKind::Base64(image.base64.clone()),
                        media_type: Some(media_type),
                        // OpenAI-compatible path (rig) requires `detail` to be
                        // `Some` for base64 images; MiniMax additionally
                        // rejects `"auto"` (error 2013) and accepts only
                        // `low` / `default` / `high`. `High` is the only
                        // value in rig's `ImageDetail` enum that satisfies both
                        // OpenAI and MiniMax, so we use it for all providers.
                        detail: Some(ImageDetail::High),
                        additional_params: None,
                    }));
                }
            }
            Message::User { content: contents }
        }
        MessageRole::Assistant => {
            let mut content = Vec::new();
            if let Some(reasoning) = message.reasoning_content.as_deref()
                && !reasoning.is_empty()
            {
                content.push(AssistantContent::reasoning(reasoning));
            }
            if !message.content.is_empty() {
                content.push(AssistantContent::text(message.content.clone()));
            }
            for tc in &message.tool_calls {
                let arguments = serde_json::from_str(&tc.arguments_json)
                    .unwrap_or_else(|_| serde_json::Value::Object(Default::default()));
                let function = rig::message::ToolFunction::new(tc.name.clone(), arguments);
                let rig_tool_call = match &tc.call_id {
                    // Dual-identifier boundary (OpenAI Responses): `id` is the
                    // output-item handle, `call_id` the replay correlator.
                    Some(call_id) => rig::message::ToolCall::from_dual_wire(
                        tc.id.clone(),
                        call_id.clone(),
                        function,
                    ),
                    None => rig::message::ToolCall::from_wire(tc.id.clone(), function),
                };
                content.push(AssistantContent::ToolCall(rig_tool_call));
            }
            if content.is_empty() {
                content.push(AssistantContent::text(message.content.clone()));
            }
            Message::Assistant { id: None, content }
        }
        MessageRole::Tool => {
            let id = message.tool_call_id.clone().unwrap_or_default();
            let call_id = message
                .tool_result_call_id
                .clone()
                .or_else(|| message.tool_call_id.clone());
            // Hosts executing tools client-side return images as
            // `data:image/...;base64,` lines (read tool pages, video
            // frames); send those as image blocks, not base64 text.
            let text =
                crate::tool_images::tool_result_content(&message.content).unwrap_or_else(|| {
                    vec![rig::message::ToolResultContent::text(
                        message.content.clone(),
                    )]
                });
            let content = match call_id {
                Some(call_id) if !call_id.is_empty() && !id.is_empty() => {
                    vec![UserContent::tool_result_with_call_id(
                        id, call_id,
                        // The tool name is not carried on Tool-role messages;
                        // wires that key replay on the name (Gemini) are not
                        // routed through this path.
                        "", text,
                    )]
                }
                _ => vec![UserContent::tool_result(id, "", text)],
            };
            Message::User { content }
        }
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

fn provider_error(error: impl std::fmt::Display) -> AgentError {
    AgentError::Provider(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ProviderConfig;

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

    #[test]
    fn rejects_missing_api_key() {
        let request = AgentRequest {
            provider: ProviderConfig {
                kind: ProviderKind::OpenAi,
                api_key: None,
                base_url: None,
                api_style: None,
            },
            model: "test".into(),
            messages: vec![],
            parameters: SamplingParameters::default(),
        };
        assert_eq!(
            required_key(&request, "OpenAI-compatible"),
            Err(AgentError::MissingApiKey("OpenAI-compatible"))
        );
    }

    #[tokio::test]
    async fn routes_openai_to_responses_by_default() {
        let request = AgentRequest {
            provider: ProviderConfig {
                kind: ProviderKind::OpenAi,
                api_key: Some("sk-test".into()),
                base_url: None,
                api_style: None,
            },
            model: "gpt-4o".into(),
            messages: vec![],
            parameters: SamplingParameters::default(),
        };
        // The Responses route builds without a network call.
        assert!(create_agent(&request, None, AgentExtras::default()).is_ok());
    }

    #[tokio::test]
    async fn routes_chat_completions_style_to_compat_model() {
        let request = AgentRequest {
            provider: ProviderConfig {
                kind: ProviderKind::CustomOpenAi,
                api_key: Some("sk-test".into()),
                base_url: Some("https://api.deepseek.com".into()),
                api_style: Some("chat_completions".into()),
            },
            model: "deepseek-chat".into(),
            messages: vec![],
            parameters: SamplingParameters::default(),
        };
        // The Chat Completions route builds the compat model.
        assert!(create_agent(&request, None, AgentExtras::default()).is_ok());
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
        let rig_message = to_rig_message(&message);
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
        let Message::User { content } = to_rig_message(&message) else {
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
        let rig_message = to_rig_message(&message);
        match rig_message {
            Message::Assistant { content, .. } => {
                let tool_call = content.iter().find_map(|item| match item {
                    AssistantContent::ToolCall(tool_call) => Some(tool_call),
                    _ => None,
                });
                let tool_call = tool_call.expect("expected tool call content");
                let provider = tool_call
                    .provider
                    .as_ref()
                    .expect("expected provider-issued ids");
                assert_eq!(provider.item_id.clone(), Some("fc_123".into()));
                assert_eq!(provider.call_id.to_string(), "call_abc");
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
        let rig_message = to_rig_message(&message);
        match rig_message {
            Message::Assistant { content, .. } => {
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
}
