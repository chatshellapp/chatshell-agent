use rig::agent::{Agent, AgentBuilder};
use rig::completion::{GenerationOptions, Message, OnUnsupported};
use rig::http_client::{DynHttpClient, ReqwestClient};
use rig::message::{
    AssistantContent, AssistantMessage, CallId, DocumentSourceKind, Image, ImageDetail,
    ImageMediaType, ToolName, UserContent,
};
use rig::operation::Completion;
use rig::providers::anthropic::{AnthropicConfig, Messages};
use rig::providers::ollama::OllamaConfig;
use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::wire::OPENROUTER;
use rig::{DynModel, Model};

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
) -> Result<Model<Messages, DynHttpClient>, AgentError> {
    let wire = AnthropicConfig::new(api_key.to_string())
        .with_base_url(base_url.unwrap_or(kind_default_url(ProviderKind::Anthropic)))
        .completion(model_id)
        .with_prompt_caching();
    Ok(Model::new(wire, http_transport()))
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

/// The completion model a request names, erased, and whether its wire
/// needs tool-result images moved into user content.
pub fn completion_model(
    request: &AgentRequest,
) -> Result<(DynModel<Completion>, bool), AgentError> {
    let model = request.model.as_str();
    match request.provider.kind {
        ProviderKind::OpenAi | ProviderKind::CustomOpenAi => {
            let key = required_key(request, "OpenAI-compatible")?;
            let base_url = request
                .provider
                .base_url
                .as_deref()
                .unwrap_or(kind_default_url(ProviderKind::OpenAi));
            if request.provider.api_style.as_deref() == Some("chat_completions") {
                // Chat Completions API - for OpenAI-compatible providers that
                // do not implement the Responses API (e.g. MiniMax, DeepSeek).
                let model = crate::openai_compat::completion_model(base_url, key, model);
                Ok((model.into(), true))
            } else {
                // Responses API - default for OpenAI and custom_openai,
                // matching desktop's `create_openai_agent`.
                let client = OpenAIConfig::new(key.to_string())
                    .with_base_url(base_url)
                    .connect(http_transport());
                Ok((client.responses(model).into(), false))
            }
        }
        ProviderKind::Anthropic => {
            let key = required_key(request, "Anthropic")?;
            let model = create_anthropic_completion_model(
                key,
                request.provider.base_url.as_deref(),
                model,
            )?;
            Ok((model.into(), false))
        }
        ProviderKind::OpenRouter => {
            let key = required_key(request, "OpenRouter")?;
            let base_url = request
                .provider
                .base_url
                .as_deref()
                .unwrap_or(kind_default_url(ProviderKind::OpenRouter));
            let config =
                OpenAIConfig::with_key(&OPENROUTER, key.to_string()).with_base_url(base_url);
            // Tool results must be text on this wire; images move out.
            Ok((
                Model::new(config.chat(model), http_transport()).into(),
                true,
            ))
        }
        ProviderKind::Ollama => {
            let base_url = request
                .provider
                .base_url
                .as_deref()
                .unwrap_or(kind_default_url(ProviderKind::Ollama));
            let config = OllamaConfig::new().with_base_url(base_url);
            let wire = rig::providers::ollama::Chat::new(config, model);
            // Tool results must be text on this wire; images move out.
            Ok((Model::new(wire, http_transport()).into(), true))
        }
    }
}

pub(crate) fn create_agent(
    request: &AgentRequest,
    system_prompt: Option<&str>,
    extras: AgentExtras,
) -> Result<ProviderAgent, AgentError> {
    let (model, move_images) = completion_model(request)?;
    let parameters = match request.provider.kind {
        ProviderKind::Anthropic => {
            anthropic_sampling_parameters(&request.model, &request.parameters)?
        }
        _ => request.parameters.clone(),
    };
    let mut builder = AgentBuilder::new(model);
    if move_images {
        builder = builder.add_hook(crate::tool_images::ToolResultImagesAsUserContent);
    }
    let agent = build_agent(builder, system_prompt, &parameters, extras)?;
    Ok(ProviderAgent { agent })
}

/// Default base URL for a named provider kind, sourced from the shared
/// provider catalog (single home for URL knowledge).
fn kind_default_url(kind: ProviderKind) -> &'static str {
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

/// The transport every provider model sends through: the shared HTTP
/// client below.
pub fn http_transport() -> DynHttpClient {
    DynHttpClient::new(ReqwestClient::from(create_http_client()))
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

fn build_agent(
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
    // A tool-role message does not carry its tool's name, which rig needs
    // on every result: it is the name of the call the result answers.
    let mut call_names: std::collections::HashMap<String, String> =
        std::collections::HashMap::new();
    for message in messages {
        if message.role == MessageRole::System {
            continue;
        }
        for call in &message.tool_calls {
            call_names.insert(call.id.clone(), call.name.clone());
            if let Some(call_id) = &call.call_id {
                call_names.insert(call_id.clone(), call.name.clone());
            }
        }
        let is_tool = message.role == MessageRole::Tool;
        let rig_message = to_rig_message(message, &call_names);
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

/// The one id a call and the result answering it share: the replay
/// correlator (`call_id`, OpenAI Responses) when the provider issued one,
/// else the call's id.
fn call_identity(id: &str, call_id: Option<&str>) -> CallId {
    CallId::from_wire(call_id.filter(|call_id| !call_id.is_empty()).unwrap_or(id))
}

/// Stand-in for a result whose call is not in the history.
const UNKNOWN_TOOL_NAME: &str = "tool";

fn tool_name(name: &str) -> ToolName {
    ToolName::new(name)
        .or_else(|_| ToolName::new(UNKNOWN_TOOL_NAME))
        .expect("the stand-in name is not empty")
}

fn to_rig_message(
    message: &ChatMessage,
    call_names: &std::collections::HashMap<String, String>,
) -> Message {
    match message.role {
        MessageRole::User | MessageRole::System => {
            let mut contents: Vec<UserContent> = Vec::new();
            contents.push(UserContent::text(message.content.clone()));
            for image in &message.images {
                if let Some(media_type) = mime_to_image_media_type(&image.media_type) {
                    contents.push(UserContent::Image(Image {
                        data: DocumentSourceKind::Base64(image.base64.clone()),
                        media_type: Some(media_type),
                        // MiniMax rejects `"auto"` (error 2013) and accepts
                        // only `low` / `default` / `high`; `High` satisfies
                        // both OpenAI and MiniMax, so every provider gets it.
                        detail: Some(ImageDetail::High),
                        native: None,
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
                let function = rig::message::ToolFunction::new(tool_name(&tc.name), arguments);
                content.push(AssistantContent::ToolCall(rig::message::ToolCall::new(
                    call_identity(&tc.id, tc.call_id.as_deref()),
                    function,
                )));
            }
            if content.is_empty() {
                content.push(AssistantContent::text(message.content.clone()));
            }
            Message::Assistant(AssistantMessage::new(content))
        }
        MessageRole::Tool => {
            let id = message.tool_call_id.clone().unwrap_or_default();
            let call = call_identity(&id, message.tool_result_call_id.as_deref());
            let name = call_names
                .get(&id)
                .or_else(|| {
                    message
                        .tool_result_call_id
                        .as_ref()
                        .and_then(|call_id| call_names.get(call_id))
                })
                .map(String::as_str)
                .unwrap_or(UNKNOWN_TOOL_NAME);
            // Hosts executing tools client-side return images as
            // `data:image/...;base64,` lines (read tool pages, video
            // frames); send those as image blocks, not base64 text.
            let content =
                crate::tool_images::tool_result_content(&message.content).unwrap_or_else(|| {
                    vec![rig::message::ToolResultContent::text(
                        message.content.clone(),
                    )]
                });
            Message::User {
                content: vec![UserContent::tool_result(call, tool_name(name), content)],
            }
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
        let rig_message = to_rig_message(&message, &Default::default());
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
        let Message::User { content } = to_rig_message(&message, &Default::default()) else {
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
        let rig_message = to_rig_message(&message, &Default::default());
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
        let rig_message = to_rig_message(&message, &Default::default());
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
}

#[cfg(test)]
#[path = "agent_wire_tests.rs"]
mod wire_tests;
