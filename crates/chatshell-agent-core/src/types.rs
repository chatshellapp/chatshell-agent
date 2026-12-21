use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConfig {
    /// The stored provider type (`providers.provider_type`), resolved
    /// through [`crate::provider_catalog`].
    pub provider_type: String,
    pub api_key: Option<String>,
    /// The endpoint; `None` or empty uses the provider's default.
    pub base_url: Option<String>,
    /// The OpenAI API surface for providers whose user picks it (`openai`,
    /// `custom_openai`): `"chat_completions"` or `"responses"`. `None`
    /// uses the provider's default. Ignored by other providers.
    pub api_style: Option<String>,
}

impl ProviderConfig {
    /// A config for `provider_type` with only its key set.
    pub fn new(provider_type: impl Into<String>, api_key: Option<String>) -> Self {
        Self {
            provider_type: provider_type.into(),
            api_key,
            base_url: None,
            api_style: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

/// Base64-encoded image attached to a user message. Mirrors desktop `ImageData`:
/// `base64` contains raw base64 data (no `data:` URL prefix), `media_type` is a
/// MIME string such as `image/png`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatMessageImage {
    pub base64: String,
    pub media_type: String,
}

/// A text document attached to a user message (a file's text, or a PDF's
/// extracted text).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatMessageDocument {
    pub name: String,
    pub content: String,
    pub media_type: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ChatToolCall {
    pub id: String,
    /// OpenAI Responses API call identifier. Required when replaying tool calls
    /// back to the Responses API after client-side execution.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub call_id: Option<String>,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: MessageRole,
    pub content: String,
    pub reasoning_content: Option<String>,
    /// Optional images on user messages. Ignored for assistant/system messages.
    #[serde(default)]
    pub images: Vec<ChatMessageImage>,
    /// Tool calls emitted by the assistant. Set on assistant messages that
    /// request tool execution. Empty for non-tool-call messages.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ChatToolCall>,
    /// Tool-call item identifier. Set on `Tool`-role messages to associate a
    /// tool result with the assistant's tool call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// OpenAI Responses API `call_id` for tool results. When set, takes
    /// precedence over `tool_call_id` when building provider requests.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_result_call_id: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SamplingParameters {
    pub temperature: Option<f64>,
    pub max_tokens: Option<u64>,
    pub additional_params_json: Option<String>,
    /// The conversation's reasoning level, written into the additional
    /// parameters in the provider's shape when the request is built
    /// ([`crate::ProviderModel::parameters`]). `None` leaves them as they are.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_level: Option<crate::reasoning_level::ReasoningLevel>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ClientToolDefinition {
    pub name: String,
    pub description: String,
    /// JSON Schema describing the tool's parameters, as a JSON string.
    pub parameters_json: String,
}

/// A provider request: the provider, the model, the messages (optional
/// system message, history, and the prompt last), and sampling parameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRequest {
    pub provider: ProviderConfig,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub parameters: SamplingParameters,
}

#[derive(Debug, Clone, thiserror::Error, PartialEq, Eq)]
pub enum AgentError {
    #[error("API key is required for {0}")]
    MissingApiKey(&'static str),
    #[error("Sign in to {0} in Settings before using it")]
    SignInRequired(&'static str),
    #[error("No user message was provided")]
    MissingUserMessage,
    #[error("Invalid provider configuration: {0}")]
    InvalidProvider(String),
    #[error("Provider request failed: {0}")]
    Provider(String),
    #[error("Generation was cancelled")]
    Cancelled,
    #[error("The event consumer was closed")]
    ConsumerClosed,
}
