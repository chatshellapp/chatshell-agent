#[cfg(target_os = "android")]
mod android_tls;
mod ask_user;
mod attachment_ingest;
mod attachment_projection;
mod attachment_reader;
mod auto_review;
mod aux_models;
mod blob_sync;
mod conversation_title;
mod conversions;
mod delta_batch;
mod documents;
mod environment_prompt;
mod generation_speed;
mod image_question;
mod language_detect;
mod link_attachments;
#[cfg(test)]
mod live_parity_tests;
mod mcp;
mod mcp_icon;
#[cfg(test)]
mod mcp_live_tests;
mod mcp_manager;
mod mcp_oauth;
mod mcp_server_config;
mod model_capabilities;
mod process_model;
mod providers;
mod request_history;
mod run_ending;
mod session;
mod site_icon;
mod skill_document;
mod skills;
mod store;
mod sync;
mod sync_crypto;
mod sync_keys;
mod sync_pass;
mod translation;
mod visual;
mod web;

pub use attachment_reader::*;
pub use aux_models::*;
pub use blob_sync::*;
pub use environment_prompt::*;
pub use link_attachments::*;
pub use mcp::*;
pub use mcp_server_config::*;
pub use model_capabilities::*;
pub use providers::*;
pub use store::*;
pub use sync::*;
pub use sync_crypto::*;
pub use visual::*;
pub use web::*;

use std::collections::HashMap;
use std::sync::Arc;

use once_cell::sync::Lazy;
use tokio::runtime::Runtime;

use tokio_util::sync::CancellationToken;

pub(crate) static RUNTIME: Lazy<Runtime> =
    Lazy::new(|| Runtime::new().expect("ChatShell agent runtime must initialize"));

/// A provider to send requests to. The core resolves everything else
/// about it from the shared provider table.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ProviderConfig {
    /// The stored provider type (`providers.provider_type`).
    pub provider_type: String,
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub api_style: Option<String>,
}

#[derive(Debug, Clone, Copy, uniffi::Enum)]
pub enum MessageRole {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct ChatMessageImage {
    pub base64: String,
    pub media_type: String,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct ChatToolCall {
    pub id: String,
    pub call_id: Option<String>,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct ChatMessage {
    pub role: MessageRole,
    pub content: String,
    pub reasoning_content: Option<String>,
    /// Images attached to a user message. Empty for non-user roles.
    pub images: Vec<ChatMessageImage>,
    /// Tool calls emitted by the assistant. Empty for non-tool-call messages.
    pub tool_calls: Vec<ChatToolCall>,
    /// Tool-call item identifier for `Tool`-role messages.
    pub tool_call_id: Option<String>,
    /// OpenAI Responses API `call_id` for tool results.
    pub tool_result_call_id: Option<String>,
}

#[derive(Debug, Clone, Default, uniffi::Record)]
pub struct SamplingParameters {
    pub temperature: Option<f64>,
    pub max_tokens: Option<u64>,
    pub additional_params_json: Option<String>,
    /// The conversation's reasoning level (`TurnSettings.reasoning_level`),
    /// sent in the provider's request field; a rejected value is retried
    /// with the next one. `None` leaves reasoning to the parameters.
    #[uniffi(default)]
    pub reasoning_level: Option<ReasoningLevel>,
}

/// How much a model reasons, as a conversation picks it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum ReasoningLevel {
    Off,
    Low,
    Medium,
    High,
}

/// Whether a turn's error message says the connection failed (dropped,
/// timed out, no network) rather than the provider refusing the request:
/// the reply can be continued once the connection is back.
#[uniffi::export]
pub fn is_connection_error(error: String) -> bool {
    chatshell_agent_core::conversation::is_connection_error(&error)
}

/// The levels a conversation's reasoning picker offers for `model_id` on
/// `provider_type` (with the user's `api_style` pick), least reasoning
/// first; empty hides the picker. `supports_reasoning` is the capability
/// catalog's `supports_reasoning` for the model.
#[uniffi::export]
pub fn offered_reasoning_levels(
    provider_type: String,
    api_style: Option<String>,
    model_id: String,
    supports_reasoning: Option<bool>,
) -> Vec<ReasoningLevel> {
    chatshell_agent_core::reasoning_level::offered_levels(
        &provider_type,
        api_style.as_deref(),
        &model_id,
        supports_reasoning,
    )
    .into_iter()
    .map(Into::into)
    .collect()
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct ClientToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters_json: String,
}

#[derive(Debug, Clone, thiserror::Error, uniffi::Error)]
pub enum AgentError {
    #[error("API key is required: {message}")]
    MissingApiKey { message: String },
    #[error("Sign in to {provider} in Settings before using it")]
    SignInRequired { provider: String },
    #[error("No user message was provided")]
    MissingUserMessage,
    #[error("Invalid provider configuration: {message}")]
    InvalidProvider { message: String },
    #[error("Provider request failed: {message}")]
    Provider { message: String },
    #[error("Generation was cancelled")]
    Cancelled,
    #[error("The event consumer was closed")]
    ConsumerClosed,
}
/// Built-in provider template. Mirrors `chatshell_agent_core::BuiltinProvider`.
#[derive(Debug, Clone, uniffi::Record)]
pub struct BuiltinProvider {
    pub id: String,
    pub name: String,
    pub default_base_url: String,
    pub requires_api_key: bool,
    /// Used by signing in (ChatGPT, GitHub Copilot) instead of a key.
    pub requires_sign_in: bool,
    pub supports_model_fetch: bool,
}

/// Output of thinking-content parsing. Mirrors
/// `chatshell_agent_core::ParsedContent`.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ParsedContent {
    pub content: String,
    pub thinking_content: Option<String>,
    pub is_thinking_in_progress: bool,
}

/// Configuration for connecting to an MCP server via HTTP.
#[derive(Debug, Clone, uniffi::Record)]
pub struct McpHttpConfig {
    pub endpoint: String,
    pub auth_token: Option<String>,
    pub custom_headers: HashMap<String, String>,
    /// Try the 2026-07-28 revision first (`server/discover`, falling back
    /// to `initialize` for older servers). Experimental, off by default.
    pub prefer_2026_protocol: bool,
}

/// A tool exposed by an MCP server.
#[derive(Debug, Clone, uniffi::Record)]
pub struct McpToolInfo {
    pub name: String,
    pub description: Option<String>,
    pub input_schema_json: String,
    /// JSON Schema of the tool's structured output, if declared.
    pub output_schema_json: Option<String>,
    /// Server-declared annotations as JSON (untrusted, descriptive only).
    pub annotations_json: Option<String>,
    /// `readOnlyHint: true` was declared.
    pub read_only_hint: bool,
    /// `destructiveHint: true` was declared.
    pub destructive_hint: bool,
}

/// A resource listed by an MCP server.
#[derive(Debug, Clone, uniffi::Record)]
pub struct McpResourceInfo {
    pub uri: String,
    pub name: String,
    pub description: Option<String>,
    pub mime_type: Option<String>,
}

/// A resource template (URI template) listed by an MCP server.
#[derive(Debug, Clone, uniffi::Record)]
pub struct McpResourceTemplateInfo {
    pub uri_template: String,
    pub name: String,
    pub description: Option<String>,
    pub mime_type: Option<String>,
}

/// One argument an MCP prompt takes.
#[derive(Debug, Clone, uniffi::Record)]
pub struct McpPromptArgumentInfo {
    pub name: String,
    pub title: Option<String>,
    pub description: Option<String>,
    pub required: bool,
}

/// A prompt an MCP server offers (FR-13), for the composer.
#[derive(Debug, Clone, uniffi::Record)]
pub struct McpPromptInfo {
    pub name: String,
    pub title: Option<String>,
    pub description: Option<String>,
    pub arguments: Vec<McpPromptArgumentInfo>,
}

/// A server's resources and resource templates.
#[derive(Debug, Clone, uniffi::Record)]
pub struct McpResourceCatalog {
    pub resources: Vec<McpResourceInfo>,
    pub templates: Vec<McpResourceTemplateInfo>,
}

/// A fetched web resource with extracted content. Mirrors
/// `chatshell_agent_core::FetchedResource`.
#[derive(Debug, Clone, uniffi::Record)]
pub struct FetchedResource {
    pub url: String,
    pub title: Option<String>,
    pub description: Option<String>,
    pub content: String,
    pub mime_type: String,
    /// MIME type of the content as returned (`text/markdown` for processed
    /// HTML, JSON and XML).
    pub content_format: String,
    pub extraction_error: Option<String>,
    /// The page looks client-rendered: fetch it again in a browser tier,
    /// keeping this result if that fails.
    pub needs_browser: bool,
}

/// A single web search result. Mirrors `chatshell_agent_core::SearchResult`.
#[derive(Debug, Clone, uniffi::Record)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// What the apps need to know about one provider type. Mirrors
/// `chatshell_agent_core::provider_catalog::ProviderRoute`; how requests are
/// built stays in the core.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ProviderRoute {
    pub id: String,
    pub name: String,
    /// Empty when the user must supply one.
    pub default_base_url: String,
    pub key_required: bool,
    /// A local server that works without a key.
    pub key_optional: bool,
    /// Used by signing in instead of with a key.
    pub sign_in: bool,
    pub base_url_required: bool,
    pub supports_model_fetch: bool,
    /// `responses` / `chat_completions` for rows whose user picks the
    /// OpenAI API surface, `None` otherwise.
    pub default_api_style: Option<String>,
}

uniffi::setup_scaffolding!();
