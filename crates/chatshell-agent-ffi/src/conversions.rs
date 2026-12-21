//! Conversions between FFI records and core types.

use super::*;
use chatshell_agent_core as core;

impl From<ProviderConfig> for core::ProviderConfig {
    fn from(value: ProviderConfig) -> Self {
        Self {
            provider_type: value.provider_type,
            api_key: value.api_key,
            base_url: value.base_url,
            api_style: value.api_style,
        }
    }
}

impl From<ChatMessage> for core::ChatMessage {
    fn from(value: ChatMessage) -> Self {
        Self {
            role: value.role.into(),
            content: value.content,
            reasoning_content: value.reasoning_content,
            images: value
                .images
                .into_iter()
                .map(|image| core::ChatMessageImage {
                    base64: image.base64,
                    media_type: image.media_type,
                })
                .collect(),
            tool_calls: value
                .tool_calls
                .into_iter()
                .map(|tc| core::ChatToolCall {
                    id: tc.id,
                    call_id: tc.call_id,
                    name: tc.name,
                    arguments_json: tc.arguments_json,
                })
                .collect(),
            tool_call_id: value.tool_call_id,
            tool_result_call_id: value.tool_result_call_id,
        }
    }
}

impl From<MessageRole> for core::MessageRole {
    fn from(value: MessageRole) -> Self {
        match value {
            MessageRole::System => Self::System,
            MessageRole::User => Self::User,
            MessageRole::Assistant => Self::Assistant,
            MessageRole::Tool => Self::Tool,
        }
    }
}

impl From<SamplingParameters> for core::SamplingParameters {
    fn from(value: SamplingParameters) -> Self {
        Self {
            temperature: value.temperature,
            max_tokens: value.max_tokens,
            additional_params_json: value.additional_params_json,
            reasoning_level: value.reasoning_level.map(Into::into),
        }
    }
}

impl From<ReasoningLevel> for core::reasoning_level::ReasoningLevel {
    fn from(value: ReasoningLevel) -> Self {
        match value {
            ReasoningLevel::Off => Self::Off,
            ReasoningLevel::Low => Self::Low,
            ReasoningLevel::Medium => Self::Medium,
            ReasoningLevel::High => Self::High,
        }
    }
}

impl From<core::reasoning_level::ReasoningLevel> for ReasoningLevel {
    fn from(value: core::reasoning_level::ReasoningLevel) -> Self {
        use core::reasoning_level::ReasoningLevel as Core;
        match value {
            Core::Off => Self::Off,
            Core::Low => Self::Low,
            Core::Medium => Self::Medium,
            Core::High => Self::High,
        }
    }
}

impl From<core::AgentError> for AgentError {
    fn from(value: core::AgentError) -> Self {
        match value {
            core::AgentError::MissingApiKey(provider) => Self::MissingApiKey {
                message: provider.to_string(),
            },
            core::AgentError::SignInRequired(provider) => Self::SignInRequired {
                provider: provider.to_string(),
            },
            core::AgentError::MissingUserMessage => Self::MissingUserMessage,
            core::AgentError::InvalidProvider(message) => Self::InvalidProvider { message },
            core::AgentError::Provider(message) => Self::Provider { message },
            core::AgentError::Cancelled => Self::Cancelled,
            core::AgentError::ConsumerClosed => Self::ConsumerClosed,
        }
    }
}

impl From<core::BuiltinProvider> for BuiltinProvider {
    fn from(value: core::BuiltinProvider) -> Self {
        Self {
            id: value.id,
            name: value.name,
            default_base_url: value.default_base_url,
            requires_api_key: value.requires_api_key,
            requires_sign_in: value.requires_sign_in,
            supports_model_fetch: value.supports_model_fetch,
        }
    }
}

impl From<core::ParsedContent> for ParsedContent {
    fn from(value: core::ParsedContent) -> Self {
        Self {
            content: value.content,
            thinking_content: value.thinking_content,
            is_thinking_in_progress: value.is_thinking_in_progress,
        }
    }
}

impl From<core::ClientToolDefinition> for ClientToolDefinition {
    fn from(value: core::ClientToolDefinition) -> Self {
        Self {
            name: value.name,
            description: value.description,
            parameters_json: value.parameters_json,
        }
    }
}

impl From<McpHttpConfig> for core::McpHttpConfig {
    fn from(value: McpHttpConfig) -> Self {
        Self {
            endpoint: value.endpoint,
            auth_token: value.auth_token,
            custom_headers: value.custom_headers,
            protocol: if value.prefer_2026_protocol {
                core::mcp::McpProtocolMode::PreferModern
            } else {
                core::mcp::McpProtocolMode::Legacy
            },
        }
    }
}

impl From<core::McpToolInfo> for McpToolInfo {
    fn from(value: core::McpToolInfo) -> Self {
        Self {
            name: value.name,
            description: value.description,
            input_schema_json: value.input_schema_json,
            output_schema_json: value.output_schema_json,
            annotations_json: value.annotations_json,
            read_only_hint: value.read_only_hint,
            destructive_hint: value.destructive_hint,
        }
    }
}

impl From<FetchedResource> for core::FetchedResource {
    fn from(value: FetchedResource) -> Self {
        Self {
            url: value.url,
            title: value.title,
            description: value.description,
            content: value.content,
            mime_type: value.mime_type,
            content_format: value.content_format,
            extraction_error: value.extraction_error,
            needs_browser: value.needs_browser,
        }
    }
}

impl From<core::FetchedResource> for FetchedResource {
    fn from(value: core::FetchedResource) -> Self {
        Self {
            url: value.url,
            title: value.title,
            description: value.description,
            content: value.content,
            mime_type: value.mime_type,
            content_format: value.content_format,
            extraction_error: value.extraction_error,
            needs_browser: value.needs_browser,
        }
    }
}

impl From<core::SearchResult> for SearchResult {
    fn from(value: core::SearchResult) -> Self {
        Self {
            title: value.title,
            url: value.url,
            snippet: value.snippet,
        }
    }
}

impl From<&core::provider_catalog::ProviderRoute> for ProviderRoute {
    fn from(value: &core::provider_catalog::ProviderRoute) -> Self {
        Self {
            id: value.id.to_string(),
            name: value.name.to_string(),
            default_base_url: value.default_base_url.to_string(),
            key_required: value.key_required(),
            key_optional: value.credential == core::provider_catalog::Credential::OptionalKey,
            sign_in: value.sign_in(),
            base_url_required: value.base_url_required(),
            supports_model_fetch: value.supports_model_listing(),
            default_api_style: value.default_api_style.map(str::to_string),
        }
    }
}

impl From<core::MessageRole> for MessageRole {
    fn from(value: core::MessageRole) -> Self {
        match value {
            core::MessageRole::System => Self::System,
            core::MessageRole::User => Self::User,
            core::MessageRole::Assistant => Self::Assistant,
            core::MessageRole::Tool => Self::Tool,
        }
    }
}

impl From<core::ChatMessageImage> for ChatMessageImage {
    fn from(value: core::ChatMessageImage) -> Self {
        Self {
            base64: value.base64,
            media_type: value.media_type,
        }
    }
}

impl From<core::ChatToolCall> for ChatToolCall {
    fn from(value: core::ChatToolCall) -> Self {
        Self {
            id: value.id,
            call_id: value.call_id,
            name: value.name,
            arguments_json: value.arguments_json,
        }
    }
}

impl From<core::ChatMessage> for ChatMessage {
    fn from(value: core::ChatMessage) -> Self {
        Self {
            role: value.role.into(),
            content: value.content,
            reasoning_content: value.reasoning_content,
            images: value.images.into_iter().map(Into::into).collect(),
            tool_calls: value.tool_calls.into_iter().map(Into::into).collect(),
            tool_call_id: value.tool_call_id,
            tool_result_call_id: value.tool_result_call_id,
        }
    }
}
