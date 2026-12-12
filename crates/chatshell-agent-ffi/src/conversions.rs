//! Conversions between FFI records and core types.

use super::*;
use chatshell_agent_core as core;

impl From<ProviderConfig> for core::ProviderConfig {
    fn from(value: ProviderConfig) -> Self {
        Self {
            kind: value.kind.into(),
            api_key: value.api_key,
            base_url: value.base_url,
            api_style: value.api_style,
        }
    }
}

impl From<ProviderKind> for core::ProviderKind {
    fn from(value: ProviderKind) -> Self {
        match value {
            ProviderKind::OpenAi => Self::OpenAi,
            ProviderKind::Anthropic => Self::Anthropic,
            ProviderKind::OpenRouter => Self::OpenRouter,
            ProviderKind::Ollama => Self::Ollama,
            ProviderKind::CustomOpenAi => Self::CustomOpenAi,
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
        }
    }
}

impl From<core::AgentError> for AgentError {
    fn from(value: core::AgentError) -> Self {
        match value {
            core::AgentError::MissingApiKey(provider) => Self::MissingApiKey {
                message: provider.to_string(),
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

impl From<core::McpToolResult> for McpToolResult {
    fn from(value: core::McpToolResult) -> Self {
        Self {
            content: value.content,
            is_error: value.is_error,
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
            extraction_error: value.extraction_error,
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

impl From<core::ProviderKind> for ProviderKind {
    fn from(value: core::ProviderKind) -> Self {
        match value {
            core::ProviderKind::OpenAi => Self::OpenAi,
            core::ProviderKind::Anthropic => Self::Anthropic,
            core::ProviderKind::OpenRouter => Self::OpenRouter,
            core::ProviderKind::Ollama => Self::Ollama,
            core::ProviderKind::CustomOpenAi => Self::CustomOpenAi,
        }
    }
}

impl From<core::provider_catalog::Wire> for Wire {
    fn from(value: core::provider_catalog::Wire) -> Self {
        match value {
            core::provider_catalog::Wire::Responses => Self::Responses,
            core::provider_catalog::Wire::OpenAiCompat => Self::OpenAiCompat,
            core::provider_catalog::Wire::Anthropic => Self::Anthropic,
            core::provider_catalog::Wire::OpenRouter => Self::OpenRouter,
            core::provider_catalog::Wire::Ollama => Self::Ollama,
            core::provider_catalog::Wire::Azure => Self::Azure,
            core::provider_catalog::Wire::Gemini => Self::Gemini,
            core::provider_catalog::Wire::RigNative => Self::RigNative,
        }
    }
}

impl From<core::provider_catalog::ProviderRoute> for ProviderRoute {
    fn from(value: core::provider_catalog::ProviderRoute) -> Self {
        Self {
            wire: value.wire.into(),
            kind: value.kind.map(Into::into),
            default_base_url: value.default_base_url.map(str::to_string),
            key_required: value.key_required,
            key_display: value.key_display.map(str::to_string),
            local_no_key: value.local_no_key,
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
