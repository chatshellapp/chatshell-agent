mod agent;
pub mod anchor_store;
pub mod anthropic_models;
pub mod attachment_ingest;
pub mod attachment_projection;
pub mod aux_models;
pub mod bash_ast;
pub mod bash_security;
pub mod blob_sync;
pub mod citations;
pub mod cli_rules;
pub mod compaction;
pub mod context_pruning;
pub mod conversation;
pub mod conversation_title;
pub mod crypto;
pub mod edit_anchor;
pub mod environment_prompt;
pub mod file_history;
pub mod fuzzy_match;
pub mod gate;
pub mod grant_keys;
pub mod history;
pub mod image_detail;
pub mod image_fit;
pub mod judgment;
pub mod language_detect;
pub mod link_attachments;
pub mod login_env;
pub mod markdown_math;
pub mod mcp;
pub mod mermaid_theme;
pub mod model_capabilities;
pub mod model_logo;
pub mod mxc_launch;
pub mod net_policy;
pub mod office;
pub mod openui;
pub mod path_policy;
pub mod pdf_images;
pub mod pdf_text;
pub mod permission;
pub mod permission_store;
pub mod powershell_security;
pub mod process_api;
pub mod process_model;
pub mod provider_auth;
pub mod provider_catalog;
pub mod provider_model;
pub mod provider_models;
pub mod provider_registry;
pub mod reasoning_level;
pub mod replay;
pub mod request_history;
pub mod sandbox;
pub mod secret_mask;
pub mod shell_dialect;
pub mod shell_env;
pub mod shell_request;
pub mod shell_resolver;
pub mod skill_dirs;
pub mod skill_document;
pub mod snapcompact;
pub mod store;
pub mod svg_figure;
pub mod sync;
pub mod sync_crypto;
pub mod sync_key;
pub mod sync_keys;
pub mod sync_pass;
pub mod sync_schema;
pub mod thinking;
pub mod tokenizer;
pub mod tool_definitions;
pub mod tool_fs;
pub mod tool_images;
pub mod tool_registry;
pub mod tools;
pub mod translation;
pub mod types;
pub mod video;
pub mod visual_output;
pub mod warn_harness;
pub mod web_fetch;
pub mod web_fetch_chain;
pub mod web_search;
pub mod web_search_chain;

pub use agent::{
    AgentExtras, Attribution, build_agent, create_http_client, create_http_client_for,
    generation_options, http_transport, http_transport_for, user_content,
};
pub use history::{HistoryRole, HistoryRow, ToolCallRow, pair_history};
pub use mcp::{McpHttpConfig, McpToolInfo};
pub use provider_model::{ProviderModel, completion_model};
pub use provider_models::{RemoteModel, format_model_display_name, list_models};
pub use provider_registry::{
    BuiltinProvider, builtin_providers, custom_provider, is_builtin_provider_type,
    is_supported_fetch_provider, requires_api_key_for_model_fetch,
};
pub use thinking::{ParsedContent, parse_thinking_content};
pub use tokenizer::{tokenize_for_search, tokenize_query};
pub use tool_definitions::{builtin_tool_definitions, web_fetch_definition, web_search_definition};
pub use types::{
    AgentError, AgentRequest, ChatMessage, ChatMessageDocument, ChatMessageImage, ChatToolCall,
    ClientToolDefinition, MessageRole, ProviderConfig, SamplingParameters,
};
pub use web_fetch::FetchedResource;
pub use web_search::SearchResult;
