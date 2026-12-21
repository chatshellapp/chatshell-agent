//! MCP (Model Context Protocol) client layer shared by all three apps.
//!
//! [`McpConnectionManager`] pools the connections to the configured servers
//! (Streamable HTTP everywhere; STDIO where the app can spawn processes),
//! keeps OAuth grants fresh and reacts to tool-list changes. The browser
//! step of an OAuth sign-in stays with the app.
//!
//! Shared pieces:
//! - [`ChatShellClientHandler`]: client identity + server notifications
//!   (`tools/list_changed` debounced, progress routing, server logs).
//! - [`list_all_tools_bounded`]: cursor-following listing with guards.
//! - [`call_tool_with_options`]: deadline, progress, cancel-on-drop.
//! - [`render_call_tool_result`]: content + `structuredContent` rendering.
//! - [`render_read_resource_result`]: resource contents (blobs spilled).
//!
//! Auth token (bearer) is passed in via `McpHttpConfig`; the caller is
//! responsible for obtaining it (plaintext, keychain, OAuth, etc.).

pub mod auth_error;
mod call;
mod connection;
mod elicitation;
mod handler;
mod icon;
mod listing;
mod manager;
pub mod oauth;
mod prompt;
mod resource;
mod result;
pub mod server_config;
mod shell_path;
mod types;

pub use call::{
    DEFAULT_CALL_TIMEOUT_SECS, DEFAULT_MAX_TOTAL_TIMEOUT_SECS, MAX_INPUT_ROUNDS, McpCallOptions,
    call_tool_with_options, read_resource_with_options,
};
pub use connection::{McpClientService, McpHttpConfig, connect_http_service, test_http_server};
pub use elicitation::{
    ELICITATION_TIMEOUT, McpElicitationAnswer, McpElicitationPrompter, McpElicitationRequest,
    scan_answer, validate_form_content,
};
pub use handler::{
    ChatShellClientHandler, LIST_CHANGED_DEBOUNCE, McpNotificationSink, McpProtocolMode,
    McpRootsProvider, chatshell_client_info, prepare_client_peer, roots_result, serve_client,
    start_subscriptions,
};
pub use icon::{
    MAX_ICON_BYTES, McpServerIcon, McpServerIconHook, choose_icon, choose_icon_with, resolve_icon,
};
pub use listing::{
    ListTruncation, MAX_CURSOR_BYTES, MAX_LIST_ITEMS, MAX_LIST_PAGES, Paginated,
    list_all_resource_templates_bounded, list_all_resources_bounded, list_all_tools_bounded,
    paginate, supports_resources,
};
pub use manager::{
    ConnectFailure, ConnectMultipleResult, McpConnectionManager, McpServerConnection,
    McpTokenCipher, McpTokenStore, McpToolsChanged, McpToolsChangedHook, StoreKeysCipher,
    StoreTokenStore, TokenUpdate, sync_tool_definitions,
};
pub use prompt::{
    MAX_PROMPT_CHARS, McpPromptArgument, McpPromptInfo, get_prompt_text, list_all_prompts_bounded,
    render_prompt, scan_prompt_arguments, supports_prompts,
};
pub use resource::{
    MAX_RESOURCE_BLOB_BYTES, MAX_RESOURCE_TEXT_CHARS, render_read_resource_result,
    scan_resource_uri,
};
pub use result::{MAX_STRUCTURED_CHARS, RenderedToolResult, render_call_tool_result};
pub use shell_path::resolve_shell_path;
pub use types::{McpResourceInfo, McpResourceTemplateInfo, McpToolInfo};
