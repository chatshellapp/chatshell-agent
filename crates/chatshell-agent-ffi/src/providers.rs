//! Provider registry, routing, tool definitions, thinking parser, history pairing.

use super::*;
use chatshell_agent_core as core;

// ---------------------------------------------------------------------------
// Shared data exports - provider registry, tool definitions, thinking parser.
// These are free functions hosts call without a session handle.
// ---------------------------------------------------------------------------

/// All built-in provider templates, ordered for UI display.
#[uniffi::export]
pub fn builtin_providers() -> Vec<BuiltinProvider> {
    core::builtin_providers()
        .into_iter()
        .map(Into::into)
        .collect()
}

/// The sentinel row for creating a custom provider endpoint.
#[uniffi::export]
pub fn custom_provider() -> BuiltinProvider {
    core::custom_provider().into()
}

/// Whether a provider type supports auto-fetching models via API.
#[uniffi::export]
pub fn is_supported_fetch_provider(provider_type: String) -> bool {
    core::is_supported_fetch_provider(&provider_type)
}

/// Whether fetching models for this provider requires an API key.
#[uniffi::export]
pub fn requires_api_key_for_model_fetch(provider_type: String) -> bool {
    core::requires_api_key_for_model_fetch(&provider_type)
}

/// Tool definitions for the built-in `web_search` and `web_fetch` tools.
#[uniffi::export]
pub fn builtin_tool_definitions() -> Vec<ClientToolDefinition> {
    core::builtin_tool_definitions()
        .into_iter()
        .map(Into::into)
        .collect()
}

/// Extract `<think>` / `<thinking>` / `<reasoning>` blocks from model output.
#[uniffi::export]
pub fn parse_thinking_content(text: String) -> ParsedContent {
    core::parse_thinking_content(&text).into()
}

/// Resolve routing data for a provider type (wire family, kind, default
/// URL, key rules, string-content quirk, default api_style). `None` for
/// unknown provider types.
#[uniffi::export]
pub fn resolve_provider_route(provider_type: String) -> Option<ProviderRoute> {
    core::provider_catalog::resolve(&provider_type).map(Into::into)
}

/// Role of a flattened history row. Mirrors `core::history::HistoryRole`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum HistoryRole {
    System,
    User,
    Assistant,
    /// A standalone stored tool-result row.
    Tool,
}

/// One persisted tool invocation. Mirrors `core::history::ToolCallRow`.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ToolCallRow {
    pub id: String,
    /// OpenAI Responses API call identifier, when the provider supplied one.
    pub call_id: Option<String>,
    pub name: String,
    pub arguments_json: String,
    /// Executed output; `None` when the invocation never completed.
    pub output: Option<String>,
}

/// One flattened persistence row. Mirrors `core::history::HistoryRow`.
#[derive(Debug, Clone, uniffi::Record)]
pub struct HistoryRow {
    pub role: HistoryRole,
    /// For assistant rows with tool calls: the text after the calls.
    pub content: String,
    /// Assistant text emitted before the first tool call (`""` if unknown).
    pub pre_tool_content: String,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCallRow>,
    /// Images on user rows.
    pub images: Vec<ChatMessageImage>,
}

impl From<HistoryRow> for core::history::HistoryRow {
    fn from(row: HistoryRow) -> Self {
        Self {
            role: match row.role {
                HistoryRole::System => core::history::HistoryRole::System,
                HistoryRole::User => core::history::HistoryRole::User,
                HistoryRole::Assistant => core::history::HistoryRole::Assistant,
                HistoryRole::Tool => core::history::HistoryRole::Tool,
            },
            content: row.content,
            pre_tool_content: row.pre_tool_content,
            reasoning_content: row.reasoning_content,
            tool_calls: row
                .tool_calls
                .into_iter()
                .map(|call| core::history::ToolCallRow {
                    id: call.id,
                    call_id: call.call_id,
                    name: call.name,
                    arguments_json: call.arguments_json,
                    output: call.output,
                })
                .collect(),
            images: row
                .images
                .into_iter()
                .map(|image| core::ChatMessageImage {
                    base64: image.base64,
                    media_type: image.media_type,
                })
                .collect(),
        }
    }
}

/// Pair flattened persistence rows into the replayable `ChatMessage`
/// sequence. The assistant/tool/final-text pairing protocol lives in core;
/// clients only flatten persistence rows.
#[uniffi::export]
pub fn pair_history(rows: Vec<HistoryRow>) -> Vec<ChatMessage> {
    let rows: Vec<core::history::HistoryRow> = rows.into_iter().map(Into::into).collect();
    core::history::pair_history(&rows)
        .into_iter()
        .map(Into::into)
        .collect()
}

/// Provider-key encryption errors surfaced to Swift.
#[derive(Debug, Clone, thiserror::Error, uniffi::Error)]
pub enum CryptoError {
    #[error("Crypto operation failed: {message}")]
    Failure { message: String },
}

impl CryptoError {
    fn from_anyhow(error: anyhow::Error) -> Self {
        Self::Failure {
            message: format!("{error:#}"),
        }
    }
}

/// Fresh random 32-byte master key, base64-encoded. Callers store it in the
/// platform keychain; it never persists anywhere else.
#[uniffi::export]
pub fn generate_master_key_b64() -> String {
    use base64::{Engine as _, engine::general_purpose};
    general_purpose::STANDARD.encode(core::crypto::generate_master_key())
}

/// Encrypt under a base64 master key; returns `base64(nonce ‖ ciphertext)`,
/// the exact format desktop's `providers.api_key` column carries.
#[uniffi::export]
pub fn encrypt_with_master_key(
    master_key_b64: String,
    plaintext: String,
) -> Result<String, CryptoError> {
    decode_master_key(&master_key_b64)
        .and_then(|key| core::crypto::encrypt(&key, &plaintext))
        .map_err(CryptoError::from_anyhow)
}

/// Decrypt `providers.api_key`-format ciphertext under a base64 master key.
#[uniffi::export]
pub fn decrypt_with_master_key(
    master_key_b64: String,
    ciphertext_b64: String,
) -> Result<String, CryptoError> {
    decode_master_key(&master_key_b64)
        .and_then(|key| core::crypto::decrypt(&key, &ciphertext_b64))
        .map_err(CryptoError::from_anyhow)
}

/// BLAKE3 hex digest of `data` — identical to desktop's
/// `storage::hash_bytes`. Names the content-addressed blob sidecar files and
/// fills `files.content_hash` on platforms without a local blake3 binding.
#[uniffi::export]
pub fn blake3_hex(data: Vec<u8>) -> String {
    core::crypto::blake3_hex(&data)
}

/// How a device should settle its master key (pure policy, shared with the
/// desktop app): the iCloud-synchronizable item is the authority; a device
/// that sees it adopts it (demoting a different local key to the decrypt
/// fallback); with nothing anywhere, mint.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum MasterKeyResolution {
    /// The existing local key stands (item equals local, or no item).
    KeepCurrent,
    /// The synchronizable item wins; `demote_current` is true when a
    /// different local key must be kept as the decrypt fallback.
    AdoptSync { demote_current: bool },
    /// No key exists anywhere: mint one, persist locally, write the item
    /// best-effort.
    Mint,
}

/// Master-key resolution policy for one device. `sync_item` is the
/// iCloud-synchronizable keychain item value (None when unreadable or
/// absent); `local_key` is this device's local copy (None when absent).
#[uniffi::export]
pub fn resolve_master_key(
    sync_item: Option<String>,
    local_key: Option<String>,
) -> MasterKeyResolution {
    match core::crypto::resolve_master_key(sync_item.as_deref(), local_key.as_deref()) {
        core::crypto::MasterKeyResolution::KeepCurrent => MasterKeyResolution::KeepCurrent,
        core::crypto::MasterKeyResolution::AdoptSync { demote_current } => {
            MasterKeyResolution::AdoptSync { demote_current }
        }
        core::crypto::MasterKeyResolution::Mint => MasterKeyResolution::Mint,
    }
}

fn decode_master_key(master_key_b64: &str) -> anyhow::Result<[u8; core::crypto::MASTER_KEY_LEN]> {
    use base64::{Engine as _, engine::general_purpose};
    let bytes = general_purpose::STANDARD
        .decode(master_key_b64)
        .map_err(|e| anyhow::anyhow!("invalid master key base64: {e}"))?;
    bytes
        .try_into()
        .map_err(|_| anyhow::anyhow!("master key must be {} bytes", core::crypto::MASTER_KEY_LEN))
}

#[cfg(test)]
mod history_tests {
    use super::*;

    #[test]
    fn typed_rows_pair_into_replayable_messages() {
        let rows = vec![
            HistoryRow {
                role: HistoryRole::User,
                content: "find cats".into(),
                pre_tool_content: String::new(),
                reasoning_content: None,
                tool_calls: vec![],
                images: vec![ChatMessageImage {
                    base64: "aGk=".into(),
                    media_type: "image/png".into(),
                }],
            },
            HistoryRow {
                role: HistoryRole::Assistant,
                content: "Cats found.".into(),
                pre_tool_content: "Searching.".into(),
                reasoning_content: None,
                tool_calls: vec![ToolCallRow {
                    id: "call-1".into(),
                    call_id: Some("call-1".into()),
                    name: "web_search".into(),
                    arguments_json: r#"{"query":"cats"}"#.into(),
                    output: Some("results".into()),
                }],
                images: vec![],
            },
        ];
        let messages = pair_history(rows);
        let roles: Vec<MessageRole> = messages.iter().map(|m| m.role).collect();
        assert!(matches!(
            roles.as_slice(),
            [
                MessageRole::User,
                MessageRole::Assistant,
                MessageRole::Tool,
                MessageRole::Assistant
            ]
        ));
        assert_eq!(messages[0].images.len(), 1);
        assert_eq!(messages[1].tool_calls[0].name, "web_search");
        assert_eq!(messages[2].content, "results");
        assert_eq!(messages[3].content, "Cats found.");
    }
}
