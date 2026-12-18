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

/// What the apps need to know about a provider type (name, default URL,
/// credential, API style). `None` for unknown provider types.
#[uniffi::export]
pub fn resolve_provider_route(provider_type: String) -> Option<ProviderRoute> {
    core::provider_catalog::resolve(&provider_type).map(Into::into)
}

/// One model a provider offers. Mirrors `chatshell_agent_core::RemoteModel`.
#[derive(Debug, Clone, uniffi::Record)]
pub struct RemoteModel {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub context_length: Option<u32>,
    /// USD per prompt token, where the provider publishes it.
    pub prompt_price: Option<f64>,
    /// USD per completion token, where the provider publishes it.
    pub completion_price: Option<f64>,
}

impl From<core::RemoteModel> for RemoteModel {
    fn from(value: core::RemoteModel) -> Self {
        Self {
            id: value.id,
            name: value.name,
            description: value.description,
            context_length: value.context_length,
            prompt_price: value.prompt_price,
            completion_price: value.completion_price,
        }
    }
}

/// Run `future` on the shared runtime (reqwest and rig need tokio).
async fn on_runtime<T: Send + 'static>(
    future: impl std::future::Future<Output = Result<T, core::AgentError>> + Send + 'static,
) -> Result<T, AgentError> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    RUNTIME.spawn(async move {
        let _ = tx.send(future.await);
    });
    rx.await
        .unwrap_or(Err(core::AgentError::Cancelled))
        .map_err(Into::into)
}

/// Fetch the chat models `provider` offers.
#[uniffi::export]
pub async fn list_provider_models(
    provider: ProviderConfig,
) -> Result<Vec<RemoteModel>, AgentError> {
    let provider: core::ProviderConfig = provider.into();
    let models = on_runtime(async move { core::list_models(&provider).await }).await?;
    Ok(models.into_iter().map(Into::into).collect())
}

/// A display name for a model id (`gpt-4o-mini` -> `GPT 4o Mini`).
#[uniffi::export]
pub fn format_model_display_name(model_id: String) -> String {
    core::format_model_display_name(&model_id)
}

/// Device-local secure storage for provider sign-ins (the keychain, the
/// Android Keystore). Registered once with [`set_credential_vault`].
#[uniffi::export(with_foreign)]
pub trait CredentialVault: Send + Sync {
    fn load(&self, key: String) -> Option<String>;
    fn save(&self, key: String, value: String) -> bool;
    fn delete(&self, key: String) -> bool;
}

struct ForeignVault(Arc<dyn CredentialVault>);

impl core::provider_auth::CredentialVault for ForeignVault {
    fn load(&self, key: &str) -> Result<Option<String>, String> {
        Ok(self.0.load(key.to_string()))
    }
    fn save(&self, key: &str, value: &str) -> Result<(), String> {
        self.0
            .save(key.to_string(), value.to_string())
            .then_some(())
            .ok_or_else(|| "the sign-in could not be saved to secure storage".to_string())
    }
    fn delete(&self, key: &str) -> Result<(), String> {
        self.0
            .delete(key.to_string())
            .then_some(())
            .ok_or_else(|| "the sign-in could not be removed from secure storage".to_string())
    }
}

/// Register the host's secure storage for provider sign-ins. Call once at
/// startup, before using ChatGPT or GitHub Copilot.
#[uniffi::export]
pub fn set_credential_vault(vault: Arc<dyn CredentialVault>) {
    core::provider_auth::set_credential_vault(Arc::new(ForeignVault(vault)));
}

/// What the user must do to finish a sign-in: open `url`, and for the
/// device-code flow enter `user_code` there.
#[derive(Debug, Clone, uniffi::Record)]
pub struct SignInPrompt {
    pub url: String,
    pub user_code: Option<String>,
}

/// Told what the user must do while a sign-in waits.
#[uniffi::export(with_foreign)]
pub trait SignInListener: Send + Sync {
    fn on_prompt(&self, prompt: SignInPrompt);
}

/// A sign-in in progress. Cancel it to stop waiting.
#[derive(uniffi::Object)]
pub struct SignInHandle {
    cancel: tokio_util::sync::CancellationToken,
}

#[uniffi::export]
impl SignInHandle {
    pub fn cancel(&self) {
        self.cancel.cancel();
    }
}

/// Sign in to `provider_type` (`chatgpt` or `copilot`) with a device code
/// the user enters on a page. Resolves when the sign-in is stored; cancel
/// through `handle`.
#[uniffi::export]
pub async fn sign_in_provider(
    provider_type: String,
    listener: Arc<dyn SignInListener>,
    handle: Arc<SignInHandle>,
) -> Result<(), AgentError> {
    let cancel = handle.cancel.clone();
    on_runtime(async move {
        let sign_in = core::provider_auth::sign_in(
            &provider_type,
            core::provider_auth::SignInMethod::DeviceCode,
            move |prompt| {
                listener.on_prompt(SignInPrompt {
                    url: prompt.url,
                    user_code: prompt.user_code,
                });
            },
        );
        tokio::select! {
            result = sign_in => result,
            () = cancel.cancelled() => Err(core::AgentError::Cancelled),
        }
    })
    .await
}

/// A fresh handle for [`sign_in_provider`].
#[uniffi::export]
pub fn new_sign_in_handle() -> Arc<SignInHandle> {
    Arc::new(SignInHandle {
        cancel: tokio_util::sync::CancellationToken::new(),
    })
}

/// Sign out of `provider_type`, deleting its stored sign-in.
#[uniffi::export]
pub async fn sign_out_provider(provider_type: String) -> Result<(), AgentError> {
    on_runtime(async move { core::provider_auth::sign_out(&provider_type).await }).await
}

/// Whether a sign-in to `provider_type` is stored on this device.
#[uniffi::export]
pub fn is_provider_signed_in(provider_type: String) -> bool {
    core::provider_auth::is_signed_in(&provider_type).unwrap_or(false)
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
    core::crypto::decode_master_key(master_key_b64)
}

/// Where a device keeps its master key (base64 values): the
/// iCloud-synchronizable transport item (`None` where the platform has
/// none), the device-local copy, and the previous-generation fallback.
/// Writes return whether they succeeded.
#[uniffi::export(with_foreign)]
pub trait MasterKeySlots: Send + Sync {
    fn sync_item(&self) -> Option<String>;
    fn local_key(&self) -> Option<String>;
    fn write_local_key(&self, b64: String) -> bool;
    fn previous_key(&self) -> Option<String>;
    fn write_previous_key(&self, b64: String) -> bool;
}

struct ForeignSlots(Arc<dyn MasterKeySlots>);

impl core::crypto::MasterKeyStorage for ForeignSlots {
    fn sync_item(&self) -> Option<String> {
        self.0.sync_item()
    }
    fn local_key(&self) -> anyhow::Result<Option<String>> {
        Ok(self.0.local_key())
    }
    fn write_local_key(&self, b64: &str) -> anyhow::Result<()> {
        if self.0.write_local_key(b64.to_string()) {
            Ok(())
        } else {
            anyhow::bail!("the local master key could not be written")
        }
    }
    fn previous_key(&self) -> anyhow::Result<Option<String>> {
        Ok(self.0.previous_key())
    }
    fn write_previous_key(&self, b64: &str) -> anyhow::Result<()> {
        if self.0.write_previous_key(b64.to_string()) {
            Ok(())
        } else {
            anyhow::bail!("the previous master key could not be written")
        }
    }
}

/// A device's settled master key.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SettledMasterKey {
    pub current_b64: String,
    /// Demoted key that still opens rows encrypted before an adoption.
    pub previous_b64: Option<String>,
    /// Whether the host must (re)write `current_b64` into the transport
    /// item: after a mint, or when the item is missing.
    pub publish: bool,
}

/// Settle the master key over the host's slots (core
/// `settle_master_key`): adopt the transport item (demoting a different
/// local key), keep the local key, or mint one when `mint_when_absent`.
/// `None` when nothing exists and minting was not asked for.
#[uniffi::export]
pub fn settle_master_key(
    slots: Arc<dyn MasterKeySlots>,
    mint_when_absent: bool,
) -> Result<Option<SettledMasterKey>, CryptoError> {
    core::crypto::settle_master_key(&ForeignSlots(slots), mint_when_absent)
        .map(|settled| {
            settled.map(|s| SettledMasterKey {
                current_b64: s.current_b64,
                previous_b64: s.previous_b64,
                publish: s.publish,
            })
        })
        .map_err(CryptoError::from_anyhow)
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
