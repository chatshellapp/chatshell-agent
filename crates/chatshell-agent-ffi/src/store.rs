//! The shared store for the mobile apps (ADR 12 step 3a): conversations
//! and messages are read and written through core, and observed through
//! subscriptions that deliver a fresh snapshot after every change (a write
//! through this store, or a sync merge the host reports with
//! [`ChatShellStore::notify_external_change`]).
//!
//! Every method blocks the calling thread while its query runs on the
//! shared runtime, as a database call does: call them off the UI thread
//! where a host's rules require it. Listeners are called on a runtime
//! thread; they must not block, nor call the store synchronously.

use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use chatshell_agent_core::store::Database;
use chatshell_agent_core::store::models::{
    Conversation, CreateConversationRequest, CreateMessageRequest, Message,
};

use crate::RUNTIME;

#[derive(Debug, Clone, thiserror::Error, uniffi::Error)]
pub enum StoreError {
    #[error("{message}")]
    Failed { message: String },
}

impl From<anyhow::Error> for StoreError {
    fn from(error: anyhow::Error) -> Self {
        StoreError::Failed {
            message: format!("{error:#}"),
        }
    }
}

/// A conversation row, with the beginning of its newest live message on
/// the active branch as plain text (the list preview, see
/// [`chatshell_agent_core::message_preview`]).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredConversation {
    pub id: String,
    pub title: String,
    pub active_message_id: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub last_message: Option<String>,
}

impl From<Conversation> for StoredConversation {
    fn from(value: Conversation) -> Self {
        Self {
            id: value.id,
            title: value.title,
            active_message_id: value.active_message_id,
            created_at: value.created_at,
            updated_at: value.updated_at,
            last_message: value.last_message,
        }
    }
}

/// A message row.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredMessage {
    pub id: String,
    pub conversation_id: Option<String>,
    pub parent_id: Option<String>,
    pub sender_type: String,
    pub sender_id: Option<String>,
    pub content: String,
    pub tokens: Option<i64>,
    pub created_at: String,
    /// How the reply's turn ended when it did not complete: `interrupted`,
    /// `output_limited` or `stopped`; `None` when it completed (and for
    /// user messages). A cut-off reply with output can be continued
    /// (`record_continued_reply`, `continuation`).
    pub outcome: Option<String>,
    /// How long the runs that wrote the reply ran, in milliseconds, summed
    /// over the runs that continued it; `None` for user messages and
    /// replies written before it was recorded. A reply's header shows it
    /// first.
    pub duration_ms: Option<i64>,
    /// How fast the model generated the reply, summed over the runs that
    /// wrote it; `None` for user messages and replies nothing was timed for.
    pub generation: Option<crate::generation_speed::GenerationSpeed>,
}

impl From<Message> for StoredMessage {
    fn from(value: Message) -> Self {
        Self {
            id: value.id,
            conversation_id: value.conversation_id,
            parent_id: value.parent_id,
            sender_type: value.sender_type,
            sender_id: value.sender_id,
            content: value.content,
            tokens: value.tokens,
            created_at: value.created_at,
            outcome: value.outcome,
            duration_ms: value.duration_ms,
            generation: value.generation.map(Into::into),
        }
    }
}

/// A new message. `parent_id`: `None` appends under the conversation's
/// active leaf; `Some("")` starts a root-level sibling; `Some(id)` replies
/// to that live message. The new message becomes the active leaf.
#[derive(Debug, Clone, uniffi::Record)]
pub struct NewMessage {
    /// A client-generated UUID v7; generated when absent.
    pub id: Option<String>,
    pub conversation_id: String,
    pub parent_id: Option<String>,
    pub sender_type: String,
    pub sender_id: Option<String>,
    pub content: String,
    pub tokens: Option<i64>,
}

/// Messages that share a parent (branch variants), oldest first.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct MessageSiblings {
    pub parent_id: Option<String>,
    pub message_ids: Vec<String>,
}

/// A model or assistant that wrote AI replies, with its latest reply's time.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct ReplySender {
    /// `model` or `assistant`.
    pub sender_type: String,
    pub sender_id: String,
    pub last_reply_at: String,
}

/// A message matching a search, best first, with its full content.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct MessageSearchHit {
    pub message_id: String,
    pub conversation_id: Option<String>,
    pub conversation_title: Option<String>,
    pub sender_type: String,
    pub content: String,
    /// The content cut to the windows around the query's terms, matches
    /// split out (desktop's `<mark>` snippet).
    pub snippet: Vec<SnippetSegment>,
    pub created_at: String,
}

/// One run of a search-result snippet: a matched query term (`is_match`)
/// or the text around one.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SnippetSegment {
    pub text: String,
    pub is_match: bool,
}

impl From<chatshell_agent_core::store::snippet::SnippetSegment> for SnippetSegment {
    fn from(s: chatshell_agent_core::store::snippet::SnippetSegment) -> Self {
        Self {
            text: s.text,
            is_match: s.is_match,
        }
    }
}

/// The search snippet of `content` for `query_terms`, as desktop builds it
/// (at most six lines, one line of context, lines of at most 120 bytes).
#[uniffi::export]
pub fn build_snippet_segments(content: String, query_terms: Vec<String>) -> Vec<SnippetSegment> {
    snippet_segments(&content, &query_terms)
}

fn snippet_segments(content: &str, query_terms: &[String]) -> Vec<SnippetSegment> {
    use chatshell_agent_core::store::snippet;
    snippet::build_snippet_segments(
        content,
        query_terms,
        snippet::DEFAULT_MAX_LINES,
        snippet::DEFAULT_CONTEXT_LINES,
        snippet::DEFAULT_MAX_LINE_LENGTH,
    )
    .into_iter()
    .map(Into::into)
    .collect()
}

/// A conversation whose title matches a search.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct ConversationSearchHit {
    pub id: String,
    pub title: String,
    pub updated_at: String,
    pub last_message: Option<String>,
}

/// Receives the conversation list (newest first) after every change.
#[uniffi::export(with_foreign)]
pub trait ConversationsListener: Send + Sync {
    fn on_conversations(&self, conversations: Vec<StoredConversation>);
}

/// Receives a conversation's active path (oldest first) after every change.
#[uniffi::export(with_foreign)]
pub trait MessagesListener: Send + Sync {
    fn on_messages(&self, conversation_id: String, messages: Vec<StoredMessage>);
}

/// Receives every active model and assistant participant with its avatar
/// sources after every change to participants, assistants or models.
#[uniffi::export(with_foreign)]
pub trait AgentAvatarsListener: Send + Sync {
    fn on_agent_avatars(&self, avatars: Vec<StoredAgentAvatar>);
}

/// What a change touched, for the subscriptions that care.
#[derive(Debug, Clone)]
enum Change {
    /// Participants, assistants or models (the conversation avatars).
    Agents,
    /// The conversation list (titles, order, previews).
    Conversations,
    /// One conversation's messages (and so the list's previews).
    Messages(String),
    /// Anything (a sync merge).
    Everything,
}

enum Listener {
    Conversations(Arc<dyn ConversationsListener>),
    AgentAvatars(Arc<dyn AgentAvatarsListener>),
    Messages(String, Arc<dyn MessagesListener>),
}

/// The open subscriptions and the re-queries that feed them.
struct Hub {
    next: AtomicU64,
    listeners: Mutex<HashMap<u64, Arc<Listener>>>,
}

impl Hub {
    fn add(&self, listener: Listener) -> (u64, Arc<Listener>) {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        let listener = Arc::new(listener);
        self.listeners.lock().unwrap().insert(id, listener.clone());
        (id, listener)
    }

    fn remove(&self, id: u64) {
        self.listeners.lock().unwrap().remove(&id);
    }

    fn affected(&self, change: &Change) -> Vec<Arc<Listener>> {
        self.listeners
            .lock()
            .unwrap()
            .values()
            .filter(|listener| match (change, listener.as_ref()) {
                (Change::Everything, _) => true,
                (Change::Agents, Listener::AgentAvatars(_)) => true,
                (Change::Agents, _) | (_, Listener::AgentAvatars(_)) => false,
                // Message writes move previews and order in the list too.
                (_, Listener::Conversations(_)) => true,
                (Change::Messages(changed), Listener::Messages(watched, _)) => changed == watched,
                (Change::Conversations, Listener::Messages(..)) => false,
            })
            .cloned()
            .collect()
    }
}

async fn deliver(db: &Database, listener: &Listener) {
    match listener {
        Listener::Conversations(listener) => match db.list_conversations().await {
            Ok(rows) => listener.on_conversations(rows.into_iter().map(Into::into).collect()),
            Err(error) => tracing::warn!("📚 [store] Conversation list refresh failed: {error:#}"),
        },
        Listener::AgentAvatars(listener) => match db.agent_avatar_rows().await {
            Ok(rows) => listener.on_agent_avatars(rows.into_iter().map(Into::into).collect()),
            Err(error) => tracing::warn!("📚 [store] Agent avatar refresh failed: {error:#}"),
        },
        Listener::Messages(conversation_id, listener) => {
            match db
                .list_messages_by_conversation(conversation_id, None, None)
                .await
            {
                Ok(rows) => listener.on_messages(
                    conversation_id.clone(),
                    rows.into_iter().map(Into::into).collect(),
                ),
                Err(error) => tracing::warn!("📚 [store] Message list refresh failed: {error:#}"),
            }
        }
    }
}

/// Run `future` on the shared runtime (the store needs tokio) and wait for
/// it on the calling thread, as a database call blocks on IO. Works from
/// any thread; listeners must still not call the store synchronously from
/// inside their callback (they would wait on the runtime they run on).
pub(crate) fn blocking<T, F>(future: F) -> Result<T, StoreError>
where
    T: Send + 'static,
    F: Future<Output = anyhow::Result<T>> + Send + 'static,
{
    let (tx, rx) = std::sync::mpsc::channel();
    RUNTIME.spawn(async move {
        let _ = tx.send(future.await);
    });
    rx.recv()
        .map_err(|_| StoreError::Failed {
            message: "store task stopped".to_string(),
        })?
        .map_err(Into::into)
}

/// What `collect_attachment_garbage` reclaimed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct AttachmentGarbage {
    pub tombstoned_rows: u64,
    pub removed_blobs: u64,
}

/// The shared store, opened by a mobile app.
#[derive(uniffi::Object)]
pub struct ChatShellStore {
    db: Database,
    hub: Arc<Hub>,
}

impl ChatShellStore {
    /// The store's database (shared connections).
    pub(crate) fn db(&self) -> Database {
        self.db.clone()
    }
}

/// Open the store on the app's database file; a file another library
/// wrote (Room, GRDB) is adopted with its data. Blocks while the file opens.
#[uniffi::export]
pub fn open_chat_shell_store(db_path: String) -> Result<Arc<ChatShellStore>, StoreError> {
    let db = blocking(async move {
        let db = Database::new(&db_path).await?;
        // The app opens its store once at launch, before any turn: calls a
        // quit or crash left unfinished show as cancelled, not running.
        match db.settle_interrupted_tool_calls().await {
            Ok(0) => {}
            Ok(n) => tracing::info!("Settled {n} tool call(s) a previous run left unfinished"),
            Err(e) => tracing::warn!("Settling unfinished tool calls failed: {e:#}"),
        }
        Ok::<_, anyhow::Error>(db)
    })?;
    Ok(Arc::new(ChatShellStore {
        db,
        hub: Arc::new(Hub {
            next: AtomicU64::new(1),
            listeners: Mutex::new(HashMap::new()),
        }),
    }))
}

/// Refresh the subscriptions a change touched.
fn refresh(db: &Database, hub: &Hub, change: Change) {
    let listeners = hub.affected(&change);
    if listeners.is_empty() {
        return;
    }
    let db = db.clone();
    RUNTIME.spawn(async move {
        for listener in listeners {
            deliver(&db, &listener).await;
        }
    });
}

/// A reply for a turn to save as it runs (ADR 12 decision 4): pass it to
/// `ChatShellSession.start_turn`. One per turn.
#[derive(uniffi::Object)]
pub struct ReplyRecording {
    recorder: Mutex<Option<chatshell_agent_core::conversation::recorder::TurnRecorder>>,
    /// Set once the reply's last write is done.
    saved: tokio::sync::watch::Sender<Option<RecordedReplyInfo>>,
}

/// The conversation's model, for the compaction threshold and method.
#[derive(Debug, Clone, uniffi::Record)]
pub struct CompactionModelInfo {
    /// The provider type (snapcompact frames are shaped per provider).
    pub provider_type: String,
    /// The context window in tokens; `None` when unknown.
    pub context_window: Option<u64>,
    pub supports_vision: bool,
}

/// The model that writes a soft summary (the aux tiny model, or the
/// conversation's model).
#[derive(Debug, Clone, uniffi::Record)]
pub struct SummarizerModel {
    pub provider: crate::ProviderConfig,
    pub model: String,
}

/// How a compaction check ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum CompactionOutcome {
    NotNeeded,
    Snapcompact,
    Soft,
}

/// A saved tool call of a reply.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredToolCall {
    pub id: String,
    pub call_id: Option<String>,
    pub tool_name: String,
    pub tool_input: Option<String>,
    pub tool_output: Option<String>,
    /// `pending` | `running` | `success` | `error` | `cancelled`
    pub status: String,
    pub error: Option<String>,
    pub duration_ms: Option<i64>,
    pub display_order: i32,
    pub completed_at: Option<String>,
}

/// A thinking segment, or text a reply wrote between tool calls.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredProcessText {
    pub id: String,
    pub content: String,
    pub display_order: i32,
}

/// One reply's saved process, each list in display order.
#[derive(Debug, Clone, Default, PartialEq, Eq, uniffi::Record)]
pub struct MessageSteps {
    pub tool_calls: Vec<StoredToolCall>,
    pub thinking: Vec<StoredProcessText>,
    pub content_blocks: Vec<StoredProcessText>,
}

impl From<chatshell_agent_core::store::reply::ReplySteps> for MessageSteps {
    fn from(value: chatshell_agent_core::store::reply::ReplySteps) -> Self {
        Self {
            tool_calls: value.tool_calls.into_iter().map(Into::into).collect(),
            thinking: value.thinking.into_iter().map(Into::into).collect(),
            content_blocks: value.content_blocks.into_iter().map(Into::into).collect(),
        }
    }
}

impl From<chatshell_agent_core::store::reply::ReplyToolCall> for StoredToolCall {
    fn from(c: chatshell_agent_core::store::reply::ReplyToolCall) -> Self {
        Self {
            id: c.id,
            call_id: c.call_id,
            tool_name: c.tool_name,
            tool_input: c.tool_input,
            tool_output: c.tool_output,
            status: c.status,
            error: c.error,
            duration_ms: c.duration_ms,
            display_order: c.display_order,
            completed_at: c.completed_at,
        }
    }
}

impl From<StoredToolCall> for chatshell_agent_core::store::reply::ReplyToolCall {
    fn from(c: StoredToolCall) -> Self {
        Self {
            id: c.id,
            call_id: c.call_id,
            tool_name: c.tool_name,
            tool_input: c.tool_input,
            tool_output: c.tool_output,
            status: c.status,
            error: c.error,
            duration_ms: c.duration_ms,
            display_order: c.display_order,
            completed_at: c.completed_at,
        }
    }
}

impl From<chatshell_agent_core::store::reply::ProcessSegment> for StoredProcessText {
    fn from(s: chatshell_agent_core::store::reply::ProcessSegment) -> Self {
        Self {
            id: s.id,
            content: s.content,
            display_order: s.display_order,
        }
    }
}

impl From<StoredProcessText> for chatshell_agent_core::store::reply::ProcessSegment {
    fn from(s: StoredProcessText) -> Self {
        Self {
            id: s.id,
            content: s.content,
            display_order: s.display_order,
        }
    }
}

/// A file attached to a message.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredMessageFile {
    /// The attachment link's id.
    pub id: String,
    pub message_id: String,
    pub file_id: String,
    pub file_name: String,
    pub mime_type: String,
    pub file_size: i64,
    /// Where this device keeps the bytes; `None` when it holds none.
    pub storage_path: Option<String>,
    pub content_hash: Option<String>,
}

impl From<chatshell_agent_core::store::message_files::MessageFile> for StoredMessageFile {
    fn from(f: chatshell_agent_core::store::message_files::MessageFile) -> Self {
        Self {
            id: f.id,
            message_id: f.message_id,
            file_id: f.file_id,
            file_name: f.file_name,
            mime_type: f.mime_type,
            file_size: f.file_size,
            storage_path: f.storage_path,
            content_hash: f.content_hash,
        }
    }
}

/// A file to attach; the host already wrote its bytes (or holds none).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct NewAttachedFile {
    /// Chosen by the host, which names the stored bytes after it.
    pub file_id: String,
    pub file_name: String,
    pub mime_type: String,
    pub file_size: i64,
    /// Empty when the bytes could not be stored.
    pub storage_path: String,
    pub content_hash: Option<String>,
}

/// A live file row with a content hash (a blob sync can ship).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct HashedFileRecord {
    pub file_id: String,
    pub storage_path: Option<String>,
    pub content_hash: String,
    pub file_size: i64,
}

/// An attachment that carries bytes somewhere (blob prefetch).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct AttachmentRefRecord {
    pub message_id: String,
    pub content_hash: String,
    pub file_size: i64,
}

/// A conversation's settings row, column for column (JSON columns as text).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredConversationSettings {
    pub conversation_id: String,
    pub use_provider_defaults: Option<bool>,
    pub use_custom_parameters: Option<bool>,
    pub parameter_overrides: Option<String>,
    pub context_message_count: Option<i32>,
    pub selected_preset_id: Option<String>,
    pub system_prompt_mode: Option<String>,
    pub selected_system_prompt_id: Option<String>,
    pub custom_system_prompt: Option<String>,
    pub user_prompt_mode: Option<String>,
    pub selected_user_prompt_id: Option<String>,
    pub custom_user_prompt: Option<String>,
    pub enabled_mcp_server_ids: Option<String>,
    pub enabled_skill_ids: Option<String>,
    pub working_directory: Option<String>,
    pub permission_mode: Option<String>,
    /// `off` | `low` | `medium` | `high`; `None`: the parameters decide.
    #[uniffi(default)]
    pub reasoning_level: Option<String>,
    pub updated_at: String,
}

impl From<chatshell_agent_core::store::settings_rows::SettingsRow> for StoredConversationSettings {
    fn from(r: chatshell_agent_core::store::settings_rows::SettingsRow) -> Self {
        Self {
            conversation_id: r.conversation_id,
            use_provider_defaults: r.use_provider_defaults,
            use_custom_parameters: r.use_custom_parameters,
            parameter_overrides: r.parameter_overrides,
            context_message_count: r.context_message_count,
            selected_preset_id: r.selected_preset_id,
            system_prompt_mode: r.system_prompt_mode,
            selected_system_prompt_id: r.selected_system_prompt_id,
            custom_system_prompt: r.custom_system_prompt,
            user_prompt_mode: r.user_prompt_mode,
            selected_user_prompt_id: r.selected_user_prompt_id,
            custom_user_prompt: r.custom_user_prompt,
            enabled_mcp_server_ids: r.enabled_mcp_server_ids,
            enabled_skill_ids: r.enabled_skill_ids,
            working_directory: r.working_directory,
            permission_mode: r.permission_mode,
            reasoning_level: r.reasoning_level,
            updated_at: r.updated_at,
        }
    }
}

/// What a turn sends besides the messages, resolved by the core from the
/// conversation's settings and the active assistant (see
/// `ChatShellStore::turn_settings`).
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct TurnSettings {
    /// `None` sends no system prompt.
    pub system_prompt: Option<String>,
    /// The assistant's user prompt, unless the conversation picked its own.
    pub user_prompt: Option<String>,
    /// All `None` when the provider's defaults apply.
    pub temperature: Option<f64>,
    pub max_tokens: Option<i64>,
    pub top_p: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    /// Provider-specific request fields as a JSON object.
    pub additional_params_json: Option<String>,
    /// The conversation's reasoning level, whatever the parameter source;
    /// pass it on as `SamplingParameters.reasoning_level`.
    pub reasoning_level: Option<crate::ReasoningLevel>,
}

impl From<chatshell_agent_core::store::turn_settings::TurnSettings> for TurnSettings {
    fn from(t: chatshell_agent_core::store::turn_settings::TurnSettings) -> Self {
        let p = t.parameters;
        Self {
            system_prompt: t.system_prompt,
            user_prompt: t.user_prompt,
            temperature: p.temperature,
            max_tokens: p.max_tokens,
            top_p: p.top_p,
            frequency_penalty: p.frequency_penalty,
            presence_penalty: p.presence_penalty,
            additional_params_json: p.additional_params.map(|v| v.to_string()),
            reasoning_level: t.reasoning_level.map(Into::into),
        }
    }
}

/// What a turn offers the model, resolved by the core from the
/// conversation's selections and the active assistant (see
/// `ChatShellStore::turn_tools`).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TurnToolSelection {
    /// Builtin tool ids (`builtin-*`) the turn offers.
    pub builtin_tool_ids: Vec<String>,
    /// The same tools by their model-facing names (`web_search`, ...).
    pub tool_names: Vec<String>,
    /// MCP servers the turn connects (`TurnRequest.mcp_server_ids`).
    pub mcp_server_ids: Vec<String>,
    /// Skills in the turn's catalog (`TurnRequest.skill_ids`).
    pub skill_ids: Vec<String>,
    /// Names of skills left out because they need a tool this device lacks.
    pub unsupported_skills: Vec<String>,
}

impl From<chatshell_agent_core::store::turn_tools::TurnTools> for TurnToolSelection {
    fn from(t: chatshell_agent_core::store::turn_tools::TurnTools) -> Self {
        Self {
            tool_names: t
                .builtin_tool_ids
                .iter()
                .filter_map(|id| chatshell_agent_core::store::tools::mobile_tool_name(id))
                .map(str::to_string)
                .collect(),
            builtin_tool_ids: t.builtin_tool_ids,
            mcp_server_ids: t.mcp_server_ids,
            skill_ids: t.skill_ids,
            unsupported_skills: t.unsupported_skills,
        }
    }
}

/// A conversation's compaction: the model's view replaces everything before
/// `first_kept_message_id` with the summary (or the snapcompact archive).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredCompaction {
    pub id: String,
    pub conversation_id: String,
    pub summary: String,
    pub first_kept_message_id: String,
    pub tokens_before: i64,
    /// `soft` or `snapcompact`.
    pub method: String,
    pub archive_json: Option<String>,
    pub created_at: String,
}

/// A `tools` row (an MCP server, or a builtin tool), column for column.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredTool {
    pub id: String,
    pub name: String,
    pub tool_type: String,
    pub endpoint: Option<String>,
    /// JSON object: transport settings, `oauth_metadata`, ...
    pub config: Option<String>,
    pub description: Option<String>,
    pub is_enabled: Option<bool>,
    /// The token sealed under the device master key.
    pub auth_token: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

impl From<chatshell_agent_core::store::tool_rows::ToolRow> for StoredTool {
    fn from(r: chatshell_agent_core::store::tool_rows::ToolRow) -> Self {
        Self {
            id: r.id,
            name: r.name,
            tool_type: r.tool_type,
            endpoint: r.endpoint,
            config: r.config,
            description: r.description,
            is_enabled: r.is_enabled,
            auth_token: r.auth_token,
            created_at: r.created_at,
            updated_at: r.updated_at,
        }
    }
}

impl From<StoredTool> for chatshell_agent_core::store::tool_rows::ToolRow {
    fn from(r: StoredTool) -> Self {
        Self {
            id: r.id,
            name: r.name,
            tool_type: r.tool_type,
            endpoint: r.endpoint,
            config: r.config,
            description: r.description,
            is_enabled: r.is_enabled,
            auth_token: r.auth_token,
            created_at: r.created_at,
            updated_at: r.updated_at,
        }
    }
}

/// A `providers` row, column for column.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredProvider {
    pub id: String,
    pub name: String,
    pub provider_type: String,
    /// The key sealed under the synced master key.
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub api_style: Option<String>,
    pub description: Option<String>,
    pub is_enabled: Option<bool>,
    pub created_at: String,
    pub updated_at: String,
}

impl From<chatshell_agent_core::store::catalog_rows::ProviderRow> for StoredProvider {
    fn from(r: chatshell_agent_core::store::catalog_rows::ProviderRow) -> Self {
        Self {
            id: r.id,
            name: r.name,
            provider_type: r.provider_type,
            api_key: r.api_key,
            base_url: r.base_url,
            api_style: r.api_style,
            description: r.description,
            is_enabled: r.is_enabled,
            created_at: r.created_at,
            updated_at: r.updated_at,
        }
    }
}

impl From<StoredProvider> for chatshell_agent_core::store::catalog_rows::ProviderRow {
    fn from(r: StoredProvider) -> Self {
        Self {
            id: r.id,
            name: r.name,
            provider_type: r.provider_type,
            api_key: r.api_key,
            base_url: r.base_url,
            api_style: r.api_style,
            description: r.description,
            is_enabled: r.is_enabled,
            created_at: r.created_at,
            updated_at: r.updated_at,
        }
    }
}

/// A `models` row, column for column.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredModel {
    pub id: String,
    pub name: String,
    pub provider_id: String,
    pub model_id: String,
    pub description: Option<String>,
    pub is_starred: Option<bool>,
    pub is_deleted: Option<bool>,
    pub created_at: String,
    pub updated_at: String,
    pub deleted_at: Option<String>,
}

impl From<chatshell_agent_core::store::catalog_rows::ModelRow> for StoredModel {
    fn from(r: chatshell_agent_core::store::catalog_rows::ModelRow) -> Self {
        Self {
            id: r.id,
            name: r.name,
            provider_id: r.provider_id,
            model_id: r.model_id,
            description: r.description,
            is_starred: r.is_starred,
            is_deleted: r.is_deleted,
            created_at: r.created_at,
            updated_at: r.updated_at,
            deleted_at: r.deleted_at,
        }
    }
}

impl From<StoredModel> for chatshell_agent_core::store::catalog_rows::ModelRow {
    fn from(r: StoredModel) -> Self {
        Self {
            id: r.id,
            name: r.name,
            provider_id: r.provider_id,
            model_id: r.model_id,
            description: r.description,
            is_starred: r.is_starred,
            is_deleted: r.is_deleted,
            created_at: r.created_at,
            updated_at: r.updated_at,
            deleted_at: r.deleted_at,
        }
    }
}

/// A `prompts` row, column for column.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct StoredPrompt {
    pub id: String,
    pub name: String,
    pub content: String,
    pub description: Option<String>,
    pub category: Option<String>,
    pub is_system: Option<bool>,
    pub is_starred: Option<bool>,
    pub created_at: String,
    pub updated_at: String,
}

impl From<chatshell_agent_core::store::library_rows::PromptRow> for StoredPrompt {
    fn from(r: chatshell_agent_core::store::library_rows::PromptRow) -> Self {
        Self {
            id: r.id,
            name: r.name,
            content: r.content,
            description: r.description,
            category: r.category,
            is_system: r.is_system,
            is_starred: r.is_starred,
            created_at: r.created_at,
            updated_at: r.updated_at,
        }
    }
}

impl From<StoredPrompt> for chatshell_agent_core::store::library_rows::PromptRow {
    fn from(r: StoredPrompt) -> Self {
        Self {
            id: r.id,
            name: r.name,
            content: r.content,
            description: r.description,
            category: r.category,
            is_system: r.is_system,
            is_starred: r.is_starred,
            created_at: r.created_at,
            updated_at: r.updated_at,
        }
    }
}

/// A `model_parameter_presets` row, column for column.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct StoredPreset {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<i64>,
    pub top_p: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub additional_params: Option<String>,
    pub is_system: Option<bool>,
    pub is_default: Option<bool>,
    pub created_at: String,
    pub updated_at: String,
    pub deleted_at: Option<String>,
}

impl From<chatshell_agent_core::store::library_rows::PresetRow> for StoredPreset {
    fn from(r: chatshell_agent_core::store::library_rows::PresetRow) -> Self {
        Self {
            id: r.id,
            name: r.name,
            description: r.description,
            temperature: r.temperature,
            max_tokens: r.max_tokens,
            top_p: r.top_p,
            frequency_penalty: r.frequency_penalty,
            presence_penalty: r.presence_penalty,
            additional_params: r.additional_params,
            is_system: r.is_system,
            is_default: r.is_default,
            created_at: r.created_at,
            updated_at: r.updated_at,
            deleted_at: r.deleted_at,
        }
    }
}

impl From<StoredPreset> for chatshell_agent_core::store::library_rows::PresetRow {
    fn from(r: StoredPreset) -> Self {
        Self {
            id: r.id,
            name: r.name,
            description: r.description,
            temperature: r.temperature,
            max_tokens: r.max_tokens,
            top_p: r.top_p,
            frequency_penalty: r.frequency_penalty,
            presence_penalty: r.presence_penalty,
            additional_params: r.additional_params,
            is_system: r.is_system,
            is_default: r.is_default,
            created_at: r.created_at,
            updated_at: r.updated_at,
            deleted_at: r.deleted_at,
        }
    }
}

/// An `assistants` row, column for column.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredAssistant {
    pub id: String,
    pub name: String,
    pub role: Option<String>,
    pub description: Option<String>,
    pub system_prompt: String,
    pub user_prompt: Option<String>,
    pub model_id: String,
    pub model_parameter_preset_id: Option<String>,
    pub avatar_type: Option<String>,
    pub avatar_bg: Option<String>,
    pub avatar_text: Option<String>,
    pub avatar_image_path: Option<String>,
    pub avatar_image_url: Option<String>,
    pub group_name: Option<String>,
    pub is_starred: Option<bool>,
    pub created_at: String,
    pub updated_at: String,
}

impl From<chatshell_agent_core::store::assistant_rows::AssistantRow> for StoredAssistant {
    fn from(r: chatshell_agent_core::store::assistant_rows::AssistantRow) -> Self {
        Self {
            id: r.id,
            name: r.name,
            role: r.role,
            description: r.description,
            system_prompt: r.system_prompt,
            user_prompt: r.user_prompt,
            model_id: r.model_id,
            model_parameter_preset_id: r.model_parameter_preset_id,
            avatar_type: r.avatar_type,
            avatar_bg: r.avatar_bg,
            avatar_text: r.avatar_text,
            avatar_image_path: r.avatar_image_path,
            avatar_image_url: r.avatar_image_url,
            group_name: r.group_name,
            is_starred: r.is_starred,
            created_at: r.created_at,
            updated_at: r.updated_at,
        }
    }
}

impl From<StoredAssistant> for chatshell_agent_core::store::assistant_rows::AssistantRow {
    fn from(r: StoredAssistant) -> Self {
        Self {
            id: r.id,
            name: r.name,
            role: r.role,
            description: r.description,
            system_prompt: r.system_prompt,
            user_prompt: r.user_prompt,
            model_id: r.model_id,
            model_parameter_preset_id: r.model_parameter_preset_id,
            avatar_type: r.avatar_type,
            avatar_bg: r.avatar_bg,
            avatar_text: r.avatar_text,
            avatar_image_path: r.avatar_image_path,
            avatar_image_url: r.avatar_image_url,
            group_name: r.group_name,
            is_starred: r.is_starred,
            created_at: r.created_at,
            updated_at: r.updated_at,
        }
    }
}

/// What a requested conversation title is made from (desktop's
/// `generate_conversation_title_manually`).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TitleSource {
    /// The user message to title, chosen by core `conversation_title::source_message`.
    pub user_message: String,
    /// The `models` row the conversation runs on: its latest model or
    /// assistant participant (an assistant's bound model), else the sender of
    /// its latest reply. `None` when it has neither.
    pub model_row_id: Option<String>,
}

/// A `conversation_participants` row, column for column.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredParticipant {
    pub id: String,
    pub conversation_id: String,
    pub participant_type: String,
    pub participant_id: Option<String>,
    pub display_name: Option<String>,
    pub role: Option<String>,
    pub status: Option<String>,
    pub joined_at: String,
    pub left_at: Option<String>,
    pub last_read_at: Option<String>,
    pub metadata: Option<String>,
    pub updated_at: String,
    pub deleted_at: Option<String>,
}

impl From<chatshell_agent_core::store::participant_rows::ParticipantRow> for StoredParticipant {
    fn from(r: chatshell_agent_core::store::participant_rows::ParticipantRow) -> Self {
        Self {
            id: r.id,
            conversation_id: r.conversation_id,
            participant_type: r.participant_type,
            participant_id: r.participant_id,
            display_name: r.display_name,
            role: r.role,
            status: r.status,
            joined_at: r.joined_at,
            left_at: r.left_at,
            last_read_at: r.last_read_at,
            metadata: r.metadata,
            updated_at: r.updated_at,
            deleted_at: r.deleted_at,
        }
    }
}

/// An active model or assistant participant with its avatar sources: the live assistant persona, or the model row (a deleted model keeps its name).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredAgentAvatar {
    pub conversation_id: String,
    pub participant_type: String,
    pub participant_id: Option<String>,
    pub display_name: Option<String>,
    pub metadata: Option<String>,
    pub assistant_name: Option<String>,
    pub assistant_avatar_type: Option<String>,
    pub assistant_avatar_bg: Option<String>,
    pub assistant_avatar_text: Option<String>,
    pub assistant_avatar_image_path: Option<String>,
    pub assistant_avatar_image_url: Option<String>,
    pub model_id: Option<String>,
    pub model_name: Option<String>,
    pub model_live: bool,
}

impl From<chatshell_agent_core::store::participant_rows::AgentAvatarRow> for StoredAgentAvatar {
    fn from(r: chatshell_agent_core::store::participant_rows::AgentAvatarRow) -> Self {
        Self {
            conversation_id: r.conversation_id,
            participant_type: r.participant_type,
            participant_id: r.participant_id,
            display_name: r.display_name,
            metadata: r.metadata,
            assistant_name: r.assistant_name,
            assistant_avatar_type: r.assistant_avatar_type,
            assistant_avatar_bg: r.assistant_avatar_bg,
            assistant_avatar_text: r.assistant_avatar_text,
            assistant_avatar_image_path: r.assistant_avatar_image_path,
            assistant_avatar_image_url: r.assistant_avatar_image_url,
            model_id: r.model_id,
            model_name: r.model_name,
            model_live: r.model_live,
        }
    }
}

/// A `skills` row, column for column (required tools and the files
/// manifest as JSON text).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct StoredSkill {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub source: String,
    pub path: String,
    pub icon: Option<String>,
    pub required_tool_ids: Option<String>,
    pub allow_model_invocation: Option<bool>,
    pub allow_user_invocation: Option<bool>,
    pub content_hash: Option<String>,
    pub cached_instructions: Option<String>,
    pub is_enabled: Option<bool>,
    pub files_manifest: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub deleted_at: Option<String>,
}

impl From<chatshell_agent_core::store::skill_rows::SkillRow> for StoredSkill {
    fn from(r: chatshell_agent_core::store::skill_rows::SkillRow) -> Self {
        Self {
            id: r.id,
            name: r.name,
            description: r.description,
            source: r.source,
            path: r.path,
            icon: r.icon,
            required_tool_ids: r.required_tool_ids,
            allow_model_invocation: r.allow_model_invocation,
            allow_user_invocation: r.allow_user_invocation,
            content_hash: r.content_hash,
            cached_instructions: r.cached_instructions,
            is_enabled: r.is_enabled,
            files_manifest: r.files_manifest,
            created_at: r.created_at,
            updated_at: r.updated_at,
            deleted_at: r.deleted_at,
        }
    }
}

impl From<StoredSkill> for chatshell_agent_core::store::skill_rows::SkillRow {
    fn from(r: StoredSkill) -> Self {
        Self {
            id: r.id,
            name: r.name,
            description: r.description,
            source: r.source,
            path: r.path,
            icon: r.icon,
            required_tool_ids: r.required_tool_ids,
            allow_model_invocation: r.allow_model_invocation,
            allow_user_invocation: r.allow_user_invocation,
            content_hash: r.content_hash,
            cached_instructions: r.cached_instructions,
            is_enabled: r.is_enabled,
            files_manifest: r.files_manifest,
            created_at: r.created_at,
            updated_at: r.updated_at,
            deleted_at: r.deleted_at,
        }
    }
}

/// What a conversation without its own selections starts from.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct GlobalSelections {
    /// Enabled tools: MCP servers by name, then builtin tools (the
    /// conversation settings' `enabled_mcp_server_ids` holds both).
    pub mcp_server_ids: Vec<String>,
    /// Enabled skills, by name.
    pub skill_ids: Vec<String>,
}

/// One value as SQLite stored it.
#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum SqlValue {
    Null,
    Integer { value: i64 },
    Real { value: f64 },
    Text { value: String },
    Blob { value: Vec<u8> },
}

impl From<chatshell_agent_core::store::raw_sql::SqlValue> for SqlValue {
    fn from(v: chatshell_agent_core::store::raw_sql::SqlValue) -> Self {
        use chatshell_agent_core::store::raw_sql::SqlValue as V;
        match v {
            V::Null => Self::Null,
            V::Integer(value) => Self::Integer { value },
            V::Real(value) => Self::Real { value },
            V::Text(value) => Self::Text { value },
            V::Blob(value) => Self::Blob { value },
        }
    }
}

/// One column of a `query_sql` row.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct SqlColumn {
    pub name: String,
    pub value: SqlValue,
}

/// What a recording left in the store.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct RecordedReplyInfo {
    /// The turn produced nothing and the placeholder is gone.
    pub discarded: bool,
    pub tokens: Option<i64>,
    /// The reply's row could not be written: nothing of the turn was saved.
    pub error: Option<String>,
}

impl ReplyRecording {
    /// The core recorder, for the session to drive. `None` once taken.
    pub(crate) fn take(
        &self,
    ) -> Option<chatshell_agent_core::conversation::recorder::TurnRecorder> {
        self.recorder.lock().unwrap().take()
    }

    /// The reply's last write is done (the first report wins).
    pub(crate) fn mark_saved(&self, info: RecordedReplyInfo) {
        self.saved.send_if_modified(|slot| {
            if slot.is_some() {
                return false;
            }
            *slot = Some(info);
            true
        });
    }
}

#[uniffi::export]
impl ReplyRecording {
    /// Save one event of a turn that runs outside the session (a test's
    /// stand-in loop). Blocks while it writes. Ignored once the recording
    /// went to a session or finished.
    pub fn record(&self, event: crate::session::TurnEvent) {
        let Some(event) = event.request_event() else {
            return;
        };
        let Some(mut recorder) = self.take() else {
            return;
        };
        let recorder = blocking(async move {
            recorder.record(&event).await;
            Ok(recorder)
        });
        if let Ok(recorder) = recorder {
            *self.recorder.lock().unwrap() = Some(recorder);
        }
    }

    /// End a turn that ran outside the session with its terminal event
    /// (`Finished` or `Failed`). Blocks while it writes.
    pub fn finish(&self, terminal: crate::session::TurnEvent) -> RecordedReplyInfo {
        let Some(recorder) = self.take() else {
            return RecordedReplyInfo {
                discarded: false,
                tokens: None,
                error: None,
            };
        };
        let result = terminal.turn_result();
        let stopped = matches!(
            terminal,
            crate::session::TurnEvent::Failed {
                kind: crate::session::TurnFailureKind::Cancelled,
                ..
            }
        );
        let recorded = blocking(async move {
            let end = match &result {
                Some(result) => {
                    chatshell_agent_core::conversation::recorder::TurnEnd::Settled(result)
                }
                None if stopped => chatshell_agent_core::conversation::recorder::TurnEnd::Stopped,
                None => chatshell_agent_core::conversation::recorder::TurnEnd::Failed,
            };
            Ok(recorder.finish(end).await)
        });
        let info = match recorded {
            Ok(recorded) => RecordedReplyInfo {
                discarded: recorded.discarded,
                tokens: recorded.tokens,
                error: recorded.error,
            },
            Err(error) => RecordedReplyInfo {
                discarded: false,
                tokens: None,
                error: Some(error.to_string()),
            },
        };
        self.mark_saved(info.clone());
        info
    }

    /// Wait until the reply's last write is done, at most `timeout_ms`;
    /// `None` on timeout. A stopped turn's events end before the core
    /// saved it: a host showing the saved reply waits here first. Blocks
    /// the calling thread (call it off the UI thread); a plain call rather
    /// than an async one, so no foreign continuation is involved.
    pub fn saved(&self, timeout_ms: u64) -> Option<RecordedReplyInfo> {
        let mut rx = self.saved.subscribe();
        let wait = async move {
            loop {
                if let Some(info) = rx.borrow_and_update().clone() {
                    return Some(info);
                }
                if rx.changed().await.is_err() {
                    return None;
                }
            }
        };
        blocking(async move {
            Ok(
                tokio::time::timeout(std::time::Duration::from_millis(timeout_ms), wait)
                    .await
                    .ok()
                    .flatten(),
            )
        })
        .ok()
        .flatten()
    }
}

impl ChatShellStore {
    /// A recording whose writes refresh this store's subscriptions.
    fn recording(
        &self,
        recorder: chatshell_agent_core::conversation::recorder::TurnRecorder,
    ) -> Arc<ReplyRecording> {
        let db = self.db.clone();
        let hub = self.hub.clone();
        let recorder = recorder.on_change(Arc::new(move |conversation_id: &str| {
            refresh(&db, &hub, Change::Messages(conversation_id.to_string()))
        }));
        Arc::new(ReplyRecording {
            recorder: Mutex::new(Some(recorder)),
            saved: tokio::sync::watch::channel(None).0,
        })
    }

    #[cfg(test)]
    pub(crate) fn database(&self) -> Database {
        self.db.clone()
    }

    fn changed(&self, change: Change) {
        refresh(&self.db, &self.hub, change);
    }

    fn subscribe(&self, listener: Listener) -> Arc<StoreSubscription> {
        let (id, listener) = self.hub.add(listener);
        // The first delivery is the current state.
        let db = self.db.clone();
        RUNTIME.spawn(async move { deliver(&db, &listener).await });
        Arc::new(StoreSubscription {
            id,
            hub: Arc::downgrade(&self.hub),
        })
    }
}

#[uniffi::export]
impl ChatShellStore {
    // ---- Subscriptions ----

    /// The conversation list, now and after every change.
    pub fn observe_conversations(
        &self,
        listener: Arc<dyn ConversationsListener>,
    ) -> Arc<StoreSubscription> {
        self.subscribe(Listener::Conversations(listener))
    }

    /// A conversation's active path, now and after every change to it.
    pub fn observe_messages(
        &self,
        conversation_id: String,
        listener: Arc<dyn MessagesListener>,
    ) -> Arc<StoreSubscription> {
        self.subscribe(Listener::Messages(conversation_id, listener))
    }

    /// Every active model and assistant participant with its avatar
    /// sources, now and after every change to participants, assistants or
    /// models.
    pub fn observe_agent_avatars(
        &self,
        listener: Arc<dyn AgentAvatarsListener>,
    ) -> Arc<StoreSubscription> {
        self.subscribe(Listener::AgentAvatars(listener))
    }

    /// Something outside this store changed the file (a sync merge):
    /// refresh every subscription.
    pub fn notify_external_change(&self) {
        self.changed(Change::Everything);
    }

    /// Reclaim attachments of deleted messages: tombstone `files` rows no
    /// live message links (after a day), then delete blobs in `files_dir`
    /// that no live row names (after an hour). Blocks while it runs; call
    /// it off the main thread at startup.
    pub fn collect_attachment_garbage(&self, files_dir: String) -> AttachmentGarbage {
        let db = self.db.clone();
        let reclaimed = blocking(async move {
            Ok(chatshell_agent_core::store::attachment_gc::run(
                &db,
                std::path::Path::new(&files_dir),
            )
            .await)
        })
        .unwrap_or_default();
        if reclaimed.tombstoned_rows > 0 {
            self.changed(Change::Everything);
        }
        AttachmentGarbage {
            tombstoned_rows: reclaimed.tombstoned_rows,
            removed_blobs: reclaimed.removed_blobs as u64,
        }
    }

    /// Have a turn save its reply into `message_id`, a placeholder created
    /// under the user's message. The turn writes the text, thinking, tool
    /// calls and text between them as it runs, restamps the reply when it
    /// ends, and removes the placeholder when it produced nothing.
    pub fn record_reply(&self, message_id: String) -> Arc<ReplyRecording> {
        self.recording(
            chatshell_agent_core::conversation::recorder::TurnRecorder::new(
                self.db.clone(),
                message_id,
            ),
        )
    }

    /// [`ChatShellStore::record_reply`] for a reply that does not exist yet:
    /// the turn writes `reply` (its id, the user message it answers as
    /// `parent_id`, its sender) on its first output, so a turn that fails
    /// before any output leaves no row at all.
    pub fn record_new_reply(&self, reply: NewMessage) -> Result<Arc<ReplyRecording>, StoreError> {
        let parent_id = reply.parent_id.ok_or_else(|| StoreError::Failed {
            message: "a new reply needs the user message it answers".to_string(),
        })?;
        Ok(self.recording(
            chatshell_agent_core::conversation::recorder::TurnRecorder::new_reply(
                self.db.clone(),
                chatshell_agent_core::conversation::recorder::NewReply {
                    id: reply.id.unwrap_or_else(|| uuid::Uuid::now_v7().to_string()),
                    conversation_id: reply.conversation_id,
                    parent_id,
                    sender_type: reply.sender_type,
                    sender_id: reply.sender_id,
                },
            ),
        ))
    }

    /// [`ChatShellStore::record_reply`] for a turn that continues
    /// `message_id`, a saved reply that was cut off: the turn's thinking,
    /// text and tool calls are appended after what the reply holds, and
    /// the reply is kept even when the turn adds nothing.
    pub fn record_continued_reply(
        &self,
        message_id: String,
    ) -> Result<Arc<ReplyRecording>, StoreError> {
        let db = self.db.clone();
        let recorder = blocking(async move {
            chatshell_agent_core::conversation::recorder::TurnRecorder::continuing(db, message_id)
                .await
        })?;
        Ok(self.recording(recorder))
    }

    /// What a turn continuing `reply_id` sends after the user message the
    /// reply answers: the reply as saved (tool calls, their results, its
    /// text), then a note to carry on unless it ends on finished tool
    /// results. Build the request as for a retry of that user message
    /// (`request_history`, then the user message), append these, and record
    /// with `record_continued_reply`.
    pub fn continuation(&self, reply_id: String) -> Result<Vec<crate::ChatMessage>, StoreError> {
        let db = self.db.clone();
        let continuation = blocking(async move {
            chatshell_agent_core::request_history::continuation(&db, &reply_id).await
        })?;
        Ok(continuation.messages.into_iter().map(Into::into).collect())
    }

    // ---- Process steps ----

    /// The saved process (tool calls, thinking, text between tool calls) of
    /// every live message of a conversation that has one, by message id.
    pub fn message_steps(
        &self,
        conversation_id: String,
    ) -> Result<HashMap<String, MessageSteps>, StoreError> {
        let db = self.db.clone();
        let steps = blocking(async move { db.conversation_steps(&conversation_id).await })?;
        Ok(steps.into_iter().map(|(id, s)| (id, s.into())).collect())
    }

    /// One message's saved process (empty when it has none).
    pub fn steps_of_message(&self, message_id: String) -> Result<MessageSteps, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.message_steps(&message_id).await })?.into())
    }

    /// Insert or update one tool call of a live message (a turn records
    /// its own; this is for imports and fixtures).
    pub fn put_tool_call(
        &self,
        message_id: String,
        call: StoredToolCall,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.put_reply_tool_call(&message_id, &call.into()).await })
    }

    /// Make `thinking` and `content_blocks` the message's live process text
    /// (others are tombstoned).
    pub fn replace_process_text(
        &self,
        message_id: String,
        thinking: Vec<StoredProcessText>,
        content_blocks: Vec<StoredProcessText>,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move {
            let thinking: Vec<_> = thinking.into_iter().map(Into::into).collect();
            let blocks: Vec<_> = content_blocks.into_iter().map(Into::into).collect();
            db.replace_reply_process_text(&message_id, &thinking, &blocks)
                .await
        })
    }

    // ---- Files ----

    /// A live message's files, in display order.
    pub fn message_files(&self, message_id: String) -> Result<Vec<StoredMessageFile>, StoreError> {
        let db = self.db.clone();
        let files = blocking(async move { db.message_files(&message_id).await })?;
        Ok(files.into_iter().map(Into::into).collect())
    }

    /// The files of every live message of a conversation, each message's in
    /// display order.
    pub fn conversation_files(
        &self,
        conversation_id: String,
    ) -> Result<Vec<StoredMessageFile>, StoreError> {
        let db = self.db.clone();
        let files = blocking(async move { db.conversation_files(&conversation_id).await })?;
        Ok(files.into_iter().map(Into::into).collect())
    }

    /// Attach files to a live message, after its current ones (one
    /// transaction).
    pub fn attach_files(
        &self,
        message_id: String,
        files: Vec<NewAttachedFile>,
    ) -> Result<Vec<StoredMessageFile>, StoreError> {
        let db = self.db.clone();
        let stored = blocking(async move {
            let files: Vec<_> = files
                .into_iter()
                .map(
                    |f| chatshell_agent_core::store::message_files::NewMessageFile {
                        file_id: f.file_id,
                        file_name: f.file_name,
                        mime_type: f.mime_type,
                        file_size: f.file_size,
                        storage_path: f.storage_path,
                        content_hash: f.content_hash,
                    },
                )
                .collect();
            db.attach_files(&message_id, &files).await
        })?;
        Ok(stored.into_iter().map(Into::into).collect())
    }

    /// Attach the live files of `source_id` to `target_id` too (resend),
    /// sharing the file rows; one transaction.
    pub fn copy_message_files(
        &self,
        source_id: String,
        target_id: String,
    ) -> Result<Vec<StoredMessageFile>, StoreError> {
        let db = self.db.clone();
        let copied = blocking(async move { db.copy_message_files(&source_id, &target_id).await })?;
        Ok(copied.into_iter().map(Into::into).collect())
    }

    /// Live file rows with a content hash (blob upload candidates).
    pub fn hashed_files(&self) -> Result<Vec<HashedFileRecord>, StoreError> {
        let db = self.db.clone();
        let files = blocking(async move { db.hashed_files().await })?;
        Ok(files
            .into_iter()
            .map(|f| HashedFileRecord {
                file_id: f.file_id,
                storage_path: f.storage_path,
                content_hash: f.content_hash,
                file_size: f.file_size,
            })
            .collect())
    }

    /// A conversation's attachments that carry bytes somewhere, newest
    /// message first.
    pub fn attachment_refs(
        &self,
        conversation_id: String,
    ) -> Result<Vec<AttachmentRefRecord>, StoreError> {
        let db = self.db.clone();
        let refs = blocking(async move { db.attachment_refs(&conversation_id).await })?;
        Ok(refs
            .into_iter()
            .map(|r| AttachmentRefRecord {
                message_id: r.message_id,
                content_hash: r.content_hash,
                file_size: r.file_size,
            })
            .collect())
    }

    /// Where this device now keeps a file's bytes (a fetched blob).
    pub fn set_file_storage_path(
        &self,
        file_id: String,
        storage_path: String,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.set_file_storage_path(&file_id, &storage_path).await })
    }

    // ---- Conversation settings ----

    /// The conversation's live settings row, if it has one.
    pub fn conversation_settings(
        &self,
        conversation_id: String,
    ) -> Result<Option<StoredConversationSettings>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.settings_row(&conversation_id).await })?.map(Into::into))
    }

    /// The prompts and parameters a turn in this conversation sends with
    /// `assistant_id` active. The one precedence every host uses.
    pub fn turn_settings(
        &self,
        conversation_id: String,
        assistant_id: Option<String>,
    ) -> Result<TurnSettings, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move {
            db.turn_settings(&conversation_id, assistant_id.as_deref())
                .await
        })?
        .into())
    }

    /// What a turn in this conversation offers with `assistant_id` active:
    /// the one rule every host uses. The phones run the mobile builtins
    /// (`supported_tool_ids`, desktop ids); a skill is available when its
    /// instructions are cached here. `supports_tool_use == Some(false)`
    /// (the model cannot call tools) offers nothing.
    pub fn turn_tools(
        &self,
        conversation_id: String,
        assistant_id: Option<String>,
        supported_tool_ids: Vec<String>,
        supports_tool_use: Option<bool>,
    ) -> Result<TurnToolSelection, StoreError> {
        use chatshell_agent_core::store::turn_tools::ToolSupport;
        use chatshell_agent_core::tools::skill::SkillCatalogEntry;
        let db = self.db.clone();
        Ok(blocking(async move {
            db.turn_tools(
                &conversation_id,
                assistant_id.as_deref(),
                ToolSupport {
                    builtin_tool_ids: Some(&supported_tool_ids),
                    supports_tool_use,
                },
                |skill| SkillCatalogEntry::stored(skill).is_some(),
            )
            .await
        })?
        .into())
    }

    /// A draft's first write: `settings` become the conversation's row when
    /// it has none; an existing live row is kept as it is.
    pub fn insert_conversation_settings(
        &self,
        settings: StoredConversationSettings,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move {
            let row = chatshell_agent_core::store::settings_rows::SettingsRow {
                conversation_id: settings.conversation_id,
                use_provider_defaults: settings.use_provider_defaults,
                use_custom_parameters: settings.use_custom_parameters,
                parameter_overrides: settings.parameter_overrides,
                context_message_count: settings.context_message_count,
                selected_preset_id: settings.selected_preset_id,
                system_prompt_mode: settings.system_prompt_mode,
                selected_system_prompt_id: settings.selected_system_prompt_id,
                custom_system_prompt: settings.custom_system_prompt,
                user_prompt_mode: settings.user_prompt_mode,
                selected_user_prompt_id: settings.selected_user_prompt_id,
                custom_user_prompt: settings.custom_user_prompt,
                enabled_mcp_server_ids: settings.enabled_mcp_server_ids,
                enabled_skill_ids: settings.enabled_skill_ids,
                working_directory: settings.working_directory,
                permission_mode: settings.permission_mode,
                reasoning_level: settings.reasoning_level,
                updated_at: settings.updated_at,
            };
            db.insert_settings_row(&row).await
        })
    }

    /// Save the system prompt section. Each save creates the row when the
    /// conversation has none and keeps the other sections.
    pub fn save_system_prompt_settings(
        &self,
        conversation_id: String,
        mode: String,
        selected_prompt_id: Option<String>,
        custom_prompt: Option<String>,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move {
            db.save_system_prompt_section(
                &conversation_id,
                &mode,
                selected_prompt_id.as_deref(),
                custom_prompt.as_deref(),
            )
            .await
        })
    }

    /// Save the parameter source section together.
    pub fn save_parameter_settings(
        &self,
        conversation_id: String,
        use_provider_defaults: bool,
        use_custom_parameters: bool,
        selected_preset_id: Option<String>,
        parameter_overrides: Option<String>,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move {
            db.save_parameters_section(
                &conversation_id,
                use_provider_defaults,
                use_custom_parameters,
                selected_preset_id.as_deref(),
                parameter_overrides.as_deref(),
            )
            .await
        })
    }

    /// Save the MCP server and skill selections (JSON arrays; `None`: no
    /// conversation-level choice).
    pub fn save_selection_settings(
        &self,
        conversation_id: String,
        enabled_mcp_server_ids: Option<String>,
        enabled_skill_ids: Option<String>,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move {
            db.save_selections_section(
                &conversation_id,
                enabled_mcp_server_ids.as_deref(),
                enabled_skill_ids.as_deref(),
            )
            .await
        })
    }

    /// Save the conversation's reasoning level; `None` clears it (the
    /// parameters decide).
    pub fn save_reasoning_level_setting(
        &self,
        conversation_id: String,
        level: Option<crate::ReasoningLevel>,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        let level = level.map(|level| {
            chatshell_agent_core::reasoning_level::ReasoningLevel::from(level).as_str()
        });
        blocking(async move {
            db.save_reasoning_level_section(&conversation_id, level)
                .await
        })
    }

    /// Save the tool-approval mode (`ask` | `auto` | `yolo`).
    pub fn save_permission_mode_setting(
        &self,
        conversation_id: String,
        mode: String,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move {
            db.save_permission_mode_section(&conversation_id, &mode)
                .await
        })
    }

    /// The mode this turn of the conversation runs in: its stored mode,
    /// else the `default_permission_mode` setting, which the turn pins
    /// (only the mode column), so a later change of the default leaves the
    /// conversation alone. Call it once per send, as desktop does.
    pub fn turn_permission_mode(
        &self,
        conversation_id: String,
    ) -> Result<crate::session::ApprovalMode, StoreError> {
        let db = self.db.clone();
        let mode = blocking(async move { Ok(db.turn_permission_mode(&conversation_id).await) })?;
        Ok(mode.into())
    }

    /// The conversation's newest live compaction, if any.
    pub fn latest_compaction(
        &self,
        conversation_id: String,
    ) -> Result<Option<StoredCompaction>, StoreError> {
        let db = self.db.clone();
        let row = blocking(async move { db.latest_active_compaction(&conversation_id).await })?;
        Ok(row.map(|c| StoredCompaction {
            id: c.id,
            conversation_id: c.conversation_id,
            summary: c.summary,
            first_kept_message_id: c.first_kept_message_id,
            tokens_before: c.tokens_before,
            method: c.method,
            archive_json: c.archive_json,
            created_at: c.created_at,
        }))
    }

    // ---- App settings ----

    /// A synced app setting (`settings`); `None` when unset or deleted.
    pub fn setting(&self, key: String) -> Result<Option<String>, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.get_setting(&key).await })
    }

    pub fn set_setting(&self, key: String, value: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.set_setting(&key, &value).await })
    }

    // ---- Tools (MCP servers) ----

    /// Live MCP servers, by name (case ignored).
    pub fn mcp_tools(&self) -> Result<Vec<StoredTool>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.mcp_tool_rows().await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    /// A live tool of any type.
    pub fn tool(&self, id: String) -> Result<Option<StoredTool>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.tool_row(&id).await })?.map(Into::into))
    }

    /// Live tools among `ids`, in `ids` order.
    pub fn tools(&self, ids: Vec<String>) -> Result<Vec<StoredTool>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.tool_rows(&ids).await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    /// Insert or update an MCP server by id (a tombstoned one comes back);
    /// the row keeps its creation time.
    pub fn put_mcp_tool(&self, tool: StoredTool) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.put_mcp_tool_row(&tool.into()).await })
    }

    pub fn set_tool_enabled(&self, id: String, enabled: bool) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.set_tool_row_enabled(&id, enabled).await })
    }

    /// Tombstone a tool with the payload wipe, and its assistant links.
    pub fn delete_tool(&self, id: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.delete_tool_row(&id).await })
    }

    // ---- Providers and models ----

    /// Live providers, oldest first.
    pub fn providers(&self) -> Result<Vec<StoredProvider>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.provider_rows().await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    pub fn provider(&self, id: String) -> Result<Option<StoredProvider>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.provider_row(&id).await })?.map(Into::into))
    }

    /// The oldest live provider of a type.
    pub fn provider_by_type(
        &self,
        provider_type: String,
    ) -> Result<Option<StoredProvider>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.provider_row_by_type(&provider_type).await })?.map(Into::into))
    }

    /// Insert or update a provider by id (a tombstoned one comes back); the
    /// row keeps its creation time.
    pub fn put_provider(&self, provider: StoredProvider) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.put_provider_row(&provider.into()).await })
    }

    /// Tombstone a provider and its models.
    pub fn delete_provider(&self, id: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.delete_provider_row(&id).await })?;
        self.changed(Change::Agents);
        Ok(())
    }

    /// Every model row; `include_deleted` adds tombstones.
    pub fn models(&self, include_deleted: bool) -> Result<Vec<StoredModel>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.model_rows(include_deleted).await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    /// A model row by id, live or not.
    pub fn model(&self, id: String) -> Result<Option<StoredModel>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.model_row(&id).await })?.map(Into::into))
    }

    /// A provider's live models, starred first then by name, one per model id.
    pub fn provider_models(&self, provider_id: String) -> Result<Vec<StoredModel>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.provider_model_rows(&provider_id).await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    /// Live model count per provider id.
    pub fn model_counts(&self) -> Result<HashMap<String, i64>, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.model_counts().await })
    }

    pub fn put_model(&self, model: StoredModel) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.put_model_row(&model.into()).await })?;
        self.changed(Change::Agents);
        Ok(())
    }

    pub fn set_model_starred(&self, id: String, starred: bool) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.set_model_starred(&id, starred).await })
    }

    /// Reconcile a provider's live models to exactly `model_ids` (removed
    /// ones become tombstones; a re-added one revives its old row).
    pub fn sync_provider_models(
        &self,
        provider_id: String,
        model_ids: Vec<String>,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.sync_provider_models(&provider_id, &model_ids).await })?;
        self.changed(Change::Agents);
        Ok(())
    }

    /// Live conversations a model takes part in, most recently updated first.
    pub fn conversations_with_model(&self, model_id: String) -> Result<Vec<String>, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.conversations_with_model(&model_id).await })
    }

    // ---- Prompts and parameter presets ----

    /// Live prompts, starred first, then by category and name;
    /// `is_system` keeps only system or only user prompts.
    pub fn prompts(&self, is_system: Option<bool>) -> Result<Vec<StoredPrompt>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.prompt_rows(is_system).await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    pub fn prompt(&self, id: String) -> Result<Option<StoredPrompt>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.prompt_row(&id).await })?.map(Into::into))
    }

    /// Insert or update a prompt by id (a tombstoned one comes back); an
    /// existing row keeps its creation time, an empty one on a new row
    /// means now.
    pub fn put_prompt(&self, prompt: StoredPrompt) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.put_prompt_row(&prompt.into()).await })
    }

    pub fn set_prompt_starred(&self, id: String, starred: bool) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.set_prompt_starred(&id, starred).await })
    }

    pub fn delete_prompt(&self, id: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.delete_prompt_row(&id).await })
    }

    /// Move a category's prompts to `new_name` (None: uncategorized).
    pub fn rename_prompt_category(
        &self,
        category: String,
        new_name: Option<String>,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move {
            db.rename_prompt_category(&category, new_name.as_deref())
                .await
        })
    }

    /// Live conversations whose settings select the prompt (as system or
    /// user prompt), most recently updated first.
    pub fn conversations_using_prompt(&self, prompt_id: String) -> Result<Vec<String>, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.list_conversation_ids_by_prompt(&prompt_id, -1).await })
    }

    /// Live presets: the default first, then system ones, then by name.
    pub fn presets(&self) -> Result<Vec<StoredPreset>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.preset_rows().await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    /// A preset by id; `include_deleted` also finds a tombstone.
    pub fn preset(
        &self,
        id: String,
        include_deleted: bool,
    ) -> Result<Option<StoredPreset>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.preset_row(&id, include_deleted).await })?.map(Into::into))
    }

    /// Whether another preset row, a tombstone included, holds `name`.
    pub fn preset_name_taken(&self, name: String, except_id: String) -> Result<bool, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.preset_name_taken(&name, &except_id).await })
    }

    /// Insert or update a preset by id (a tombstoned one comes back); a
    /// default preset clears the other defaults.
    pub fn put_preset(&self, preset: StoredPreset) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.put_preset_row(&preset.into()).await })
    }

    pub fn set_default_preset(&self, id: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.set_default_preset_row(&id).await })
    }

    /// Tombstone a preset; the caller checks the editor's rules first.
    pub fn delete_preset(&self, id: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.delete_preset_row(&id).await })
    }

    /// Live assistants on a preset, by name.
    pub fn assistants_using_preset(&self, preset_id: String) -> Result<Vec<String>, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.assistants_using_preset(&preset_id).await })
    }

    /// Live conversations whose parameters come from the preset, most
    /// recently updated first.
    pub fn conversations_using_preset(&self, preset_id: String) -> Result<Vec<String>, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.list_conversation_ids_by_preset(&preset_id, -1).await })
    }

    // ---- Assistants ----

    /// Live assistants: starred first, then by group and name.
    pub fn assistants(&self) -> Result<Vec<StoredAssistant>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.assistant_rows().await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    pub fn assistant(&self, id: String) -> Result<Option<StoredAssistant>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.assistant_row(&id).await })?.map(Into::into))
    }

    /// Write an assistant (a tombstoned one comes back) and make `tool_ids`
    /// and `skill_ids` its links, in one transaction; builtin tools being
    /// bound get their row seeded.
    pub fn save_assistant(
        &self,
        assistant: StoredAssistant,
        tool_ids: Vec<String>,
        skill_ids: Vec<String>,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move {
            db.save_assistant_row(&assistant.into(), &tool_ids, &skill_ids)
                .await
        })?;
        self.changed(Change::Agents);
        Ok(())
    }

    /// Make `tool_ids` an assistant's tool links, in order.
    pub fn set_assistant_tools(
        &self,
        assistant_id: String,
        tool_ids: Vec<String>,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.set_assistant_tool_ids(&assistant_id, &tool_ids).await })
    }

    /// Tombstone an assistant and its links.
    pub fn delete_assistant(&self, id: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.delete_assistant_row(&id).await })?;
        self.changed(Change::Agents);
        Ok(())
    }

    pub fn set_assistant_starred(&self, id: String, starred: bool) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.set_assistant_starred(&id, starred).await })
    }

    /// Live tools linked to an assistant, in link order.
    pub fn assistant_tool_ids(&self, assistant_id: String) -> Result<Vec<String>, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.assistant_tool_ids(&assistant_id).await })
    }

    /// Live skills linked to an assistant, in link order.
    pub fn assistant_skill_ids(&self, assistant_id: String) -> Result<Vec<String>, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.assistant_skill_ids(&assistant_id).await })
    }

    /// Live conversations an assistant takes part in, most recently updated first.
    pub fn conversations_with_assistant(
        &self,
        assistant_id: String,
    ) -> Result<Vec<String>, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.conversations_with_assistant(&assistant_id).await })
    }

    /// Group names live assistants use.
    pub fn assistant_group_names(&self) -> Result<Vec<String>, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.assistant_group_names().await })
    }

    // ---- Participants ----

    /// A conversation's participants in join order; `include_deleted` adds
    /// tombstones.
    pub fn participants(
        &self,
        conversation_id: String,
        include_deleted: bool,
    ) -> Result<Vec<StoredParticipant>, StoreError> {
        let db = self.db.clone();
        let rows =
            blocking(async move { db.participant_rows(&conversation_id, include_deleted).await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    /// A conversation's active model and assistant participants, in join order.
    pub fn agent_participants(
        &self,
        conversation_id: String,
    ) -> Result<Vec<StoredParticipant>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.agent_participant_rows(&conversation_id).await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    /// Make a participant active in a conversation: a live row stays, a
    /// tombstone of the same natural key comes back, else a row is added.
    pub fn ensure_participant(
        &self,
        conversation_id: String,
        participant_type: String,
        participant_id: String,
        display_name: String,
    ) -> Result<StoredParticipant, StoreError> {
        let db = self.db.clone();
        let row = blocking(async move {
            db.ensure_participant(
                &conversation_id,
                &participant_type,
                &participant_id,
                &display_name,
            )
            .await
        })?;
        self.changed(Change::Agents);
        Ok(row.into())
    }

    /// Every active model and assistant participant with its avatar sources.
    pub fn agent_avatars(&self) -> Result<Vec<StoredAgentAvatar>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.agent_avatar_rows().await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    // ---- Skills ----

    /// Live skills by name, then source.
    pub fn skills(&self) -> Result<Vec<StoredSkill>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.skill_rows().await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    /// Live skills among `ids`, in `ids` order.
    pub fn skills_by_ids(&self, ids: Vec<String>) -> Result<Vec<StoredSkill>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.skill_rows_by_ids(&ids).await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }

    pub fn skill(&self, id: String) -> Result<Option<StoredSkill>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.skill_row(&id).await })?.map(Into::into))
    }

    /// The row holding a skill's name and source, live or a tombstone.
    pub fn skill_by_name(
        &self,
        name: String,
        source: String,
    ) -> Result<Option<StoredSkill>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.skill_row_by_name(&name, &source).await })?.map(Into::into))
    }

    /// Whether a live user skill already lives in folder `path`.
    pub fn skill_folder_taken(&self, path: String) -> Result<bool, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.skill_folder_taken(&path).await })
    }

    /// Insert or update a skill by id (a tombstoned one comes back); the row
    /// keeps its creation time.
    pub fn put_skill(&self, skill: StoredSkill) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.put_skill_row(&skill.into()).await })
    }

    /// Turn live skills on or off; one already in that state is untouched.
    pub fn set_skills_enabled(&self, ids: Vec<String>, enabled: bool) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.set_skill_rows_enabled(&ids, enabled).await })
    }

    /// Tombstone a skill (keeping its folder) and its assistant links.
    pub fn delete_skill(&self, id: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.delete_skill_row(&id).await })
    }

    /// Make `skill_ids` an assistant's skill links, in order.
    pub fn set_assistant_skills(
        &self,
        assistant_id: String,
        skill_ids: Vec<String>,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.set_assistant_skill_ids(&assistant_id, &skill_ids).await })
    }

    /// The enabled MCP servers and skills a conversation without its own
    /// selections starts from.
    pub fn global_selections(&self) -> Result<GlobalSelections, StoreError> {
        let db = self.db.clone();
        let (mcp_server_ids, skill_ids) = blocking(async move { db.global_selection_ids().await })?;
        Ok(GlobalSelections {
            mcp_server_ids,
            skill_ids,
        })
    }

    // ---- Statements as text (tests, diagnostics) ----

    /// Run `sql` (one or more statements) on the store's connections, then
    /// refresh every subscription. For tests and diagnostics: a host seeds
    /// or repairs rows without opening the file with a SQLite library of
    /// its own.
    pub fn execute_sql(&self, sql: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.execute_sql(&sql).await })?;
        self.changed(Change::Everything);
        Ok(())
    }

    /// Run one query: each row's columns in order, with the value as
    /// SQLite stored it. For tests and diagnostics.
    pub fn query_sql(&self, sql: String) -> Result<Vec<Vec<SqlColumn>>, StoreError> {
        let db = self.db.clone();
        let rows = blocking(async move { db.query_sql(&sql).await })?;
        Ok(rows
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|(name, value)| SqlColumn {
                        name,
                        value: value.into(),
                    })
                    .collect()
            })
            .collect())
    }

    // ---- Compaction ----

    /// After a completed turn: when the conversation's context crossed the
    /// threshold, record a compaction (a snapcompact archive for a model
    /// that sees images, else a soft summary written by `summarizer`).
    /// Blocks for as long as the summary call takes: call it off the UI
    /// thread, after the turn's reply is saved.
    pub fn compact_if_needed(
        &self,
        conversation_id: String,
        model: CompactionModelInfo,
        summarizer: SummarizerModel,
    ) -> Result<CompactionOutcome, StoreError> {
        let db = self.db.clone();
        let outcome = blocking(async move {
            use chatshell_agent_core::compaction::runner;
            runner::compact_if_needed(
                &db,
                &conversation_id,
                &runner::CompactionModel {
                    provider_type: model.provider_type,
                    context_window: model.context_window.map(|window| window as usize),
                    supports_vision: model.supports_vision,
                },
                runner::model_summarizer(summarizer.provider.into(), summarizer.model),
            )
            .await
        })?;
        Ok(match outcome {
            chatshell_agent_core::compaction::runner::CompactionOutcome::NotNeeded => {
                CompactionOutcome::NotNeeded
            }
            chatshell_agent_core::compaction::runner::CompactionOutcome::Snapcompact => {
                CompactionOutcome::Snapcompact
            }
            chatshell_agent_core::compaction::runner::CompactionOutcome::Soft => {
                CompactionOutcome::Soft
            }
        })
    }

    // ---- Conversations ----

    pub fn create_conversation(
        &self,
        id: Option<String>,
        title: String,
    ) -> Result<StoredConversation, StoreError> {
        let db = self.db.clone();
        let created = blocking(async move {
            db.create_conversation(CreateConversationRequest { id, title })
                .await
        })?;
        self.changed(Change::Conversations);
        Ok(created.into())
    }

    pub fn find_conversation(&self, id: String) -> Result<Option<StoredConversation>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.get_conversation(&id).await })?.map(Into::into))
    }

    /// Live conversations, newest first (translation scratch excluded).
    pub fn conversations(&self) -> Result<Vec<StoredConversation>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.list_conversations().await })?
            .into_iter()
            .map(Into::into)
            .collect())
    }

    /// What "Auto title" works from for `conversation_id`, or `None` when
    /// it has no user message to title.
    pub fn title_source(&self, conversation_id: String) -> Result<Option<TitleSource>, StoreError> {
        let messages = self.messages(conversation_id.clone())?;
        let Some(user_message) = chatshell_agent_core::conversation_title::source_message(
            messages
                .iter()
                .filter(|m| m.sender_type == "user")
                .map(|m| m.content.as_str()),
        ) else {
            return Ok(None);
        };
        let user_message = user_message.to_string();
        let agent = |kind: &str, id: Option<String>| -> Result<Option<String>, StoreError> {
            let Some(id) = id else { return Ok(None) };
            match kind {
                "model" => Ok(Some(id)),
                "assistant" => Ok(self.assistant(id)?.map(|a| a.model_id)),
                _ => Ok(None),
            }
        };
        let mut model_row_id = None;
        if let Some(p) = self.agent_participants(conversation_id)?.pop() {
            model_row_id = agent(&p.participant_type, p.participant_id)?;
        }
        if model_row_id.is_none()
            && let Some(m) = messages.iter().rev().find(|m| m.sender_type != "user")
        {
            model_row_id = agent(&m.sender_type, m.sender_id.clone())?;
        }
        Ok(Some(TitleSource {
            user_message,
            model_row_id,
        }))
    }

    pub fn rename_conversation(&self, id: String, title: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.update_conversation(&id, &title).await.map(|_| ()) })?;
        self.changed(Change::Conversations);
        Ok(())
    }

    /// Fork a conversation at `message_id`: a new conversation holding the
    /// path from the root to that message (with its tool calls, steps,
    /// attachments, participants and settings), the copied message as its
    /// active leaf. Desktop's `fork_conversation`.
    pub fn fork_conversation(
        &self,
        conversation_id: String,
        message_id: String,
    ) -> Result<StoredConversation, StoreError> {
        let db = self.db.clone();
        let forked =
            blocking(async move { db.fork_conversation(&conversation_id, &message_id).await })?;
        // The new conversation's rows; its copied participants are avatars.
        self.changed(Change::Messages(forked.id.clone()));
        self.changed(Change::Agents);
        Ok(forked.into())
    }

    /// Move a conversation to the top of the list.
    pub fn touch_conversation(&self, id: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.touch_conversation(&id).await })?;
        self.changed(Change::Conversations);
        Ok(())
    }

    /// Soft-delete a conversation with everything it owns (wiped tombstones
    /// that sync carries to other devices).
    pub fn delete_conversation(&self, id: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        let target = id.clone();
        blocking(async move { db.delete_conversation(&target).await })?;
        self.changed(Change::Messages(id));
        Ok(())
    }

    /// Remove a conversation that never got a message (a draft whose first
    /// write failed halfway), leaving no tombstone.
    pub fn discard_conversation(&self, id: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.discard_conversation(&id).await })?;
        self.changed(Change::Conversations);
        Ok(())
    }

    // ---- Search ----

    /// Messages matching `query`, best first.
    pub fn search_messages(
        &self,
        query: String,
        limit: u32,
    ) -> Result<Vec<MessageSearchHit>, StoreError> {
        let db = self.db.clone();
        let terms = chatshell_agent_core::store::snippet::query_terms(&query);
        Ok(
            blocking(async move { db.search_message_rows(&query, i64::from(limit), 0).await })?
                .into_iter()
                .map(|row| MessageSearchHit {
                    snippet: snippet_segments(&row.content, &terms),
                    message_id: row.message_id,
                    conversation_id: row.conversation_id,
                    conversation_title: row.conversation_title,
                    sender_type: row.sender_type,
                    content: row.content,
                    created_at: row.created_at,
                })
                .collect(),
        )
    }

    /// Conversations whose title contains `query`, newest first.
    pub fn search_conversations(
        &self,
        query: String,
        limit: u32,
    ) -> Result<Vec<ConversationSearchHit>, StoreError> {
        let db = self.db.clone();
        Ok(
            blocking(async move { db.search_conversations(&query, i64::from(limit)).await })?
                .into_iter()
                .map(|row| ConversationSearchHit {
                    id: row.id,
                    title: row.title,
                    updated_at: row.updated_at,
                    last_message: row.last_message,
                })
                .collect(),
        )
    }

    /// Bring the search index in line with the messages after a sync merge
    /// (index merged messages, drop entries of dead ones).
    pub fn reconcile_search_index(&self) -> Result<(), StoreError> {
        let db = self.db.clone();
        blocking(async move { db.sync_fts_incremental().await })
    }

    // ---- Messages ----

    pub fn create_message(&self, message: NewMessage) -> Result<StoredMessage, StoreError> {
        let db = self.db.clone();
        let conversation_id = message.conversation_id.clone();
        let created = blocking(async move {
            let request = CreateMessageRequest {
                conversation_id: Some(message.conversation_id),
                parent_id: message.parent_id,
                sender_type: message.sender_type,
                sender_id: message.sender_id,
                content: message.content,
                tokens: message.tokens,
            };
            match message.id {
                Some(id) => db.create_message_with_id(id, request).await,
                None => db.create_message(request).await,
            }
        })?;
        self.changed(Change::Messages(conversation_id));
        Ok(created.into())
    }

    pub fn find_message(&self, id: String) -> Result<Option<StoredMessage>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move { db.get_message(&id).await })?.map(Into::into))
    }

    /// A conversation's active path, oldest first (the ancestor chain of
    /// its active leaf; a dead pointer heals to the newest message).
    pub fn messages(&self, conversation_id: String) -> Result<Vec<StoredMessage>, StoreError> {
        let db = self.db.clone();
        Ok(blocking(async move {
            db.list_messages_by_conversation(&conversation_id, None, None)
                .await
        })?
        .into_iter()
        .map(Into::into)
        .collect())
    }

    pub fn update_message_content(
        &self,
        id: String,
        content: String,
        tokens: Option<i64>,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        let target = id.clone();
        let conversation_id = blocking(async move {
            db.update_message_content(&target, &content, tokens).await?;
            Ok(db
                .get_message(&target)
                .await?
                .and_then(|message| message.conversation_id))
        })?;
        if let Some(conversation_id) = conversation_id {
            self.changed(Change::Messages(conversation_id));
        }
        Ok(())
    }

    /// Move a reply's timestamps to `at` (an RFC 3339 time; now when absent):
    /// its run ended.
    pub fn restamp_message(&self, id: String, at: Option<String>) -> Result<(), StoreError> {
        let db = self.db.clone();
        let target = id.clone();
        let conversation_id = blocking(async move {
            db.restamp_message(&target, at.as_deref()).await?;
            Ok(db
                .get_message(&target)
                .await?
                .and_then(|message| message.conversation_id))
        })?;
        if let Some(conversation_id) = conversation_id {
            self.changed(Change::Messages(conversation_id));
        }
        Ok(())
    }

    /// Live direct replies to a message, oldest first.
    pub fn child_message_ids(&self, message_id: String) -> Result<Vec<String>, StoreError> {
        let db = self.db.clone();
        blocking(async move { db.child_message_ids(&message_id).await })
    }

    /// Models and assistants that wrote AI replies, newest reply first,
    /// one entry per sender. Replies in deleted conversations and in
    /// translation scratch conversations do not count. A new conversation
    /// defaults to the first one still usable.
    pub fn recent_reply_senders(&self, limit: u32) -> Result<Vec<ReplySender>, StoreError> {
        let db = self.db.clone();
        Ok(
            blocking(async move { db.recent_reply_senders(i64::from(limit)).await })?
                .into_iter()
                .map(|sender| ReplySender {
                    sender_type: sender.sender_type,
                    sender_id: sender.sender_id,
                    last_reply_at: sender.last_reply_at,
                })
                .collect(),
        )
    }

    /// Branch variants per parent, for the branch navigator.
    pub fn sibling_groups(
        &self,
        conversation_id: String,
    ) -> Result<Vec<MessageSiblings>, StoreError> {
        let db = self.db.clone();
        Ok(
            blocking(async move { db.get_sibling_groups(&conversation_id).await })?
                .into_iter()
                .map(|group| MessageSiblings {
                    parent_id: group.parent_id,
                    message_ids: group.message_ids,
                })
                .collect(),
        )
    }

    /// Switch to the branch containing `message_id`, landing on its newest
    /// leaf. Returns the new active leaf.
    pub fn switch_branch(
        &self,
        conversation_id: String,
        message_id: String,
    ) -> Result<StoredMessage, StoreError> {
        let db = self.db.clone();
        let conversation = conversation_id.clone();
        let leaf =
            blocking(async move { db.set_active_message(&conversation, &message_id).await })?;
        self.changed(Change::Messages(conversation_id));
        Ok(leaf.into())
    }

    /// Point the active leaf at exactly `message_id` (a retry ends the path
    /// at the user turn while the new reply is pending).
    pub fn set_active_message(
        &self,
        conversation_id: String,
        message_id: String,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        let conversation = conversation_id.clone();
        blocking(async move { db.rewind_active_to(&conversation, &message_id).await })?;
        self.changed(Change::Messages(conversation_id));
        Ok(())
    }

    /// Delete `message_id` and everything after it on its branch.
    pub fn delete_messages_from(
        &self,
        conversation_id: String,
        message_id: String,
    ) -> Result<(), StoreError> {
        let db = self.db.clone();
        let conversation = conversation_id.clone();
        blocking(async move { db.delete_messages_from(&conversation, &message_id).await })?;
        self.changed(Change::Messages(conversation_id));
        Ok(())
    }

    /// Delete every message of a conversation.
    pub fn delete_messages_in(&self, conversation_id: String) -> Result<(), StoreError> {
        let db = self.db.clone();
        let conversation = conversation_id.clone();
        blocking(async move { db.delete_messages_in_conversation(&conversation).await })?;
        self.changed(Change::Messages(conversation_id));
        Ok(())
    }
}

/// An open subscription; dropping it does not end it, `cancel` does.
#[derive(uniffi::Object)]
pub struct StoreSubscription {
    id: u64,
    hub: std::sync::Weak<Hub>,
}

#[uniffi::export]
impl StoreSubscription {
    pub fn cancel(&self) {
        if let Some(hub) = self.hub.upgrade() {
            hub.remove(self.id);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::time::Duration;

    use super::*;

    /// Collects every delivery.
    #[derive(Default)]
    struct Seen {
        conversations: Mutex<Vec<Vec<StoredConversation>>>,
        messages: Mutex<Vec<Vec<StoredMessage>>>,
        avatars: Mutex<Vec<Vec<StoredAgentAvatar>>>,
    }

    impl AgentAvatarsListener for Seen {
        fn on_agent_avatars(&self, avatars: Vec<StoredAgentAvatar>) {
            self.avatars.lock().unwrap().push(avatars);
        }
    }

    impl ConversationsListener for Seen {
        fn on_conversations(&self, conversations: Vec<StoredConversation>) {
            self.conversations.lock().unwrap().push(conversations);
        }
    }

    impl MessagesListener for Seen {
        fn on_messages(&self, _conversation_id: String, messages: Vec<StoredMessage>) {
            self.messages.lock().unwrap().push(messages);
        }
    }

    fn wait_for(what: &str, ready: impl Fn() -> bool) {
        for _ in 0..400 {
            if ready() {
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        panic!("timed out waiting for {what}");
    }

    fn open(dir: &tempfile::TempDir) -> Arc<ChatShellStore> {
        let path = dir.path().join("app.db").to_str().unwrap().to_string();
        open_chat_shell_store(path).unwrap()
    }

    #[test]
    fn a_first_turn_pins_the_default_permission_mode() {
        use crate::session::ApprovalMode;
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "c".into()).unwrap();
        store
            .set_setting("default_permission_mode".into(), "auto".into())
            .unwrap();
        assert_eq!(
            store.turn_permission_mode(conversation.id.clone()).unwrap(),
            ApprovalMode::Auto
        );
        store
            .set_setting("default_permission_mode".into(), "yolo".into())
            .unwrap();
        assert_eq!(
            store.turn_permission_mode(conversation.id.clone()).unwrap(),
            ApprovalMode::Auto
        );
        let settings = store
            .conversation_settings(conversation.id)
            .unwrap()
            .unwrap();
        assert_eq!(settings.permission_mode.as_deref(), Some("auto"));
        assert_eq!(settings.enabled_mcp_server_ids, None);
    }

    #[test]
    fn turn_tools_follow_the_conversations_selection() {
        use chatshell_agent_core::store::tools::{
            BUILTIN_BASH_ID, BUILTIN_WEB_FETCH_ID, BUILTIN_WEB_SEARCH_ID, MOBILE_TOOLS,
        };
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let c1 = store.create_conversation(None, "t".into()).unwrap().id;
        let mobile: Vec<String> = MOBILE_TOOLS.iter().map(|(id, _)| id.to_string()).collect();

        // No row: the global selection, which includes the builtins.
        let fresh = store
            .turn_tools(c1.clone(), None, mobile.clone(), None)
            .unwrap();
        let mut names = fresh.tool_names.clone();
        names.sort();
        assert_eq!(names, ["ask_user", "web_fetch", "web_search"]);
        let global = store.global_selections().unwrap();
        assert!(
            global
                .mcp_server_ids
                .iter()
                .any(|id| id == BUILTIN_WEB_SEARCH_ID)
        );

        // A selection made elsewhere (desktop: search and bash only).
        store
            .execute_sql(format!(
                "INSERT INTO conversation_settings (conversation_id, enabled_mcp_server_ids, \
                 updated_at) VALUES ('{c1}', '[\"{BUILTIN_WEB_SEARCH_ID}\",\"{BUILTIN_BASH_ID}\"]', '')"
            ))
            .unwrap();
        let picked = store
            .turn_tools(c1.clone(), None, mobile.clone(), None)
            .unwrap();
        assert_eq!(picked.builtin_tool_ids, [BUILTIN_WEB_SEARCH_ID]);
        assert_eq!(picked.tool_names, ["web_search"]);
        assert!(
            !picked
                .builtin_tool_ids
                .iter()
                .any(|id| id == BUILTIN_WEB_FETCH_ID)
        );

        let none = store.turn_tools(c1, None, mobile, Some(false)).unwrap();
        assert!(none.builtin_tool_ids.is_empty() && none.tool_names.is_empty());
    }

    #[test]
    fn turn_settings_come_from_the_saved_settings() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let c1 = store.create_conversation(None, "t".into()).unwrap().id;
        let none = store.turn_settings(c1.clone(), None).unwrap();
        assert_eq!(none.system_prompt, None);
        assert_eq!(none.temperature, None);

        store
            .save_system_prompt_settings(c1.clone(), "custom".into(), None, Some(" mine ".into()))
            .unwrap();
        store
            .save_parameter_settings(
                c1.clone(),
                false,
                true,
                None,
                Some(r#"{"temperature":0.7,"max_tokens":256}"#.into()),
            )
            .unwrap();
        let got = store.turn_settings(c1.clone(), None).unwrap();
        assert_eq!(got.system_prompt.as_deref(), Some("mine"));
        assert_eq!(got.temperature, Some(0.7));
        assert_eq!(got.max_tokens, Some(256));
        assert_eq!(got.additional_params_json, None);
        assert_eq!(got.reasoning_level, None);

        // The level is kept apart from the parameter source and clears.
        store
            .save_reasoning_level_setting(c1.clone(), Some(crate::ReasoningLevel::Low))
            .unwrap();
        let got = store.turn_settings(c1.clone(), None).unwrap();
        assert_eq!(got.reasoning_level, Some(crate::ReasoningLevel::Low));
        assert_eq!(got.temperature, Some(0.7));
        let row = store.conversation_settings(c1.clone()).unwrap().unwrap();
        assert_eq!(row.reasoning_level.as_deref(), Some("low"));
        store
            .save_reasoning_level_setting(c1.clone(), None)
            .unwrap();
        assert_eq!(store.turn_settings(c1, None).unwrap().reasoning_level, None);
    }

    fn user_message(conversation_id: &str, content: &str) -> NewMessage {
        NewMessage {
            id: None,
            conversation_id: conversation_id.into(),
            parent_id: None,
            sender_type: "user".into(),
            sender_id: None,
            content: content.into(),
            tokens: None,
        }
    }

    #[test]
    fn agent_avatars_follow_participant_assistant_and_model_writes() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "t".into()).unwrap();
        let now = "2026-01-01T00:00:00Z".to_string();
        store
            .put_provider(StoredProvider {
                id: "pv".into(),
                name: "P".into(),
                provider_type: "openai".into(),
                api_key: None,
                base_url: None,
                api_style: None,
                description: None,
                is_enabled: Some(true),
                created_at: now.clone(),
                updated_at: now.clone(),
            })
            .unwrap();
        store
            .sync_provider_models("pv".into(), vec!["gpt-x".into()])
            .unwrap();
        let model = store.provider_models("pv".into()).unwrap().remove(0);

        let seen = Arc::new(Seen::default());
        let _sub = store.observe_agent_avatars(seen.clone());
        wait_for("the first avatars", || {
            !seen.avatars.lock().unwrap().is_empty()
        });
        assert!(seen.avatars.lock().unwrap()[0].is_empty());

        store
            .ensure_participant(
                conversation.id.clone(),
                "model".into(),
                model.id.clone(),
                "GPT".into(),
            )
            .unwrap();
        wait_for("the model avatar", || {
            seen.avatars
                .lock()
                .unwrap()
                .last()
                .is_some_and(|rows| rows.len() == 1)
        });

        store
            .save_assistant(
                StoredAssistant {
                    id: "a1".into(),
                    name: "Amy".into(),
                    role: None,
                    description: None,
                    system_prompt: "s".into(),
                    user_prompt: None,
                    model_id: model.id.clone(),
                    model_parameter_preset_id: None,
                    avatar_type: Some("text".into()),
                    avatar_bg: None,
                    avatar_text: Some("A".into()),
                    avatar_image_path: None,
                    avatar_image_url: None,
                    group_name: None,
                    is_starred: Some(false),
                    created_at: now.clone(),
                    updated_at: now.clone(),
                },
                vec![],
                vec![],
            )
            .unwrap();
        store
            .ensure_participant(
                conversation.id.clone(),
                "assistant".into(),
                "a1".into(),
                "Amy".into(),
            )
            .unwrap();
        wait_for("the persona avatar", || {
            seen.avatars.lock().unwrap().last().is_some_and(|rows| {
                rows.iter()
                    .any(|r| r.assistant_avatar_text.as_deref() == Some("A"))
            })
        });

        store.delete_provider("pv".into()).unwrap();
        wait_for("the deleted model", || {
            seen.avatars.lock().unwrap().last().is_some_and(|rows| {
                rows.iter()
                    .any(|r| r.participant_type == "model" && !r.model_live)
            })
        });

        // Message writes leave the avatars alone.
        let before = seen.avatars.lock().unwrap().len();
        store
            .create_message(user_message(&conversation.id, "hi"))
            .unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(seen.avatars.lock().unwrap().len(), before);
    }

    #[test]
    fn subscriptions_follow_writes() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let seen = Arc::new(Seen::default());
        let list = store.observe_conversations(seen.clone());
        wait_for("the first list", || {
            !seen.conversations.lock().unwrap().is_empty()
        });
        assert!(seen.conversations.lock().unwrap()[0].is_empty());

        let conversation = store.create_conversation(None, "First".into()).unwrap();
        wait_for("the new conversation", || {
            seen.conversations
                .lock()
                .unwrap()
                .last()
                .is_some_and(|rows| rows.len() == 1)
        });

        let messages = store.observe_messages(conversation.id.clone(), seen.clone());
        let message = store
            .create_message(user_message(&conversation.id, "hello"))
            .unwrap();
        store
            .update_message_content(message.id.clone(), "hello there".into(), None)
            .unwrap();
        wait_for("the updated message", || {
            seen.messages
                .lock()
                .unwrap()
                .last()
                .is_some_and(|rows| rows.len() == 1 && rows[0].content == "hello there")
        });
        // The list's preview follows the message.
        wait_for("the preview", || {
            seen.conversations
                .lock()
                .unwrap()
                .last()
                .is_some_and(|rows| rows[0].last_message.as_deref() == Some("hello there"))
        });

        // A cancelled subscription hears nothing more.
        list.cancel();
        messages.cancel();
        let deliveries = seen.conversations.lock().unwrap().len();
        store
            .rename_conversation(conversation.id.clone(), "Renamed".into())
            .unwrap();
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(seen.conversations.lock().unwrap().len(), deliveries);
        assert_eq!(
            store
                .find_conversation(conversation.id)
                .unwrap()
                .unwrap()
                .title,
            "Renamed"
        );
    }

    #[test]
    fn recent_reply_senders_name_each_sender_once() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "t".into()).unwrap();
        store
            .create_message(user_message(&conversation.id, "q"))
            .unwrap();
        // A reply without a sender id names no sender.
        store
            .create_message(NewMessage {
                sender_type: "assistant".into(),
                ..user_message(&conversation.id, "a0")
            })
            .unwrap();
        assert!(store.recent_reply_senders(10).unwrap().is_empty());
        for content in ["a1", "a2"] {
            store
                .create_message(NewMessage {
                    sender_type: "model".into(),
                    sender_id: Some("m1".into()),
                    ..user_message(&conversation.id, content)
                })
                .unwrap();
        }
        let senders = store.recent_reply_senders(10).unwrap();
        assert_eq!(senders.len(), 1);
        assert_eq!(
            (
                senders[0].sender_type.as_str(),
                senders[0].sender_id.as_str()
            ),
            ("model", "m1")
        );
    }

    #[test]
    fn branches_and_deletion() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "t".into()).unwrap();
        let first = store
            .create_message(user_message(&conversation.id, "q"))
            .unwrap();
        let reply = store
            .create_message(NewMessage {
                sender_type: "assistant".into(),
                ..user_message(&conversation.id, "a1")
            })
            .unwrap();
        // A second variant of the reply.
        let variant = store
            .create_message(NewMessage {
                parent_id: Some(first.id.clone()),
                sender_type: "assistant".into(),
                ..user_message(&conversation.id, "a2")
            })
            .unwrap();

        let path = store.messages(conversation.id.clone()).unwrap();
        assert_eq!(
            path.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(),
            vec!["q", "a2"]
        );
        let groups = store.sibling_groups(conversation.id.clone()).unwrap();
        assert_eq!(groups.len(), 1);
        assert_eq!(
            groups[0].message_ids,
            vec![reply.id.clone(), variant.id.clone()]
        );
        assert_eq!(
            store.child_message_ids(first.id.clone()).unwrap(),
            vec![reply.id.clone(), variant.id.clone()]
        );

        store
            .switch_branch(conversation.id.clone(), reply.id.clone())
            .unwrap();
        let path = store.messages(conversation.id.clone()).unwrap();
        assert_eq!(path.last().unwrap().id, reply.id);

        store.delete_conversation(conversation.id.clone()).unwrap();
        assert!(store.conversations().unwrap().is_empty());
    }

    #[test]
    fn the_title_source_is_the_first_topical_message_and_the_conversation_model() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "t".into()).unwrap();
        assert_eq!(store.title_source(conversation.id.clone()).unwrap(), None);

        store
            .create_message(user_message(&conversation.id, "hi"))
            .unwrap();
        store
            .create_message(NewMessage {
                sender_type: "model".into(),
                sender_id: Some("m1".into()),
                ..user_message(&conversation.id, "Hello!")
            })
            .unwrap();
        store
            .create_message(user_message(&conversation.id, "Fix the parser"))
            .unwrap();
        // No participant: the sender of the latest reply.
        assert_eq!(
            store.title_source(conversation.id.clone()).unwrap(),
            Some(TitleSource {
                user_message: "Fix the parser".into(),
                model_row_id: Some("m1".into()),
            })
        );

        // The latest model participant wins.
        store
            .ensure_participant(
                conversation.id.clone(),
                "model".into(),
                "m2".into(),
                "M2".into(),
            )
            .unwrap();
        assert_eq!(
            store
                .title_source(conversation.id.clone())
                .unwrap()
                .and_then(|source| source.model_row_id),
            Some("m2".into())
        );
    }

    #[test]
    fn a_fork_copies_the_path_to_the_message_and_leaves_the_source() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let seen = Arc::new(Seen::default());
        let _list = store.observe_conversations(seen.clone());
        let conversation = store.create_conversation(None, "t".into()).unwrap();
        let first = store
            .create_message(user_message(&conversation.id, "q"))
            .unwrap();
        let reply = store
            .create_message(NewMessage {
                sender_type: "assistant".into(),
                ..user_message(&conversation.id, "a1")
            })
            .unwrap();
        store
            .create_message(NewMessage {
                parent_id: Some(first.id.clone()),
                sender_type: "assistant".into(),
                ..user_message(&conversation.id, "a2")
            })
            .unwrap();

        // Fork at the first variant, which is off the active path.
        let forked = store
            .fork_conversation(conversation.id.clone(), reply.id.clone())
            .unwrap();
        assert_ne!(forked.id, conversation.id);
        assert_eq!(forked.title, "t");
        let path = store.messages(forked.id.clone()).unwrap();
        assert_eq!(
            path.iter().map(|m| m.content.as_str()).collect::<Vec<_>>(),
            vec!["q", "a1"]
        );
        assert!(path.iter().all(|m| m.id != first.id && m.id != reply.id));
        assert!(store.sibling_groups(forked.id.clone()).unwrap().is_empty());

        let source = store.messages(conversation.id.clone()).unwrap();
        assert_eq!(
            source
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            vec!["q", "a2"]
        );
        wait_for("the list with the fork", || {
            seen.conversations
                .lock()
                .unwrap()
                .last()
                .is_some_and(|list| list.iter().any(|c| c.id == forked.id))
        });

        let other = store.create_conversation(None, "o".into()).unwrap();
        assert!(
            store
                .fork_conversation(other.id.clone(), reply.id.clone())
                .is_err()
        );
    }

    #[test]
    fn a_recording_driven_by_the_host_saves_the_reply() {
        use crate::session::TurnEvent;
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "c".into()).unwrap();
        let user = store
            .create_message(user_message(&conversation.id, "hi"))
            .unwrap();
        let reply = store
            .create_message(NewMessage {
                id: None,
                conversation_id: conversation.id.clone(),
                parent_id: Some(user.id),
                sender_type: "model".into(),
                sender_id: None,
                content: String::new(),
                tokens: None,
            })
            .unwrap();
        let recording = store.record_reply(reply.id.clone());

        recording.record(TurnEvent::TextDelta {
            text: "Hello".into(),
        });
        let saved = recording.finish(TurnEvent::Finished {
            content: "Hello".into(),
            reasoning: None,
            input_tokens: 3,
            output_tokens: 4,
            cancelled: false,
            output_limited: false,
            interrupted: None,
            speed: None,
        });

        assert!(!saved.discarded);
        assert_eq!(saved.tokens, Some(7));
        assert_eq!(recording.saved(1_000), Some(saved.clone()));
        let message = store.find_message(reply.id.clone()).unwrap().unwrap();
        assert_eq!(message.content, "Hello");
        assert_eq!(message.tokens, Some(7));

        // A second finish has nothing left to write.
        let again = recording.finish(TurnEvent::Failed {
            kind: crate::session::TurnFailureKind::Provider,
            message: "x".into(),
        });
        assert!(!again.discarded);

        let empty = store
            .create_message(NewMessage {
                id: None,
                conversation_id: conversation.id.clone(),
                parent_id: Some(reply.id.clone()),
                sender_type: "model".into(),
                sender_id: None,
                content: String::new(),
                tokens: None,
            })
            .unwrap();
        let failed = store
            .record_reply(empty.id.clone())
            .finish(TurnEvent::Failed {
                kind: crate::session::TurnFailureKind::Provider,
                message: "down".into(),
            });
        assert!(failed.discarded);
        assert!(store.find_message(empty.id).unwrap().is_none());
    }

    #[test]
    fn a_new_reply_that_fails_before_output_writes_nothing() {
        use crate::session::TurnEvent;
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "c".into()).unwrap();
        let user = store
            .create_message(user_message(&conversation.id, "hi"))
            .unwrap();
        let id = uuid::Uuid::now_v7().to_string();
        let new_reply = |parent: Option<String>| NewMessage {
            id: Some(id.clone()),
            conversation_id: conversation.id.clone(),
            parent_id: parent,
            sender_type: "model".into(),
            sender_id: None,
            content: String::new(),
            tokens: None,
        };
        assert!(store.record_new_reply(new_reply(None)).is_err());

        let recording = store
            .record_new_reply(new_reply(Some(user.id.clone())))
            .unwrap();
        let saved = recording.finish(TurnEvent::Failed {
            kind: crate::session::TurnFailureKind::Provider,
            message: "down".into(),
        });

        assert!(saved.discarded);
        // No row was written (the core test checks for tombstones).
        assert!(store.find_message(id.clone()).unwrap().is_none());
    }

    #[test]
    fn compaction_runs_in_the_core_against_the_store() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "c".into()).unwrap();
        let summarizer = || SummarizerModel {
            // Unreachable: the checks below never call it.
            provider: crate::ProviderConfig {
                provider_type: "custom_openai".into(),
                api_key: Some("k".into()),
                base_url: Some("http://127.0.0.1:9/v1".into()),
                api_style: Some("chat_completions".into()),
            },
            model: "m".into(),
        };
        let model = |vision| CompactionModelInfo {
            provider_type: "custom_anthropic".into(),
            context_window: Some(40_000),
            supports_vision: vision,
        };
        store
            .create_message(user_message(&conversation.id, "hi"))
            .unwrap();
        assert_eq!(
            store
                .compact_if_needed(conversation.id.clone(), model(true), summarizer())
                .unwrap(),
            CompactionOutcome::NotNeeded
        );

        let body = "lorem ipsum dolor sit amet ".repeat(450);
        for turn in 0..8 {
            for sender in ["user", "model"] {
                store
                    .create_message(NewMessage {
                        id: None,
                        conversation_id: conversation.id.clone(),
                        parent_id: None,
                        sender_type: sender.into(),
                        sender_id: None,
                        content: format!("{sender} {turn}: {body}"),
                        tokens: None,
                    })
                    .unwrap();
            }
        }
        assert_eq!(
            store
                .compact_if_needed(conversation.id.clone(), model(true), summarizer())
                .unwrap(),
            CompactionOutcome::Snapcompact
        );
    }

    #[test]
    fn process_steps_read_back_per_message() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "c".into()).unwrap();
        let reply = store
            .create_message(user_message(&conversation.id, "reply"))
            .unwrap();
        let call = StoredToolCall {
            id: "call_8f2a9c1d7b".into(),
            call_id: None,
            tool_name: "web_search".into(),
            tool_input: Some("{}".into()),
            tool_output: Some("out".into()),
            status: "success".into(),
            error: None,
            duration_ms: Some(5),
            display_order: 1,
            completed_at: None,
        };
        store.put_tool_call(reply.id.clone(), call.clone()).unwrap();
        let text = |id: &str, content: &str, order| StoredProcessText {
            id: id.into(),
            content: content.into(),
            display_order: order,
        };
        store
            .replace_process_text(
                reply.id.clone(),
                vec![text("t", "plan", 0)],
                vec![text("b", "next", 2)],
            )
            .unwrap();

        let all = store.message_steps(conversation.id.clone()).unwrap();
        let expected = MessageSteps {
            tool_calls: vec![call],
            thinking: vec![text("t", "plan", 0)],
            content_blocks: vec![text("b", "next", 2)],
        };
        assert_eq!(all.get(&reply.id), Some(&expected));
        assert_eq!(store.steps_of_message(reply.id).unwrap(), expected);
    }

    #[test]
    fn files_settings_and_compactions_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "c".into()).unwrap();
        let message = store
            .create_message(user_message(&conversation.id, "see attached"))
            .unwrap();
        let stored = store
            .attach_files(
                message.id.clone(),
                vec![NewAttachedFile {
                    file_id: "f1".into(),
                    file_name: "a.png".into(),
                    mime_type: "image/png".into(),
                    file_size: 3,
                    storage_path: "/x/f1.png".into(),
                    content_hash: Some("h1".into()),
                }],
            )
            .unwrap();
        assert_eq!(store.message_files(message.id.clone()).unwrap(), stored);
        assert_eq!(
            store.conversation_files(conversation.id.clone()).unwrap(),
            stored
        );
        assert_eq!(store.hashed_files().unwrap().len(), 1);
        assert_eq!(
            store
                .attachment_refs(conversation.id.clone())
                .unwrap()
                .len(),
            1
        );
        store
            .set_file_storage_path("f1".into(), "/y/f1.png".into())
            .unwrap();
        assert_eq!(
            store.message_files(message.id).unwrap()[0]
                .storage_path
                .as_deref(),
            Some("/y/f1.png")
        );

        assert!(
            store
                .conversation_settings(conversation.id.clone())
                .unwrap()
                .is_none()
        );
        store
            .save_permission_mode_setting(conversation.id.clone(), "yolo".into())
            .unwrap();
        store
            .save_selection_settings(conversation.id.clone(), Some("[\"s\"]".into()), None)
            .unwrap();
        let settings = store
            .conversation_settings(conversation.id.clone())
            .unwrap()
            .unwrap();
        assert_eq!(settings.permission_mode.as_deref(), Some("yolo"));
        assert_eq!(settings.enabled_mcp_server_ids.as_deref(), Some("[\"s\"]"));

        assert!(store.latest_compaction(conversation.id).unwrap().is_none());
    }

    #[test]
    fn settings_and_mcp_servers_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        assert_eq!(store.setting("mode".into()).unwrap(), None);
        store.set_setting("mode".into(), "auto".into()).unwrap();
        assert_eq!(
            store.setting("mode".into()).unwrap().as_deref(),
            Some("auto")
        );

        let server = StoredTool {
            id: "s1".into(),
            name: "Linear".into(),
            tool_type: "mcp".into(),
            endpoint: Some("https://mcp.linear.app/mcp".into()),
            config: Some("{}".into()),
            description: None,
            is_enabled: Some(true),
            auth_token: None,
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
        };
        store.put_mcp_tool(server.clone()).unwrap();
        assert_eq!(store.mcp_tools().unwrap(), vec![server.clone()]);
        store.set_tool_enabled("s1".into(), false).unwrap();
        assert_eq!(
            store.tool("s1".into()).unwrap().unwrap().is_enabled,
            Some(false)
        );
        assert_eq!(store.tools(vec!["s1".into()]).unwrap().len(), 1);
        store.delete_tool("s1".into()).unwrap();
        assert!(store.tool("s1".into()).unwrap().is_none());
    }

    #[test]
    fn search_and_discard() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "Zebras".into()).unwrap();
        store
            .create_message(user_message(&conversation.id, "the zebra crossing"))
            .unwrap();

        let hits = store.search_messages("zebra".into(), 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].content, "the zebra crossing");
        assert_eq!(
            hits[0].snippet,
            vec![
                SnippetSegment {
                    text: "the ".into(),
                    is_match: false
                },
                SnippetSegment {
                    text: "zebra".into(),
                    is_match: true
                },
                SnippetSegment {
                    text: " crossing".into(),
                    is_match: false
                },
            ]
        );
        let titles = store.search_conversations("Zeb".into(), 5).unwrap();
        assert_eq!(titles[0].id, conversation.id);
        store.reconcile_search_index().unwrap();

        // Only a conversation without messages can be discarded.
        assert!(store.discard_conversation(conversation.id.clone()).is_err());
        let draft = store.create_conversation(None, "Draft".into()).unwrap();
        store.discard_conversation(draft.id.clone()).unwrap();
        assert!(store.find_conversation(draft.id).unwrap().is_none());
    }

    #[test]
    fn previews_show_markdown_as_plain_text() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "t".into()).unwrap();
        store
            .create_message(user_message(
                &conversation.id,
                "### Weekly *performance*\n\n- S&P 500: **+1.2%**",
            ))
            .unwrap();
        let listed = store.conversations().unwrap();
        assert_eq!(
            listed[0].last_message.as_deref(),
            Some("Weekly performance S&P 500: +1.2%")
        );
    }

    #[test]
    fn previews_carry_only_the_beginning_of_a_long_reply() {
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let conversation = store.create_conversation(None, "t".into()).unwrap();
        // Multibyte text (Chinese, Japanese, Korean) is cut by characters.
        store
            .create_message(user_message(&conversation.id, &"结论結論결론".repeat(400)))
            .unwrap();
        let listed = store.conversations().unwrap();
        let preview = listed[0].last_message.clone().unwrap();
        assert_eq!(
            preview.chars().count(),
            chatshell_agent_core::message_preview::PREVIEW_CHARS
        );
    }

    #[test]
    fn calls_from_many_threads_at_once_complete() {
        // Each call waits on its own channel while the runtime runs it.
        let dir = tempfile::tempdir().unwrap();
        let store = open(&dir);
        let handles: Vec<_> = (0..8)
            .map(|i| {
                let store = store.clone();
                std::thread::spawn(move || {
                    store.create_conversation(None, format!("c{i}")).unwrap()
                })
            })
            .collect();
        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(store.conversations().unwrap().len(), 8);
    }
}
