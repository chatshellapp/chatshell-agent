use serde::{Deserialize, Serialize};
use sqlx::FromRow;

/// Message model (thinking_content moved to thinking_steps table)
#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct Message {
    pub id: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub conversation_id: Option<String>,
    /// Adjacency-list tree: parent message in the conversation. NULL = first
    /// turn (root level). Siblings under one parent are resend/regenerate
    /// variants; the conversation's active_message_id picks the live branch.
    #[cfg_attr(feature = "ts", ts(optional))]
    pub parent_id: Option<String>,
    pub sender_type: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub sender_id: Option<String>,
    pub content: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub tokens: Option<i64>,
    pub created_at: String,
    /// How the reply's turn ended when it did not complete:
    /// `interrupted` (a connection or provider failure after output, or the
    /// system ended the run), `output_limited` (the last model call stopped
    /// at its output limit), `stopped` (the user stopped it). `None` for a
    /// completed reply and for user messages. A cut-off reply can be
    /// continued (see [`crate::request_history::continuation`]).
    #[cfg_attr(feature = "ts", ts(optional))]
    #[sqlx(default)]
    pub outcome: Option<String>,
    /// How long the runs that wrote this reply ran, in milliseconds, from
    /// each run's first event; a continuation adds its run to it. Saved as
    /// the reply is written, so a run the app did not live to finish keeps
    /// the time up to its last save. `None` for user messages and replies
    /// written before it was recorded.
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    #[sqlx(default)]
    pub duration_ms: Option<i64>,
    /// How fast the model generated the reply, summed over the runs that
    /// wrote it (`messages.generation`, JSON). `None` for user messages and
    /// replies nothing could be timed for.
    #[cfg_attr(feature = "ts", ts(optional))]
    #[sqlx(skip)]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generation: Option<crate::conversation::speed::GenerationSpeed>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct CreateMessageRequest {
    #[cfg_attr(feature = "ts", ts(optional))]
    pub conversation_id: Option<String>,
    /// Parent for the new message:
    /// - `None` — append under the conversation's active leaf
    /// - `Some("")` — root level (sibling of a first-turn message)
    /// - `Some(id)` — explicit parent (sibling variants, assistant replies)
    #[cfg_attr(feature = "ts", ts(optional))]
    pub parent_id: Option<String>,
    pub sender_type: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub sender_id: Option<String>,
    pub content: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub tokens: Option<i64>,
}
/// Sibling variants sharing one parent (resend/regenerate alternates).
/// `parent_id` NULL groups first-turn messages. Only groups with more than
/// one live member are returned; `message_ids` are ordered `(created_at, id)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct SiblingGroup {
    #[cfg_attr(feature = "ts", ts(optional))]
    pub parent_id: Option<String>,
    pub message_ids: Vec<String>,
}

/// A model or assistant that wrote an AI reply, with the time of its latest
/// reply. A new conversation defaults to the newest one still usable.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct ReplySender {
    /// `"model"` or `"assistant"`
    pub sender_type: String,
    pub sender_id: String,
    pub last_reply_at: String,
}
