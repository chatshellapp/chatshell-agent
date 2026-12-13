use serde::{Deserialize, Serialize};
use sqlx::FromRow;

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub created_at: String,
    pub updated_at: String,
    /// Active leaf of the message tree. The chat view and the LLM context
    /// projection walk the ancestor chain of this message. NULL = empty
    /// conversation (or no live message on any branch).
    #[serde(skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub active_message_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub last_message: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct CreateConversationRequest {
    /// Client-generated UUID v7 for a conversation drafted in the UI before
    /// its first message; the backend generates one when absent.
    #[serde(default)]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub id: Option<String>,
    pub title: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct ConversationParticipant {
    pub id: String,
    pub conversation_id: String,
    pub participant_type: String, // "user", "model", "assistant"
    #[cfg_attr(feature = "ts", ts(optional))]
    pub participant_id: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub display_name: Option<String>,
    pub role: String,   // "owner", "admin", "member", "observer"
    pub status: String, // "active", "left", "removed", "invited"
    pub joined_at: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub left_at: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub last_read_at: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub metadata: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct CreateConversationParticipantRequest {
    pub conversation_id: String,
    pub participant_type: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub participant_id: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub display_name: Option<String>,
}

/// Participant summary for UI display
#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct ParticipantSummary {
    pub participant_type: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub participant_id: Option<String>,
    pub display_name: String,
    pub avatar_type: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_bg: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_text: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_image_path: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_image_url: Option<String>,
}
