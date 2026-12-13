use serde::{Deserialize, Serialize};

use super::ModelParameterPreset;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct Assistant {
    pub id: String,
    pub name: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub role: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
    pub system_prompt: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub user_prompt: Option<String>,
    pub model_id: String, // Foreign key to models table

    /// Reference to parameter preset
    #[cfg_attr(feature = "ts", ts(optional))]
    pub model_parameter_preset_id: Option<String>,

    /// The full preset data (populated via JOIN, not stored directly)
    #[serde(skip_serializing_if = "Option::is_none")]
    #[cfg_attr(feature = "ts", ts(optional))]
    pub preset: Option<ModelParameterPreset>,

    /// Tool IDs associated with this assistant (builtin tools + MCP servers)
    /// Populated from assistant_tools junction table
    #[serde(default)]
    pub tool_ids: Vec<String>,

    /// Skill IDs associated with this assistant
    /// Populated from assistant_skills junction table
    #[serde(default)]
    pub skill_ids: Vec<String>,

    // Avatar fields
    pub avatar_type: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_bg: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_text: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_image_path: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_image_url: Option<String>,

    #[cfg_attr(feature = "ts", ts(optional))]
    pub group_name: Option<String>,
    pub is_starred: bool,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct CreateAssistantRequest {
    pub name: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub role: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
    pub system_prompt: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub user_prompt: Option<String>,
    pub model_id: String, // Foreign key to models table

    /// Reference to parameter preset (optional - will use default if not specified)
    #[cfg_attr(feature = "ts", ts(optional))]
    pub model_parameter_preset_id: Option<String>,

    /// Tool IDs to associate (builtin tools + MCP servers)
    #[cfg_attr(feature = "ts", ts(optional))]
    pub tool_ids: Option<Vec<String>>,

    /// Skill IDs to associate
    #[cfg_attr(feature = "ts", ts(optional))]
    pub skill_ids: Option<Vec<String>>,

    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_type: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_bg: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_text: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_image_path: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_image_url: Option<String>,

    #[cfg_attr(feature = "ts", ts(optional))]
    pub group_name: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub is_starred: Option<bool>,
}
