use serde::{Deserialize, Serialize};
use sqlx::FromRow;

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct Prompt {
    pub id: String,
    pub name: String,
    pub content: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub category: Option<String>,
    pub is_system: bool,
    pub is_starred: bool,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct CreatePromptRequest {
    pub name: String,
    pub content: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub category: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub is_system: Option<bool>,
}
