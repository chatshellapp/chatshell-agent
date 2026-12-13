use serde::{Deserialize, Serialize};
use sqlx::FromRow;

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct User {
    pub id: String,
    pub username: String,
    pub display_name: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub email: Option<String>,
    pub avatar_type: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_bg: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_text: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_image_path: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub avatar_image_url: Option<String>,
    pub is_self: bool,
    pub status: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub last_seen_at: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct CreateUserRequest {
    pub username: String,
    pub display_name: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub email: Option<String>,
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
    pub is_self: Option<bool>,
}
