use serde::{Deserialize, Serialize};
use sqlx::FromRow;

#[derive(Debug, Clone, Serialize, Deserialize, FromRow)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct Provider {
    pub id: String,
    pub name: String,          // Display name, e.g., "Ollama Local", "OpenAI"
    pub provider_type: String, // Type: ollama, openai, openrouter, custom_openai, custom_anthropic
    #[cfg_attr(feature = "ts", ts(optional))]
    pub api_key: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub base_url: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub api_style: Option<String>, // "responses" | "chat_completions" (only for custom_openai)
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
    pub is_enabled: bool,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct CreateProviderRequest {
    pub name: String,
    pub provider_type: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub api_key: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub base_url: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub api_style: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub is_enabled: Option<bool>,
}
