//! The web search engine setting: which engine, and the region default.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Supported search engine providers
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SearchProvider {
    #[default]
    DuckDuckGo,
    Yahoo,
    Bing,
}

/// Mainland-China timezones, including the legacy IANA aliases Apple
/// platforms still report (Chongqing/Harbin/Kashgar). DuckDuckGo and Yahoo
/// are unreachable from the mainland, so these users get Bing by default.
pub const CN_TIMEZONES: &[&str] = &[
    "Asia/Shanghai",
    "Asia/Urumqi",
    "Asia/Chongqing",
    "Asia/Harbin",
    "Asia/Kashgar",
];

impl SearchProvider {
    /// Get all available providers
    pub fn all() -> Vec<SearchProvider> {
        vec![
            SearchProvider::DuckDuckGo,
            SearchProvider::Yahoo,
            SearchProvider::Bing,
        ]
    }

    /// Get the provider's display name
    pub fn display_name(&self) -> &'static str {
        match self {
            SearchProvider::DuckDuckGo => "DuckDuckGo",
            SearchProvider::Yahoo => "Yahoo",
            SearchProvider::Bing => "Bing",
        }
    }

    /// Get the provider's identifier (used in settings)
    pub fn id(&self) -> &'static str {
        match self {
            SearchProvider::DuckDuckGo => "duckduckgo",
            SearchProvider::Yahoo => "yahoo",
            SearchProvider::Bing => "bing",
        }
    }

    /// Parse from string identifier
    pub fn from_id(id: &str) -> Option<SearchProvider> {
        match id.to_lowercase().as_str() {
            "duckduckgo" => Some(SearchProvider::DuckDuckGo),
            "yahoo" => Some(SearchProvider::Yahoo),
            "bing" => Some(SearchProvider::Bing),
            _ => None,
        }
    }

    /// Map an IANA timezone to the engine used when the user has not chosen
    /// one: Bing in mainland-China timezones, the global default elsewhere.
    pub fn for_timezone(tz: &str) -> SearchProvider {
        if CN_TIMEZONES.contains(&tz) {
            SearchProvider::Bing
        } else {
            SearchProvider::DuckDuckGo
        }
    }

    /// The engine used when the user has not chosen one, resolved from the
    /// system timezone (`iana-time-zone` normalizes every platform to IANA
    /// ids, mapping Windows' "China Standard Time" to "Asia/Shanghai").
    /// Resolved per call and never persisted, so the user's explicit choice
    /// stays the only stored preference. Falls back to the global default
    /// when the platform timezone cannot be read.
    pub fn region_default() -> SearchProvider {
        iana_time_zone::get_timezone()
            .map(|tz| SearchProvider::for_timezone(&tz))
            .unwrap_or_default()
    }
}

impl fmt::Display for SearchProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.id())
    }
}
