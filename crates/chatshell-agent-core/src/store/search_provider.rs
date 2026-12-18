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

#[cfg(test)]
mod tests {
    use super::*;

    // ---- SearchProvider identifiers ----

    #[test]
    fn all_lists_every_provider_once() {
        let all = SearchProvider::all();
        assert_eq!(all.len(), 3);
        let mut ids: Vec<_> = all.iter().map(|p| p.id()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), all.len(), "duplicate provider id");
        for expected in ["duckduckgo", "yahoo", "bing"] {
            assert!(ids.contains(&expected), "missing id {expected}");
        }
    }

    #[test]
    fn display_name_and_id_are_stable() {
        assert_eq!(SearchProvider::DuckDuckGo.display_name(), "DuckDuckGo");
        assert_eq!(SearchProvider::Yahoo.display_name(), "Yahoo");
        assert_eq!(SearchProvider::DuckDuckGo.id(), "duckduckgo");
        assert_eq!(SearchProvider::Yahoo.id(), "yahoo");
        assert_eq!(SearchProvider::Bing.display_name(), "Bing");
        assert_eq!(SearchProvider::Bing.id(), "bing");
    }

    #[test]
    fn display_renders_the_settings_id() {
        assert_eq!(SearchProvider::DuckDuckGo.to_string(), "duckduckgo");
        assert_eq!(SearchProvider::Yahoo.to_string(), "yahoo");
        assert_eq!(SearchProvider::Bing.to_string(), "bing");
    }

    #[test]
    fn from_id_parses_known_ids_case_insensitively() {
        assert_eq!(
            SearchProvider::from_id("duckduckgo"),
            Some(SearchProvider::DuckDuckGo)
        );
        assert_eq!(
            SearchProvider::from_id("YAHOO"),
            Some(SearchProvider::Yahoo)
        );
        assert_eq!(SearchProvider::from_id("BING"), Some(SearchProvider::Bing));
    }

    #[test]
    fn from_id_rejects_unknown_identifiers() {
        assert_eq!(SearchProvider::from_id("google"), None);
        assert_eq!(SearchProvider::from_id(""), None);
        // No trimming: whitespace-padded ids do not match.
        assert_eq!(SearchProvider::from_id(" duckduckgo"), None);
    }

    #[test]
    fn default_provider_is_duckduckgo() {
        assert_eq!(SearchProvider::default(), SearchProvider::DuckDuckGo);
    }

    // ---- region-aware default ----

    #[test]
    fn for_timezone_maps_cn_zones_to_bing() {
        for tz in CN_TIMEZONES {
            assert_eq!(
                SearchProvider::for_timezone(tz),
                SearchProvider::Bing,
                "{tz}"
            );
        }
    }

    #[test]
    fn for_timezone_keeps_global_default_elsewhere() {
        // Greater-China regions where DuckDuckGo is reachable stay global,
        // as does everything unrecognized.
        for tz in [
            "Asia/Hong_Kong",
            "Asia/Macau",
            "Asia/Taipei",
            "America/Los_Angeles",
            "Europe/Berlin",
            "",
            "not-a-zone",
        ] {
            assert_eq!(
                SearchProvider::for_timezone(tz),
                SearchProvider::DuckDuckGo,
                "{tz}"
            );
        }
    }

    // ---- SearchProvider serde ----

    #[test]
    fn provider_serde_roundtrips_through_lowercase_names() {
        for (provider, name) in [
            (SearchProvider::DuckDuckGo, "duckduckgo"),
            (SearchProvider::Yahoo, "yahoo"),
            (SearchProvider::Bing, "bing"),
        ] {
            let json = serde_json::to_string(&provider).unwrap();
            assert_eq!(json, format!("\"{name}\""));
            let parsed: SearchProvider = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, provider);
        }
    }

    #[test]
    fn provider_deserialize_rejects_variant_case_and_unknown_names() {
        // rename_all = "lowercase" is exact: original variant casing fails.
        assert!(serde_json::from_str::<SearchProvider>("\"DuckDuckGo\"").is_err());
        assert!(serde_json::from_str::<SearchProvider>("\"google\"").is_err());
        assert!(serde_json::from_str::<SearchProvider>("null").is_err());
    }
}
