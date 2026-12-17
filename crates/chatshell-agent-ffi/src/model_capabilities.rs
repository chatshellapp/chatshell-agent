//! Model capabilities from the shared models.dev snapshot
//! (`chatshell_agent_core::model_capabilities`).
//!
//! Names differ from the core types because the apps keep their own
//! `ModelCapabilities` and `ModelCapabilityStore` as thin wrappers.

use std::path::PathBuf;

use chatshell_agent_core::model_capabilities::{
    self as core, CapabilitiesCache, CapabilitiesCacheInfo, CapabilitiesSource,
};

use crate::{AgentError, RUNTIME};

/// What a model can do. `None` is unknown, which callers treat as capable.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct ModelCapabilityInfo {
    pub supports_tool_use: Option<bool>,
    pub supports_vision: Option<bool>,
    pub supports_image_generation: Option<bool>,
    pub supports_reasoning: Option<bool>,
    pub max_context_length: Option<i64>,
    pub max_output_length: Option<i64>,
}

impl From<core::ModelCapabilities> for ModelCapabilityInfo {
    fn from(value: core::ModelCapabilities) -> Self {
        Self {
            supports_tool_use: value.supports_tool_use,
            supports_vision: value.supports_vision,
            supports_image_generation: value.supports_image_generation,
            supports_reasoning: value.supports_reasoning,
            max_context_length: value.max_context_length,
            max_output_length: value.max_output_length,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum CapabilitySource {
    /// The copy bundled with the app.
    Bundled,
    /// A models.dev refresh.
    ModelsDev,
    /// Nothing usable loaded.
    None,
}

impl From<CapabilitiesSource> for CapabilitySource {
    fn from(value: CapabilitiesSource) -> Self {
        match value {
            CapabilitiesSource::Bundled => Self::Bundled,
            CapabilitiesSource::ModelsDev => Self::ModelsDev,
            CapabilitiesSource::None => Self::None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct CapabilitySnapshotInfo {
    pub model_count: u64,
    /// Newest model update in the snapshot (YYYY-MM-DD).
    pub version: Option<String>,
    pub source: CapabilitySource,
}

impl From<CapabilitiesCacheInfo> for CapabilitySnapshotInfo {
    fn from(value: CapabilitiesCacheInfo) -> Self {
        Self {
            model_count: value.entry_count as u64,
            version: value.last_updated,
            source: value.source.into(),
        }
    }
}

/// The app's capability snapshot. A refreshed copy stored at
/// `persisted_path` wins over the `bundled` bytes.
#[derive(uniffi::Object)]
pub struct CapabilityCatalog {
    cache: CapabilitiesCache,
    persisted_path: PathBuf,
}

#[uniffi::export]
impl CapabilityCatalog {
    #[uniffi::constructor]
    pub fn new(persisted_path: String, bundled: Option<Vec<u8>>) -> std::sync::Arc<Self> {
        let persisted_path = PathBuf::from(persisted_path);
        let cache = CapabilitiesCache::load_preferred(&persisted_path, bundled.as_deref());
        std::sync::Arc::new(Self {
            cache,
            persisted_path,
        })
    }

    /// Capabilities of `model_id` under the stored provider type.
    pub fn resolve(&self, provider_type: String, model_id: String) -> ModelCapabilityInfo {
        self.cache.resolve(&provider_type, &model_id).into()
    }

    pub fn info(&self) -> CapabilitySnapshotInfo {
        self.cache.info().into()
    }

    /// Download models.dev, store it at the persisted path and use it from
    /// now on. Returns the model count; a failure changes nothing.
    ///
    /// Blocking: call it off the main thread. (Async FFI calls do not
    /// resume reliably under Robolectric.)
    pub fn refresh(&self) -> Result<u64, AgentError> {
        self.refresh_from(core::MODELS_DEV_URL.to_string())
    }

    /// [`Self::refresh`] from another URL (tests, mirrors).
    pub fn refresh_from(&self, url: String) -> Result<u64, AgentError> {
        RUNTIME
            .block_on(self.cache.refresh_from_url(&url, &self.persisted_path))
            .map(|count| count as u64)
            .map_err(|error| AgentError::Provider {
                message: format!("Refreshing model capabilities failed: {error}"),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMPACT: &[u8] =
        br#"{"version":"2026-05-01","providers":{"openai":{"gpt-x":[1,1,0,128000,16000,0]}}}"#;

    #[test]
    fn bundled_snapshot_resolves() {
        let dir = tempfile::tempdir().unwrap();
        let catalog = CapabilityCatalog::new(
            dir.path().join("refreshed.json").display().to_string(),
            Some(COMPACT.to_vec()),
        );
        assert_eq!(
            catalog.resolve("custom_openai".into(), "gpt-x".into()),
            ModelCapabilityInfo {
                supports_tool_use: Some(true),
                supports_vision: Some(true),
                supports_image_generation: Some(false),
                supports_reasoning: Some(false),
                max_context_length: Some(128000),
                max_output_length: Some(16000),
            }
        );
        assert_eq!(
            catalog.info(),
            CapabilitySnapshotInfo {
                model_count: 1,
                version: Some("2026-05-01".into()),
                source: CapabilitySource::Bundled,
            }
        );
    }

    #[test]
    fn persisted_snapshot_wins_and_a_failed_refresh_keeps_it() {
        let dir = tempfile::tempdir().unwrap();
        let persisted = dir.path().join("refreshed.json");
        std::fs::write(
            &persisted,
            br#"{"version":"2026-06-01","providers":{"p":{"m":[0,0,0,null,null]}}}"#,
        )
        .unwrap();
        let catalog =
            CapabilityCatalog::new(persisted.display().to_string(), Some(COMPACT.to_vec()));
        assert_eq!(catalog.info().source, CapabilitySource::ModelsDev);
        assert_eq!(
            catalog.resolve("p".into(), "m".into()).supports_tool_use,
            Some(false)
        );

        // Nothing listens on port 9: the refresh fails and nothing changes.
        let result = catalog.refresh_from("http://127.0.0.1:9/api.json".into());
        assert!(matches!(result, Err(AgentError::Provider { .. })));
        assert_eq!(catalog.info().version.as_deref(), Some("2026-06-01"));
    }
}
