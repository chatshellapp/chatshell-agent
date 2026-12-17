//! The models.dev capability snapshot for the mobile apps.
//!
//! Parsing, the compact table format, and resolution are the core's
//! ([`core::model_capabilities`]), the same desktop uses; the apps keep
//! loading, storing, and downloading the snapshot.

use chatshell_agent_core as core;
use core::model_capabilities as caps;

/// What a model can do. `None` is unknown, which callers treat as capable.
#[derive(Debug, Clone, Default, PartialEq, Eq, uniffi::Record)]
pub struct ModelCapabilityInfo {
    pub supports_tool_use: Option<bool>,
    pub supports_vision: Option<bool>,
    pub supports_image_generation: Option<bool>,
    pub supports_reasoning: Option<bool>,
    pub max_context_length: Option<i64>,
    pub max_output_length: Option<i64>,
}

impl From<caps::ModelCapabilities> for ModelCapabilityInfo {
    fn from(c: caps::ModelCapabilities) -> Self {
        Self {
            supports_tool_use: c.supports_tool_use,
            supports_vision: c.supports_vision,
            supports_image_generation: c.supports_image_generation,
            supports_reasoning: c.supports_reasoning,
            max_context_length: c.max_context_length,
            max_output_length: c.max_output_length,
        }
    }
}

/// A snapshot could not be read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, uniffi::Error)]
pub enum CapabilityTableError {
    #[error("{message}")]
    Invalid { message: String },
}

impl From<caps::CapabilityParseError> for CapabilityTableError {
    fn from(e: caps::CapabilityParseError) -> Self {
        Self::Invalid {
            message: e.to_string(),
        }
    }
}

/// A parsed capability snapshot.
#[derive(Debug, uniffi::Object)]
pub struct ModelCapabilityTable {
    table: caps::CapabilityTable,
}

#[uniffi::export]
impl ModelCapabilityTable {
    /// A table with no models: every model resolves as unknown.
    #[uniffi::constructor]
    pub fn empty() -> Self {
        Self {
            table: caps::CapabilityTable::default(),
        }
    }

    /// The compact table (`model-capabilities.json`).
    #[uniffi::constructor]
    pub fn from_compact(data: Vec<u8>) -> Result<Self, CapabilityTableError> {
        Ok(Self {
            table: caps::CapabilityTable::from_compact(&data)?,
        })
    }

    /// A models.dev `api.json` payload; one without models is an error.
    #[uniffi::constructor]
    pub fn from_models_dev(data: Vec<u8>) -> Result<Self, CapabilityTableError> {
        Ok(Self {
            table: caps::CapabilityTable::from_models_dev(&data)?,
        })
    }

    /// This table as compact JSON, for storing a refreshed snapshot.
    pub fn compact(&self) -> Vec<u8> {
        self.table.to_compact()
    }

    /// The newest model update in the snapshot (YYYY-MM-DD).
    pub fn version(&self) -> Option<String> {
        self.table.version().map(String::from)
    }

    /// Models in the snapshot, across every provider.
    pub fn model_count(&self) -> u32 {
        u32::try_from(self.table.model_count()).unwrap_or(u32::MAX)
    }

    /// The capabilities of `model_id` under `provider_type`.
    pub fn resolve(&self, provider_type: String, model_id: String) -> ModelCapabilityInfo {
        self.table.resolve(&provider_type, &model_id).into()
    }
}

/// The models.dev catalog URL.
#[uniffi::export]
pub fn models_dev_url() -> String {
    caps::MODELS_DEV_URL.to_string()
}
