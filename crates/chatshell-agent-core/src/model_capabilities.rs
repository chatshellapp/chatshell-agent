//! What a model can do, from the models.dev catalog.
//!
//! Every app resolves a model's capabilities from a snapshot of
//! <https://models.dev/api.json>. Desktop keeps the raw payload; the mobile
//! apps bundle and store a compact table (`model-capabilities.json`). Both
//! parse into a [`CapabilityTable`] and resolve through
//! [`CapabilityTable::resolve`], so a model gets the same answer everywhere.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};

/// The models.dev catalog.
pub const MODELS_DEV_URL: &str = "https://models.dev/api.json";

/// What a model can do. `None` is unknown, which callers treat as capable.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct ModelCapabilities {
    pub supports_tool_use: Option<bool>,
    pub supports_vision: Option<bool>,
    pub supports_image_generation: Option<bool>,
    pub supports_reasoning: Option<bool>,
    pub max_context_length: Option<i64>,
    pub max_output_length: Option<i64>,
}

/// Why a snapshot could not be read.
#[derive(Debug, thiserror::Error)]
pub enum CapabilityParseError {
    #[error("invalid capability snapshot: {0}")]
    Json(#[from] serde_json::Error),
    #[error("the snapshot lists no models")]
    Empty,
}

/// A parsed capability snapshot: models by provider key, and the snapshot's
/// data version.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CapabilityTable {
    providers: BTreeMap<String, BTreeMap<String, ModelCapabilities>>,
    version: Option<String>,
}

// --- models.dev api.json ---

#[derive(Debug, Deserialize)]
struct RawProvider {
    models: Option<HashMap<String, RawModel>>,
}

#[derive(Debug, Deserialize)]
struct RawModel {
    #[serde(default)]
    tool_call: Option<bool>,
    #[serde(default)]
    reasoning: Option<bool>,
    #[serde(default)]
    modalities: Option<RawModalities>,
    #[serde(default)]
    limit: Option<RawLimit>,
    /// models.dev data version stamp (YYYY-MM-DD).
    #[serde(default)]
    last_updated: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawModalities {
    #[serde(default)]
    input: Vec<String>,
    #[serde(default)]
    output: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct RawLimit {
    context: Option<i64>,
    output: Option<i64>,
}

impl From<&RawModel> for ModelCapabilities {
    fn from(raw: &RawModel) -> Self {
        let has = |list: &[String], kind: &str| list.iter().any(|s| s == kind);
        Self {
            supports_tool_use: raw.tool_call,
            // A model that lists input modalities but no image is text-only.
            supports_vision: raw
                .modalities
                .as_ref()
                .map(|m| has(&m.input, "image") || has(&m.input, "video")),
            supports_image_generation: raw.modalities.as_ref().map(|m| has(&m.output, "image")),
            supports_reasoning: raw.reasoning,
            max_context_length: raw.limit.as_ref().and_then(|l| l.context),
            max_output_length: raw.limit.as_ref().and_then(|l| l.output),
        }
    }
}

// --- the compact table ---
//
// `{"version": <date>, "providers": {<key>: {<model>: [toolUse, vision,
// reasoning, maxCtx, maxOut, imageGeneration?]}}}`: `1`, `0` or `null` per
// flag, a number or `null` per limit; `null` is unknown. The bundled tables
// predate the sixth cell, which is optional.

#[derive(Serialize, Deserialize)]
struct Compact {
    #[serde(default)]
    version: Option<String>,
    providers: BTreeMap<String, BTreeMap<String, Vec<serde_json::Value>>>,
}

fn flag(value: Option<&serde_json::Value>) -> Option<bool> {
    value.and_then(serde_json::Value::as_i64).map(|n| n != 0)
}

fn flag_cell(value: Option<bool>) -> serde_json::Value {
    value.map_or(serde_json::Value::Null, |b| i64::from(b).into())
}

fn limit_cell(value: Option<i64>) -> serde_json::Value {
    value.map_or(serde_json::Value::Null, Into::into)
}

/// The models.dev key of a provider type.
pub fn map_provider_type(provider_type: &str) -> &str {
    match provider_type {
        "gemini" => "google",
        "custom_openai" => "openai",
        "custom_anthropic" => "anthropic",
        _ => provider_type,
    }
}

impl CapabilityTable {
    /// A models.dev `api.json` payload. The version is the newest
    /// `last_updated` across its models. A payload without models is an
    /// error, so a broken download never replaces a usable snapshot.
    pub fn from_models_dev(data: &[u8]) -> Result<Self, CapabilityParseError> {
        let raw: HashMap<String, RawProvider> = serde_json::from_slice(data)?;
        let mut table = Self::default();
        for (key, provider) in raw {
            let Some(models) = provider.models.filter(|m| !m.is_empty()) else {
                continue;
            };
            let mut entries = BTreeMap::new();
            for (model_id, model) in &models {
                entries.insert(model_id.clone(), ModelCapabilities::from(model));
                if let Some(stamp) = &model.last_updated
                    && table
                        .version
                        .as_deref()
                        .is_none_or(|cur| stamp.as_str() > cur)
                {
                    table.version = Some(stamp.clone());
                }
            }
            table.providers.insert(key, entries);
        }
        if table.providers.is_empty() {
            return Err(CapabilityParseError::Empty);
        }
        Ok(table)
    }

    /// The compact table the mobile apps bundle and store.
    pub fn from_compact(data: &[u8]) -> Result<Self, CapabilityParseError> {
        let compact: Compact = serde_json::from_slice(data)?;
        let providers = compact
            .providers
            .into_iter()
            .map(|(key, models)| {
                let entries = models
                    .into_iter()
                    .filter(|(_, row)| row.len() >= 5)
                    .map(|(model, row)| {
                        let caps = ModelCapabilities {
                            supports_tool_use: flag(row.first()),
                            supports_vision: flag(row.get(1)),
                            supports_reasoning: flag(row.get(2)),
                            max_context_length: row.get(3).and_then(serde_json::Value::as_i64),
                            max_output_length: row.get(4).and_then(serde_json::Value::as_i64),
                            supports_image_generation: flag(row.get(5)),
                        };
                        (model, caps)
                    })
                    .collect();
                (key, entries)
            })
            .collect();
        Ok(Self {
            providers,
            version: compact.version,
        })
    }

    /// This table as the compact JSON [`Self::from_compact`] reads back.
    pub fn to_compact(&self) -> Vec<u8> {
        let providers = self
            .providers
            .iter()
            .map(|(key, models)| {
                let rows = models
                    .iter()
                    .map(|(model, c)| {
                        let mut row = vec![
                            flag_cell(c.supports_tool_use),
                            flag_cell(c.supports_vision),
                            flag_cell(c.supports_reasoning),
                            limit_cell(c.max_context_length),
                            limit_cell(c.max_output_length),
                        ];
                        if c.supports_image_generation.is_some() {
                            row.push(flag_cell(c.supports_image_generation));
                        }
                        (model.clone(), row)
                    })
                    .collect();
                (key.clone(), rows)
            })
            .collect();
        let compact = Compact {
            version: self.version.clone(),
            providers,
        };
        serde_json::to_vec(&compact).unwrap_or_default()
    }

    /// The newest model update in the snapshot (YYYY-MM-DD).
    pub fn version(&self) -> Option<&str> {
        self.version.as_deref()
    }

    /// Models in the snapshot, across every provider.
    pub fn model_count(&self) -> usize {
        self.providers.values().map(BTreeMap::len).sum()
    }

    /// The capabilities of `model_id` under `provider_type`: a direct match
    /// under the mapped provider key, then the org of an `org/model` id
    /// (OpenRouter style) with the bare and the full id, then the same id
    /// under any provider (aliases), else all unknown.
    pub fn resolve(&self, provider_type: &str, model_id: &str) -> ModelCapabilities {
        let find =
            |provider: &str, model: &str| self.providers.get(provider).and_then(|m| m.get(model));
        if let Some(caps) = find(map_provider_type(provider_type), model_id) {
            return caps.clone();
        }
        if let Some((org, bare)) = model_id.split_once('/') {
            let org = map_provider_type(org);
            if let Some(caps) = find(org, bare).or_else(|| find(org, model_id)) {
                return caps.clone();
            }
        }
        self.providers
            .values()
            .find_map(|models| models.get(model_id))
            .cloned()
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models_dev() -> Vec<u8> {
        serde_json::json!({
            "openai": {
                "name": "OpenAI",
                "models": {
                    "gpt-x": {
                        "tool_call": true,
                        "reasoning": false,
                        "limit": { "context": 4096, "output": 1024 },
                        "modalities": { "input": ["text", "image"], "output": ["text"] },
                        "last_updated": "2026-01-02"
                    },
                    "painter": {
                        "modalities": { "input": ["text"], "output": ["image"] },
                        "last_updated": "2026-03-04"
                    }
                }
            },
            "google": { "models": { "gemini-z": { "tool_call": false } } },
            "empty": { "models": {} },
            "no-models": { "name": "x" }
        })
        .to_string()
        .into_bytes()
    }

    #[test]
    fn reads_models_dev_payloads() {
        let table = CapabilityTable::from_models_dev(&models_dev()).unwrap();
        assert_eq!(table.model_count(), 3);
        assert_eq!(table.version(), Some("2026-03-04"));
        assert_eq!(
            table.resolve("openai", "gpt-x"),
            ModelCapabilities {
                supports_tool_use: Some(true),
                supports_vision: Some(true),
                supports_image_generation: Some(false),
                supports_reasoning: Some(false),
                max_context_length: Some(4096),
                max_output_length: Some(1024),
            }
        );
        let painter = table.resolve("openai", "painter");
        assert_eq!(painter.supports_vision, Some(false));
        assert_eq!(painter.supports_image_generation, Some(true));
        assert_eq!(painter.supports_tool_use, None);
    }

    #[test]
    fn rejects_unusable_models_dev_payloads() {
        assert!(CapabilityTable::from_models_dev(b"garbage").is_err());
        assert!(matches!(
            CapabilityTable::from_models_dev(b"{}"),
            Err(CapabilityParseError::Empty)
        ));
    }

    #[test]
    fn resolves_aliases_orgs_and_unknowns() {
        let table = CapabilityTable::from_models_dev(&models_dev()).unwrap();
        // Provider-type aliases.
        assert_eq!(
            table.resolve("custom_openai", "gpt-x").max_context_length,
            Some(4096)
        );
        assert_eq!(
            table.resolve("gemini", "gemini-z").supports_tool_use,
            Some(false)
        );
        // An OpenRouter "org/model" id under its org.
        assert_eq!(
            table
                .resolve("openrouter", "openai/gpt-x")
                .max_output_length,
            Some(1024)
        );
        assert_eq!(
            table
                .resolve("openrouter", "gemini/gemini-z")
                .supports_tool_use,
            Some(false)
        );
        // The same id under any provider.
        assert_eq!(
            table.resolve("ollama", "gemini-z").supports_tool_use,
            Some(false)
        );
        assert_eq!(
            table.resolve("openai", "nope"),
            ModelCapabilities::default()
        );
    }

    #[test]
    fn compact_round_trips() {
        let table = CapabilityTable::from_models_dev(&models_dev()).unwrap();
        let back = CapabilityTable::from_compact(&table.to_compact()).unwrap();
        assert_eq!(back, table);
    }

    #[test]
    fn reads_the_bundled_compact_rows() {
        let data = br#"{"version":"2026-01-02","providers":{"openai":{"a":[1,0,null,128000,null],"short":[1,0]},"x":{}}}"#;
        let table = CapabilityTable::from_compact(data).unwrap();
        assert_eq!(table.version(), Some("2026-01-02"));
        assert_eq!(table.model_count(), 1);
        assert_eq!(
            table.resolve("openai", "a"),
            ModelCapabilities {
                supports_tool_use: Some(true),
                supports_vision: Some(false),
                supports_reasoning: None,
                max_context_length: Some(128_000),
                ..Default::default()
            }
        );
        assert!(CapabilityTable::from_compact(b"{}").is_err());
    }
}
