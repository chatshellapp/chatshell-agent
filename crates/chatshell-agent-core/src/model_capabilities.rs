//! What a model can do (tools, vision, reasoning, image output, limits),
//! from the models.dev catalog. Shared by desktop, iOS and Android.
//!
//! A snapshot is read from one of two shapes:
//! - the raw `https://models.dev/api.json` payload (desktop bundles it), or
//! - the compact table mobile bundles and every refresh writes:
//!   `{"version": "<YYYY-MM-DD>", "providers": {"<key>": {"<model>":
//!   [toolUse, vision, reasoning, maxContext, maxOutput, imageOutput]}}}`,
//!   where a flag is `1`, `0` or `null` and a limit a number or `null`.
//!   The sixth column is optional (older tables have five).
//!
//! `None` everywhere means unknown, which callers treat as capable.

use std::collections::HashMap;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::{RwLock, RwLockReadGuard};

/// Where a refresh downloads the catalog from.
pub const MODELS_DEV_URL: &str = "https://models.dev/api.json";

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

/// Provenance of the active snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
#[serde(rename_all = "snake_case")]
pub enum CapabilitiesSource {
    /// The copy bundled with the app.
    Bundled,
    /// A snapshot fetched from models.dev, this session or by an earlier
    /// refresh.
    ModelsDev,
    /// No usable snapshot loaded.
    None,
}

/// Version and status of the active snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct CapabilitiesCacheInfo {
    pub entry_count: usize,
    /// Newest `last_updated` across models (YYYY-MM-DD); the snapshot's data version.
    pub last_updated: Option<String>,
    pub source: CapabilitiesSource,
}

/// A parsed snapshot: models by models.dev provider key, then model id.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CapabilitySnapshot {
    pub providers: HashMap<String, HashMap<String, ModelCapabilities>>,
    /// Newest `last_updated` across models (YYYY-MM-DD).
    pub version: Option<String>,
}

impl CapabilitySnapshot {
    /// Read either a raw models.dev payload or a compact table. A payload
    /// in which no model is recognized is an error, not an empty catalog.
    pub fn parse(data: &[u8]) -> anyhow::Result<Self> {
        let root: Value = serde_json::from_slice(data)?;
        let object = root
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("capability snapshot is not a JSON object"))?;
        let snapshot = match object.get("providers") {
            Some(Value::Object(providers)) if is_compact(providers) => {
                Self::from_compact(providers, object.get("version"))
            }
            _ => Self::from_models_dev(object),
        };
        if snapshot.model_count() == 0 {
            anyhow::bail!("capability snapshot lists no models");
        }
        Ok(snapshot)
    }

    fn from_models_dev(root: &serde_json::Map<String, Value>) -> Self {
        let mut providers = HashMap::new();
        let mut version: Option<String> = None;
        for (provider_key, provider) in root {
            let Some(models) = provider.get("models").and_then(Value::as_object) else {
                continue;
            };
            let mut entries = HashMap::new();
            for (model_id, raw) in models {
                let Ok(raw) = serde_json::from_value::<RawModel>(raw.clone()) else {
                    continue;
                };
                if let Some(stamp) = &raw.last_updated
                    && version
                        .as_deref()
                        .is_none_or(|current| stamp.as_str() > current)
                {
                    version = Some(stamp.clone());
                }
                entries.insert(model_id.clone(), raw.capabilities());
            }
            if !entries.is_empty() {
                providers.insert(provider_key.clone(), entries);
            }
        }
        Self { providers, version }
    }

    fn from_compact(providers: &serde_json::Map<String, Value>, version: Option<&Value>) -> Self {
        let mut table = HashMap::new();
        for (provider_key, models) in providers {
            let Some(models) = models.as_object() else {
                continue;
            };
            let mut entries = HashMap::new();
            for (model_id, row) in models {
                let Some(row) = row.as_array().filter(|row| row.len() >= 5) else {
                    continue;
                };
                let flag = |index: usize| row.get(index).and_then(Value::as_i64).map(|v| v != 0);
                let limit = |index: usize| row.get(index).and_then(Value::as_i64);
                entries.insert(
                    model_id.clone(),
                    ModelCapabilities {
                        supports_tool_use: flag(0),
                        supports_vision: flag(1),
                        supports_reasoning: flag(2),
                        max_context_length: limit(3),
                        max_output_length: limit(4),
                        supports_image_generation: flag(5),
                    },
                );
            }
            table.insert(provider_key.clone(), entries);
        }
        Self {
            providers: table,
            version: version.and_then(Value::as_str).map(str::to_string),
        }
    }

    /// The compact table of this snapshot (what a refresh persists).
    pub fn to_compact(&self) -> Vec<u8> {
        fn flag(value: Option<bool>) -> Value {
            value.map_or(Value::Null, |v| json!(if v { 1 } else { 0 }))
        }
        fn limit(value: Option<i64>) -> Value {
            value.map_or(Value::Null, |v| json!(v))
        }
        // Sorted keys keep the output stable, so a regenerated bundle diffs cleanly.
        let mut providers = serde_json::Map::new();
        let mut keys: Vec<_> = self.providers.keys().collect();
        keys.sort();
        for key in keys {
            let models = &self.providers[key];
            let mut ids: Vec<_> = models.keys().collect();
            ids.sort();
            let mut rows = serde_json::Map::new();
            for id in ids {
                let caps = &models[id];
                rows.insert(
                    id.clone(),
                    json!([
                        flag(caps.supports_tool_use),
                        flag(caps.supports_vision),
                        flag(caps.supports_reasoning),
                        limit(caps.max_context_length),
                        limit(caps.max_output_length),
                        flag(caps.supports_image_generation),
                    ]),
                );
            }
            providers.insert(key.clone(), Value::Object(rows));
        }
        serde_json::to_vec(&json!({ "version": self.version, "providers": providers }))
            .expect("a JSON value always serializes")
    }

    pub fn model_count(&self) -> usize {
        self.providers.values().map(HashMap::len).sum()
    }

    /// Capabilities of `model_id` under the stored provider type.
    ///
    /// 1. The model under the provider's models.dev key.
    /// 2. For `org/model` ids (OpenRouter and other routers), the model
    ///    under the org's key, bare and then whole.
    /// 3. The same model id under any provider (aliases, gateways).
    /// 4. Unknown.
    pub fn resolve(&self, provider_type: &str, model_id: &str) -> ModelCapabilities {
        let lookup = |provider: &str, model: &str| {
            self.providers
                .get(provider)
                .and_then(|models| models.get(model))
        };
        if let Some(caps) = lookup(models_dev_key(provider_type), model_id) {
            return caps.clone();
        }
        if let Some((org, bare)) = model_id.split_once('/') {
            let org = models_dev_key(org);
            if let Some(caps) = lookup(org, bare).or_else(|| lookup(org, model_id)) {
                return caps.clone();
            }
        }
        // Several providers can list the same id; take the first by key so
        // the answer does not depend on hash order.
        let mut keys: Vec<_> = self.providers.keys().collect();
        keys.sort();
        keys.into_iter()
            .find_map(|key| self.providers[key].get(model_id))
            .cloned()
            .unwrap_or_default()
    }
}

/// Whether a `providers` object holds compact rows (arrays), not
/// models.dev provider objects (which would never sit under that key).
fn is_compact(providers: &serde_json::Map<String, Value>) -> bool {
    providers
        .values()
        .filter_map(Value::as_object)
        .flat_map(|models| models.values())
        .next()
        .is_none_or(Value::is_array)
}

/// The models.dev provider key for a stored provider type (or for the org
/// part of an `org/model` id). Unlisted types are used as they are.
pub fn models_dev_key(provider_type: &str) -> &str {
    match provider_type {
        "gemini" => "google",
        "custom_openai" | "chatgpt" => "openai",
        "custom_anthropic" => "anthropic",
        "copilot" => "github-copilot",
        "moonshot" => "moonshotai",
        "together" => "togetherai",
        "minimax_cn" => "minimax-cn",
        "fireworks" => "fireworks-ai",
        "zhipu" => "zhipuai",
        "zai_coding" => "zai-coding-plan",
        "opencode_go" => "opencode-go",
        "dashscope" => "alibaba",
        "doubao" => "volcengine",
        "tokenhub" => "tencent-tokenhub",
        "mimo" => "xiaomi",
        other => other,
    }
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

impl RawModel {
    fn capabilities(&self) -> ModelCapabilities {
        let has = |list: &[String], kind: &str| list.iter().any(|item| item == kind);
        ModelCapabilities {
            supports_tool_use: self.tool_call,
            // A model that lists input modalities without image or video is text-only.
            supports_vision: self
                .modalities
                .as_ref()
                .map(|m| has(&m.input, "image") || has(&m.input, "video")),
            supports_image_generation: self.modalities.as_ref().map(|m| has(&m.output, "image")),
            supports_reasoning: self.reasoning,
            max_context_length: self.limit.as_ref().and_then(|l| l.context),
            max_output_length: self.limit.as_ref().and_then(|l| l.output),
        }
    }
}

/// The active snapshot, swappable by a refresh. Lookups are synchronous.
pub struct CapabilitiesCache {
    state: RwLock<(CapabilitySnapshot, CapabilitiesSource)>,
}

impl Default for CapabilitiesCache {
    fn default() -> Self {
        Self::new()
    }
}

impl CapabilitiesCache {
    /// An empty cache: every lookup is unknown.
    pub fn new() -> Self {
        Self {
            state: RwLock::new((CapabilitySnapshot::default(), CapabilitiesSource::None)),
        }
    }

    pub fn with_snapshot(snapshot: CapabilitySnapshot, source: CapabilitiesSource) -> Self {
        Self {
            state: RwLock::new((snapshot, source)),
        }
    }

    /// Load the preferred snapshot: a persisted refresh wins over the
    /// bundled copy; a missing or unreadable persisted file falls back to
    /// the bundled bytes; with neither the cache is empty.
    pub fn load_preferred(persisted: &Path, bundled: Option<&[u8]>) -> Self {
        match std::fs::read(persisted)
            .map_err(anyhow::Error::from)
            .and_then(|data| CapabilitySnapshot::parse(&data))
        {
            Ok(snapshot) => {
                tracing::info!(
                    "Loaded {} model capability entries from {}",
                    snapshot.model_count(),
                    persisted.display()
                );
                return Self::with_snapshot(snapshot, CapabilitiesSource::ModelsDev);
            }
            Err(error) => tracing::info!(
                "No usable persisted model capabilities at {} ({error}); using the bundled copy",
                persisted.display()
            ),
        }
        match bundled.map(CapabilitySnapshot::parse) {
            Some(Ok(snapshot)) => Self::with_snapshot(snapshot, CapabilitiesSource::Bundled),
            Some(Err(error)) => {
                tracing::warn!("Bundled model capabilities unusable: {error}");
                Self::new()
            }
            None => Self::new(),
        }
    }

    fn read(&self) -> RwLockReadGuard<'_, (CapabilitySnapshot, CapabilitiesSource)> {
        // A panic while swapping the snapshot cannot leave it half-written.
        self.state
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn resolve(&self, provider_type: &str, model_id: &str) -> ModelCapabilities {
        self.read().0.resolve(provider_type, model_id)
    }

    pub fn info(&self) -> CapabilitiesCacheInfo {
        let state = self.read();
        CapabilitiesCacheInfo {
            entry_count: state.0.model_count(),
            last_updated: state.0.version.clone(),
            source: state.1,
        }
    }

    /// Validate `data`, persist its compact table to `persist_path`, then
    /// make it the active snapshot. A malformed payload changes nothing,
    /// on disk or in memory. Returns the model count.
    pub fn install_and_persist(&self, data: &[u8], persist_path: &Path) -> anyhow::Result<usize> {
        let snapshot = CapabilitySnapshot::parse(data)?;
        if let Some(parent) = persist_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // Write then rename, so a crash never leaves half a file to load.
        let partial = persist_path.with_extension("partial");
        std::fs::write(&partial, snapshot.to_compact())?;
        std::fs::rename(&partial, persist_path)?;
        let count = snapshot.model_count();
        *self
            .state
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) =
            (snapshot, CapabilitiesSource::ModelsDev);
        Ok(count)
    }

    /// Download `url` (models.dev), then [`Self::install_and_persist`].
    pub async fn refresh_from_url(&self, url: &str, persist_path: &Path) -> anyhow::Result<usize> {
        let response = crate::create_http_client()
            .get(url)
            .send()
            .await?
            .error_for_status()?;
        let data = response.bytes().await?;
        self.install_and_persist(&data, persist_path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn models_dev(model_id: &str, tool_call: bool) -> Vec<u8> {
        json!({
            "test-provider": {
                "id": "test-provider",
                "models": {
                    model_id: {
                        "tool_call": tool_call,
                        "reasoning": false,
                        "limit": { "context": 4096, "output": 1024 },
                        "modalities": { "input": ["text", "image"], "output": ["text", "image"] },
                        "last_updated": "2026-01-02"
                    }
                }
            }
        })
        .to_string()
        .into_bytes()
    }

    fn caps(tool: bool) -> ModelCapabilities {
        ModelCapabilities {
            supports_tool_use: Some(tool),
            ..Default::default()
        }
    }

    fn snapshot(rows: &[(&str, &str, ModelCapabilities)]) -> CapabilitySnapshot {
        let mut snapshot = CapabilitySnapshot::default();
        for (provider, model, caps) in rows {
            snapshot
                .providers
                .entry(provider.to_string())
                .or_default()
                .insert(model.to_string(), caps.clone());
        }
        snapshot
    }

    #[test]
    fn parses_models_dev_rows() {
        let parsed = CapabilitySnapshot::parse(&models_dev("m", true)).unwrap();
        assert_eq!(parsed.version.as_deref(), Some("2026-01-02"));
        assert_eq!(
            parsed.resolve("test-provider", "m"),
            ModelCapabilities {
                supports_tool_use: Some(true),
                supports_vision: Some(true),
                supports_image_generation: Some(true),
                supports_reasoning: Some(false),
                max_context_length: Some(4096),
                max_output_length: Some(1024),
            }
        );
    }

    #[test]
    fn missing_fields_are_unknown_and_text_only_inputs_are_not_vision() {
        let data = json!({
            "p": { "models": {
                "bare": {},
                "text": { "modalities": { "input": ["text"], "output": ["text"] } }
            } }
        })
        .to_string();
        let parsed = CapabilitySnapshot::parse(data.as_bytes()).unwrap();
        assert_eq!(parsed.resolve("p", "bare"), ModelCapabilities::default());
        let text = parsed.resolve("p", "text");
        assert_eq!(text.supports_vision, Some(false));
        assert_eq!(text.supports_image_generation, Some(false));
        assert_eq!(text.supports_tool_use, None);
    }

    #[test]
    fn compact_round_trip_keeps_every_field() {
        let original = CapabilitySnapshot::parse(&models_dev("m", true)).unwrap();
        let compact = original.to_compact();
        assert_eq!(CapabilitySnapshot::parse(&compact).unwrap(), original);
    }

    #[test]
    fn reads_five_column_compact_tables() {
        let data =
            br#"{"version":"2026-05-01","providers":{"openai":{"gpt-x":[1,0,null,128000,null]}}}"#;
        let parsed = CapabilitySnapshot::parse(data).unwrap();
        assert_eq!(parsed.version.as_deref(), Some("2026-05-01"));
        assert_eq!(
            parsed.resolve("openai", "gpt-x"),
            ModelCapabilities {
                supports_tool_use: Some(true),
                supports_vision: Some(false),
                supports_reasoning: None,
                max_context_length: Some(128000),
                max_output_length: None,
                supports_image_generation: None,
            }
        );
    }

    #[test]
    fn rejects_payloads_without_models() {
        assert!(CapabilitySnapshot::parse(b"not json").is_err());
        assert!(CapabilitySnapshot::parse(b"[]").is_err());
        assert!(CapabilitySnapshot::parse(b"{}").is_err());
        assert!(CapabilitySnapshot::parse(br#"{"providers":{}}"#).is_err());
    }

    #[test]
    fn resolve_order() {
        let table = snapshot(&[
            ("openai", "gpt-x", caps(true)),
            ("google", "gemini-y", caps(true)),
            ("anthropic", "anthropic/claude-z", caps(true)),
            ("zz-gateway", "alias-only", caps(false)),
            ("aa-gateway", "alias-only", caps(true)),
        ]);
        // Direct, through the provider-type mapping.
        assert_eq!(table.resolve("gemini", "gemini-y"), caps(true));
        assert_eq!(table.resolve("custom_openai", "gpt-x"), caps(true));
        // org/model: bare id under the org, then the whole id under it.
        assert_eq!(table.resolve("openrouter", "google/gemini-y"), caps(true));
        assert_eq!(
            table.resolve("openrouter", "anthropic/claude-z"),
            caps(true)
        );
        // Any provider, first by key.
        assert_eq!(table.resolve("ollama", "alias-only"), caps(true));
        // Unknown.
        assert_eq!(
            table.resolve("openai", "missing"),
            ModelCapabilities::default()
        );
    }

    #[test]
    fn catalog_provider_types_map_to_models_dev_keys() {
        assert_eq!(models_dev_key("copilot"), "github-copilot");
        assert_eq!(models_dev_key("moonshot"), "moonshotai");
        assert_eq!(models_dev_key("chatgpt"), "openai");
        assert_eq!(models_dev_key("openrouter"), "openrouter");
    }

    #[test]
    fn load_preferred_prefers_persisted_then_bundled_then_empty() {
        let dir = tempfile::tempdir().unwrap();
        let persisted = dir.path().join("persisted.json");
        let bundled = models_dev("bundled-model", false);

        // Missing persisted file: bundled.
        let cache = CapabilitiesCache::load_preferred(&persisted, Some(&bundled));
        assert_eq!(cache.info().source, CapabilitiesSource::Bundled);
        assert_eq!(
            cache
                .resolve("test-provider", "bundled-model")
                .supports_tool_use,
            Some(false)
        );

        // Corrupt persisted file: bundled.
        std::fs::write(&persisted, b"not json").unwrap();
        let cache = CapabilitiesCache::load_preferred(&persisted, Some(&bundled));
        assert_eq!(cache.info().source, CapabilitiesSource::Bundled);

        // Usable persisted file wins, and the bundled entry does not leak through.
        std::fs::write(&persisted, models_dev("persisted-model", true)).unwrap();
        let cache = CapabilitiesCache::load_preferred(&persisted, Some(&bundled));
        assert_eq!(cache.info().source, CapabilitiesSource::ModelsDev);
        assert_eq!(
            cache
                .resolve("test-provider", "persisted-model")
                .supports_tool_use,
            Some(true)
        );
        assert_eq!(
            cache.resolve("test-provider", "bundled-model"),
            ModelCapabilities::default()
        );

        // Nothing usable: empty.
        let cache = CapabilitiesCache::load_preferred(&dir.path().join("none.json"), None);
        assert_eq!(
            cache.info(),
            CapabilitiesCacheInfo {
                entry_count: 0,
                last_updated: None,
                source: CapabilitiesSource::None,
            }
        );
    }

    #[test]
    fn install_and_persist_validates_before_writing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("snapshots").join("models_dev.json");
        let cache = CapabilitiesCache::new();

        assert_eq!(
            cache
                .install_and_persist(&models_dev("m1", true), &path)
                .unwrap(),
            1
        );
        // The persisted copy is the compact table and loads back as models.dev data.
        let reloaded = CapabilitiesCache::load_preferred(&path, None);
        assert_eq!(reloaded.info().source, CapabilitiesSource::ModelsDev);
        assert_eq!(reloaded.info().last_updated.as_deref(), Some("2026-01-02"));
        assert_eq!(
            reloaded.resolve("test-provider", "m1").supports_tool_use,
            Some(true)
        );

        // A malformed refresh changes nothing on disk or in memory.
        assert!(cache.install_and_persist(b"garbage", &path).is_err());
        assert_eq!(
            cache.resolve("test-provider", "m1").supports_tool_use,
            Some(true)
        );
        assert!(CapabilitySnapshot::parse(&std::fs::read(&path).unwrap()).is_ok());
    }

    #[test]
    fn info_reports_count_version_and_source() {
        let two = json!({
            "p": { "models": {
                "old": { "tool_call": true, "last_updated": "2026-01-01" },
                "new": { "tool_call": true, "last_updated": "2026-03-04" }
            } }
        })
        .to_string();
        let cache = CapabilitiesCache::with_snapshot(
            CapabilitySnapshot::parse(two.as_bytes()).unwrap(),
            CapabilitiesSource::Bundled,
        );
        assert_eq!(
            cache.info(),
            CapabilitiesCacheInfo {
                entry_count: 2,
                last_updated: Some("2026-03-04".into()),
                source: CapabilitiesSource::Bundled,
            }
        );
    }

    #[tokio::test]
    async fn refresh_from_url_installs_the_download() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let body = models_dev("served", true);
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buffer = [0u8; 4096];
            let _ = socket.read(&mut buffer).await;
            let head = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            );
            socket.write_all(head.as_bytes()).await.unwrap();
            socket.write_all(&body).await.unwrap();
        });
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("models_dev.json");
        let cache = CapabilitiesCache::new();
        let count = cache
            .refresh_from_url(&format!("http://{address}/api.json"), &path)
            .await
            .unwrap();
        assert_eq!(count, 1);
        assert_eq!(cache.info().source, CapabilitiesSource::ModelsDev);
        assert!(path.is_file());
    }
}
