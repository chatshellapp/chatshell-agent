//! The reasoning level a conversation picks, and the request fields that
//! carry it on each provider wire.
//!
//! The user picks one level; [`apply`] writes it into the request's
//! additional parameters in the shape the wire takes, replacing any
//! reasoning field a preset set (the conversation's pick is the more
//! specific choice). [`supported_levels`] tells the UI which levels a model
//! takes, so it offers no level the provider would reject or ignore.
//!
//! Which value a model accepts still varies by model and endpoint (the
//! auto-review judge's eval found Volcengine GLM 5.3 taking `low` but not
//! `none`, its Flash model only `minimal`, GPT-6 Luna `none` but not
//! `minimal`). So each level has an ordered list of values, and a provider's
//! rejection moves that endpoint and model to the next one
//! ([`note_rejection`]), down to sending no reasoning field at all. The
//! step reached is kept for the process's lifetime, so later turns send an
//! accepted value first.

use std::collections::HashMap;
use std::sync::{LazyLock, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::types::ProviderConfig;

/// How much a model reasons. `None` (no level) leaves the request to the
/// parameter source and the provider's defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
#[serde(rename_all = "lowercase")]
pub enum ReasoningLevel {
    /// No reasoning, where the model can turn it off.
    Off,
    Low,
    Medium,
    High,
}

impl ReasoningLevel {
    /// Every level, least reasoning first.
    pub const ALL: [Self; 4] = [Self::Off, Self::Low, Self::Medium, Self::High];

    /// The stored value.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    /// Parse a stored value; `None` for unset or unknown values.
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|level| level.as_str() == value)
    }

    /// The OpenAI-style effort values to try, in order. Off tries the
    /// values that reason least: `none`, then `minimal`, then `low`.
    fn efforts(self) -> &'static [&'static str] {
        match self {
            Self::Off => &["none", "minimal", "low"],
            Self::Low => &["low"],
            Self::Medium => &["medium"],
            Self::High => &["high"],
        }
    }
}

/// The request shape a provider takes reasoning controls in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningWire {
    /// OpenAI Chat Completions: top-level `reasoning_effort`.
    ChatCompletions,
    /// OpenAI Responses: `reasoning.effort`.
    Responses,
    /// Anthropic Messages: `output_config.effort` and `thinking`.
    Anthropic,
    /// Ollama's native API: `think`.
    Ollama,
}

/// The wire `provider_type` takes reasoning controls on, `api_style` being
/// the user's API pick where the provider offers one. Chosen by wire, never
/// by vendor. `None` for providers without a known control (Gemini, Cohere,
/// Copilot) and unknown provider types.
pub fn reasoning_wire(provider_type: &str, api_style: Option<&str>) -> Option<ReasoningWire> {
    use crate::provider_catalog::{self, Backend};
    use rig::providers::openai::wire::Route;
    let route = provider_catalog::resolve(provider_type)?;
    Some(match route.backend {
        // Rows whose user picks the API surface follow the pick.
        Backend::OpenAi(_) if route.default_api_style.is_some() => {
            match api_style.or(route.default_api_style) {
                Some("chat_completions") => ReasoningWire::ChatCompletions,
                _ => ReasoningWire::Responses,
            }
        }
        Backend::OpenAi(dialect) => match dialect.quirks.completion_route {
            Route::Responses => ReasoningWire::Responses,
            Route::Chat => ReasoningWire::ChatCompletions,
        },
        Backend::Compatible | Backend::Azure => ReasoningWire::ChatCompletions,
        Backend::ChatGpt => ReasoningWire::Responses,
        Backend::Anthropic(_) => ReasoningWire::Anthropic,
        Backend::Ollama => ReasoningWire::Ollama,
        Backend::Gemini | Backend::Cohere | Backend::Copilot => return None,
    })
}

/// The levels a conversation's picker offers for `model_id` on
/// `provider_type` (with the user's `api_style` pick), least reasoning
/// first: `supports_reasoning` is the model catalog's word (models.dev),
/// and a model listed as not reasoning gets none; an unlisted one gets its
/// wire's levels. The one rule every host's picker uses.
pub fn offered_levels(
    provider_type: &str,
    api_style: Option<&str>,
    model_id: &str,
    supports_reasoning: Option<bool>,
) -> Vec<ReasoningLevel> {
    if supports_reasoning == Some(false) {
        return Vec::new();
    }
    supported_levels(reasoning_wire(provider_type, api_style), model_id)
}

/// The levels `model_id` takes on `wire`, least reasoning first. Empty
/// when the model has no known control, so the UI can hide the picker.
pub fn supported_levels(wire: Option<ReasoningWire>, model_id: &str) -> Vec<ReasoningLevel> {
    match wire {
        Some(ReasoningWire::ChatCompletions | ReasoningWire::Responses) => {
            ReasoningLevel::ALL.to_vec()
        }
        Some(ReasoningWire::Anthropic) => {
            let Some(claude) = crate::anthropic_models::claude_reasoning(model_id) else {
                return Vec::new();
            };
            ReasoningLevel::ALL
                .into_iter()
                .filter(|level| *level != ReasoningLevel::Off || claude.off.is_some())
                .collect()
        }
        // `think` is a switch on most models: only turning it off is a
        // level every model takes.
        Some(ReasoningWire::Ollama) => vec![ReasoningLevel::Off],
        None => Vec::new(),
    }
}

/// How many attempts `level` has on `wire`: its values, then one without
/// any reasoning field.
fn attempts(wire: Option<ReasoningWire>, level: ReasoningLevel) -> usize {
    let values = match wire {
        Some(ReasoningWire::ChatCompletions | ReasoningWire::Responses) => level.efforts().len(),
        _ => 1,
    };
    values + 1
}

/// `additional` with `level` written in `wire`'s shape, as the `step`th
/// attempt (0 first; see [`note_rejection`]). Reasoning fields already
/// there (a preset's) are replaced, so the request never carries two
/// conflicting controls; the last attempt removes them all. Unchanged when
/// the model doesn't take `level`, or when `additional` is not a JSON
/// object (the caller's to keep as-is).
pub fn apply(
    additional: Option<Value>,
    wire: Option<ReasoningWire>,
    model_id: &str,
    level: ReasoningLevel,
    step: usize,
) -> Option<Value> {
    if !supported_levels(wire, model_id).contains(&level) {
        return additional;
    }
    let mut map = match additional {
        None => Map::new(),
        Some(Value::Object(map)) => map,
        Some(other) => return Some(other),
    };
    if step + 1 >= attempts(wire, level) {
        remove_reasoning_fields(&mut map);
        return (!map.is_empty()).then_some(Value::Object(map));
    }
    match wire {
        Some(ReasoningWire::ChatCompletions) => {
            map.remove("reasoning");
            map.insert("reasoning_effort".into(), json!(level.efforts()[step]));
        }
        Some(ReasoningWire::Responses) => {
            map.remove("reasoning_effort");
            map.insert(
                "reasoning".into(),
                json!({ "effort": level.efforts()[step] }),
            );
        }
        Some(ReasoningWire::Ollama) => {
            map.insert("think".into(), json!(false));
        }
        Some(ReasoningWire::Anthropic) => apply_anthropic(&mut map, model_id, level),
        None => {}
    }
    Some(Value::Object(map))
}

/// Every reasoning control any wire takes, so a request the provider
/// rejected them in goes out with the provider's defaults.
fn remove_reasoning_fields(map: &mut Map<String, Value>) {
    for key in ["reasoning_effort", "reasoning", "think", "thinking"] {
        map.remove(key);
    }
    if let Some(Value::Object(output)) = map.get_mut("output_config") {
        output.remove("effort");
        if output.is_empty() {
            map.remove("output_config");
        }
    }
}

/// Where a level is sent: one provider endpoint, model and level. Each has
/// its own place in the level's attempts.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ReasoningTarget {
    pub provider_type: String,
    pub base_url: Option<String>,
    pub api_style: Option<String>,
    pub model_id: String,
    pub level: ReasoningLevel,
}

impl ReasoningTarget {
    pub fn new(provider: &ProviderConfig, model_id: &str, level: ReasoningLevel) -> Self {
        Self {
            provider_type: provider.provider_type.clone(),
            base_url: provider.base_url.clone(),
            api_style: provider.api_style.clone(),
            model_id: model_id.to_string(),
            level,
        }
    }

    fn attempts(&self) -> usize {
        attempts(
            reasoning_wire(&self.provider_type, self.api_style.as_deref()),
            self.level,
        )
    }
}

/// Rejected attempts per target, for the process's lifetime.
static REJECTED: LazyLock<Mutex<HashMap<ReasoningTarget, usize>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// The attempt to send for `target`: how many of its values were rejected.
pub fn current_step(target: &ReasoningTarget) -> usize {
    REJECTED
        .lock()
        .map(|rejected| rejected.get(target).copied().unwrap_or(0))
        .unwrap_or(0)
}

/// Whether `error` is a provider refusing a reasoning control: a permanent
/// error (not a rate limit, timeout or outage) that names one.
pub fn is_rejection(error: &str) -> bool {
    use crate::judgment::engine::JudgeError;
    if !matches!(
        crate::judgment::host::classify_provider_error(error),
        JudgeError::Permanent(_)
    ) {
        return false;
    }
    let lower = error.to_ascii_lowercase();
    ["reasoning", "effort", "think", "output_config"]
        .iter()
        .any(|field| lower.contains(field))
}

/// Record that the provider rejected `target`'s current attempt with
/// `error`. Returns whether a next attempt exists (the caller retries);
/// `false` when `error` is no reasoning rejection, or the last attempt,
/// which sends no reasoning field, failed too.
pub fn note_rejection(target: &ReasoningTarget, error: &str) -> bool {
    if !is_rejection(error) {
        return false;
    }
    let Ok(mut rejected) = REJECTED.lock() else {
        return false;
    };
    let step = rejected.entry(target.clone()).or_insert(0);
    if *step + 1 >= target.attempts() {
        return false;
    }
    *step += 1;
    tracing::warn!(
        "Reasoning level {} rejected by {}/{}; trying attempt {}: {}",
        target.level.as_str(),
        target.provider_type,
        target.model_id,
        *step + 1,
        error
    );
    true
}

/// Off sends the model's off switch and drops any effort (some off
/// switches are rejected above `high`); a level sets
/// `output_config.effort`, keeping the other `output_config` fields, and
/// drops a preset's `thinking` so the readable-thinking default applies.
fn apply_anthropic(map: &mut Map<String, Value>, model_id: &str, level: ReasoningLevel) {
    let off = crate::anthropic_models::claude_reasoning(model_id).and_then(|claude| claude.off);
    let output_config = map
        .entry("output_config")
        .or_insert_with(|| Value::Object(Map::new()));
    if !output_config.is_object() {
        *output_config = Value::Object(Map::new());
    }
    let output = output_config
        .as_object_mut()
        .expect("set to an object above");
    if level == ReasoningLevel::Off {
        output.remove("effort");
        if output.is_empty() {
            map.remove("output_config");
        }
        if let Some(off) = off {
            map.insert("thinking".into(), off);
        }
    } else {
        output.insert("effort".into(), json!(level.as_str()));
        map.remove("thinking");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ReasoningLevel::*;

    #[test]
    fn levels_round_trip_through_storage() {
        for level in ReasoningLevel::ALL {
            assert_eq!(ReasoningLevel::parse(level.as_str()), Some(level));
            assert_eq!(serde_json::to_value(level).unwrap(), json!(level.as_str()));
        }
        assert_eq!(ReasoningLevel::parse("max"), None);
        assert_eq!(ReasoningLevel::parse(""), None);
    }

    #[test]
    fn wires_follow_the_provider_and_api_pick() {
        assert_eq!(
            reasoning_wire("openai", None),
            Some(ReasoningWire::Responses)
        );
        assert_eq!(
            reasoning_wire("custom_openai", Some("chat_completions")),
            Some(ReasoningWire::ChatCompletions)
        );
        assert_eq!(
            reasoning_wire("custom_openai", Some("responses")),
            Some(ReasoningWire::Responses)
        );
        assert_eq!(
            reasoning_wire("openrouter", None),
            Some(ReasoningWire::ChatCompletions)
        );
        assert_eq!(
            reasoning_wire("deepseek", None),
            Some(ReasoningWire::ChatCompletions)
        );
        assert_eq!(
            reasoning_wire("custom_anthropic", None),
            Some(ReasoningWire::Anthropic)
        );
        assert_eq!(reasoning_wire("ollama", None), Some(ReasoningWire::Ollama));
        assert_eq!(reasoning_wire("gemini", None), None);
        assert_eq!(reasoning_wire("no-such-provider", None), None);
    }

    #[test]
    fn supported_levels_follow_the_model() {
        let chat = Some(ReasoningWire::ChatCompletions);
        let claude = Some(ReasoningWire::Anthropic);
        assert_eq!(
            supported_levels(chat, "gpt-5"),
            ReasoningLevel::ALL.to_vec()
        );
        // Thinking can't be turned off on these.
        for model in [
            "claude-opus-5-5",
            "claude-fable-5-2",
            "anthropic/claude-mythos-5.2",
        ] {
            assert_eq!(
                supported_levels(claude, model),
                vec![Low, Medium, High],
                "{model}"
            );
        }
        for model in [
            "claude-sonnet-5-5",
            "claude-opus-5",
            "claude-opus-4-8",
            "claude-sonnet-4-6",
            "claude-haiku-5-5",
            "claude-opus-4-5-20251101",
        ] {
            assert_eq!(
                supported_levels(claude, model),
                ReasoningLevel::ALL.to_vec(),
                "{model}"
            );
        }
        // Budget-only Claude models and non-Claude models on the wire.
        for model in ["claude-sonnet-4-5", "claude-haiku-4-5", "kimi-k3"] {
            assert!(supported_levels(claude, model).is_empty(), "{model}");
        }
        assert_eq!(
            supported_levels(Some(ReasoningWire::Ollama), "qwen3"),
            vec![Off]
        );
        assert!(supported_levels(None, "gemini-3-pro").is_empty());
    }

    #[test]
    fn openai_wires_carry_the_effort_and_replace_a_presets_control() {
        let chat = Some(ReasoningWire::ChatCompletions);
        let responses = Some(ReasoningWire::Responses);
        assert_eq!(
            apply(None, chat, "m", High, 0),
            Some(json!({ "reasoning_effort": "high" }))
        );
        assert_eq!(
            apply(None, chat, "m", Off, 0),
            Some(json!({ "reasoning_effort": "none" }))
        );
        let preset = json!({ "reasoning": { "effort": "low" }, "seed": 7 });
        assert_eq!(
            apply(Some(preset.clone()), chat, "m", Medium, 0),
            Some(json!({ "reasoning_effort": "medium", "seed": 7 }))
        );
        let preset = json!({ "reasoning_effort": "low", "seed": 7 });
        assert_eq!(
            apply(Some(preset), responses, "m", Medium, 0),
            Some(json!({ "reasoning": { "effort": "medium" }, "seed": 7 }))
        );
    }

    #[test]
    fn anthropic_levels_set_effort_and_off_uses_the_models_switch() {
        let wire = Some(ReasoningWire::Anthropic);
        assert_eq!(
            apply(None, wire, "claude-opus-5-5", Low, 0),
            Some(json!({ "output_config": { "effort": "low" } }))
        );
        // A preset's thinking gives way, its output format stays.
        let preset = json!({
            "thinking": { "type": "disabled" },
            "output_config": { "effort": "max", "format": { "type": "json_schema" } }
        });
        assert_eq!(
            apply(Some(preset), wire, "claude-sonnet-4-6", High, 0),
            Some(
                json!({ "output_config": { "effort": "high", "format": { "type": "json_schema" } } })
            )
        );
        assert_eq!(
            apply(
                Some(json!({ "output_config": { "effort": "xhigh" } })),
                wire,
                "claude-sonnet-5-5",
                Off,
                0
            ),
            Some(json!({ "thinking": { "type": "between_tools" } }))
        );
        assert_eq!(
            apply(None, wire, "claude-opus-5", Off, 0),
            Some(json!({ "thinking": { "type": "disabled" } }))
        );
    }

    #[test]
    fn unsupported_levels_and_non_object_params_are_left_alone() {
        let claude = Some(ReasoningWire::Anthropic);
        assert_eq!(apply(None, claude, "claude-opus-5-5", Off, 0), None);
        assert_eq!(apply(None, claude, "claude-haiku-4-5", High, 0), None);
        assert_eq!(apply(None, None, "gemini-3-pro", High, 0), None);
        assert_eq!(
            apply(
                Some(json!([1])),
                Some(ReasoningWire::ChatCompletions),
                "m",
                High,
                0
            ),
            Some(json!([1]))
        );
        assert_eq!(
            apply(None, Some(ReasoningWire::Ollama), "qwen3", Off, 0),
            Some(json!({ "think": false }))
        );
    }

    #[test]
    fn each_step_falls_back_to_the_next_value_then_to_no_field() {
        let chat = Some(ReasoningWire::ChatCompletions);
        let responses = Some(ReasoningWire::Responses);
        let preset = json!({ "reasoning_effort": "high", "seed": 7 });
        let steps: Vec<_> = (0..4)
            .map(|step| apply(Some(preset.clone()), chat, "m", Off, step))
            .collect();
        assert_eq!(
            steps,
            vec![
                Some(json!({ "reasoning_effort": "none", "seed": 7 })),
                Some(json!({ "reasoning_effort": "minimal", "seed": 7 })),
                Some(json!({ "reasoning_effort": "low", "seed": 7 })),
                Some(json!({ "seed": 7 })),
            ]
        );
        assert_eq!(
            apply(None, responses, "m", Off, 1),
            Some(json!({ "reasoning": { "effort": "minimal" } }))
        );
        assert_eq!(apply(None, chat, "m", High, 1), None);
        assert_eq!(
            apply(
                Some(json!({ "output_config": { "effort": "max" }, "thinking": {} })),
                Some(ReasoningWire::Anthropic),
                "claude-opus-5",
                Off,
                1
            ),
            None
        );
        assert_eq!(
            apply(None, Some(ReasoningWire::Ollama), "qwen3", Off, 1),
            None
        );
    }

    #[test]
    fn only_permanent_errors_naming_a_reasoning_control_are_rejections() {
        assert!(is_rejection(
            "HttpError: 400 Bad Request: Unsupported value: 'none' for reasoning_effort"
        ));
        assert!(is_rejection(
            "ProviderError: thinking.type.disabled is not supported for this model"
        ));
        assert!(!is_rejection("HttpError: 429 rate limit while reasoning"));
        assert!(!is_rejection(
            "HttpError: 400 Bad Request: invalid tool schema"
        ));
    }

    #[test]
    fn rejections_walk_the_attempts_per_target_and_stop_at_the_last() {
        let provider = ProviderConfig {
            provider_type: "openai".into(),
            api_key: None,
            base_url: Some("https://reasoning-fallback.test/v1".into()),
            api_style: None,
        };
        let target = ReasoningTarget::new(&provider, "fallback-model", Off);
        let other = ReasoningTarget::new(&provider, "fallback-model", Low);
        let error = "400 Bad Request: unsupported reasoning_effort";
        assert_eq!(current_step(&target), 0);
        assert!(!note_rejection(
            &target,
            "400 Bad Request: invalid tool schema"
        ));
        assert_eq!(current_step(&target), 0);
        assert!(note_rejection(&target, error));
        assert!(note_rejection(&target, error));
        assert!(note_rejection(&target, error));
        assert_eq!(current_step(&target), 3);
        // The last attempt sends no reasoning field; nothing is left to try.
        assert!(!note_rejection(&target, error));
        assert_eq!(current_step(&target), 3);
        assert_eq!(current_step(&other), 0);
    }

    #[test]
    fn a_model_listed_as_not_reasoning_is_offered_no_level() {
        assert!(offered_levels("openai", None, "gpt-6", Some(false)).is_empty());
        assert_eq!(
            offered_levels("openai", None, "gpt-6", None),
            supported_levels(reasoning_wire("openai", None), "gpt-6")
        );
        assert!(offered_levels("gemini", None, "gemini-3-pro", Some(true)).is_empty());
    }
}
