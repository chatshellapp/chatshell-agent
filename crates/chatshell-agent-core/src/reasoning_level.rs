//! The reasoning level a conversation picks, and the request fields that
//! carry it on each provider wire.
//!
//! The user picks one level; [`apply`] writes it into the request's
//! additional parameters in the shape the wire takes, replacing any
//! reasoning field a preset set (the conversation's pick is the more
//! specific choice). [`supported_levels`] tells the UI which levels a model
//! takes, so it offers no level the provider would reject or ignore.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// How much a model reasons. `None` (no level) leaves the request to the
/// parameter source and the provider's defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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

    /// The OpenAI-style effort value (`none` turns reasoning off).
    fn effort(self) -> &'static str {
        match self {
            Self::Off => "none",
            other => other.as_str(),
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

/// `additional` with `level` written in `wire`'s shape. Reasoning fields
/// already there (a preset's) are replaced, so the request never carries
/// two conflicting controls. Unchanged when the model doesn't take
/// `level`, or when `additional` is not a JSON object (the caller's to
/// keep as-is).
pub fn apply(
    additional: Option<Value>,
    wire: Option<ReasoningWire>,
    model_id: &str,
    level: ReasoningLevel,
) -> Option<Value> {
    if !supported_levels(wire, model_id).contains(&level) {
        return additional;
    }
    let mut map = match additional {
        None => Map::new(),
        Some(Value::Object(map)) => map,
        Some(other) => return Some(other),
    };
    match wire {
        Some(ReasoningWire::ChatCompletions) => {
            map.remove("reasoning");
            map.insert("reasoning_effort".into(), json!(level.effort()));
        }
        Some(ReasoningWire::Responses) => {
            map.remove("reasoning_effort");
            map.insert("reasoning".into(), json!({ "effort": level.effort() }));
        }
        Some(ReasoningWire::Ollama) => {
            map.insert("think".into(), json!(false));
        }
        Some(ReasoningWire::Anthropic) => apply_anthropic(&mut map, model_id, level),
        None => {}
    }
    Some(Value::Object(map))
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
            apply(None, chat, "m", High),
            Some(json!({ "reasoning_effort": "high" }))
        );
        assert_eq!(
            apply(None, chat, "m", Off),
            Some(json!({ "reasoning_effort": "none" }))
        );
        let preset = json!({ "reasoning": { "effort": "low" }, "seed": 7 });
        assert_eq!(
            apply(Some(preset.clone()), chat, "m", Medium),
            Some(json!({ "reasoning_effort": "medium", "seed": 7 }))
        );
        let preset = json!({ "reasoning_effort": "low", "seed": 7 });
        assert_eq!(
            apply(Some(preset), responses, "m", Medium),
            Some(json!({ "reasoning": { "effort": "medium" }, "seed": 7 }))
        );
    }

    #[test]
    fn anthropic_levels_set_effort_and_off_uses_the_models_switch() {
        let wire = Some(ReasoningWire::Anthropic);
        assert_eq!(
            apply(None, wire, "claude-opus-5-5", Low),
            Some(json!({ "output_config": { "effort": "low" } }))
        );
        // A preset's thinking gives way, its output format stays.
        let preset = json!({
            "thinking": { "type": "disabled" },
            "output_config": { "effort": "max", "format": { "type": "json_schema" } }
        });
        assert_eq!(
            apply(Some(preset), wire, "claude-sonnet-4-6", High),
            Some(
                json!({ "output_config": { "effort": "high", "format": { "type": "json_schema" } } })
            )
        );
        assert_eq!(
            apply(
                Some(json!({ "output_config": { "effort": "xhigh" } })),
                wire,
                "claude-sonnet-5-5",
                Off
            ),
            Some(json!({ "thinking": { "type": "between_tools" } }))
        );
        assert_eq!(
            apply(None, wire, "claude-opus-5", Off),
            Some(json!({ "thinking": { "type": "disabled" } }))
        );
    }

    #[test]
    fn unsupported_levels_and_non_object_params_are_left_alone() {
        let claude = Some(ReasoningWire::Anthropic);
        assert_eq!(apply(None, claude, "claude-opus-5-5", Off), None);
        assert_eq!(apply(None, claude, "claude-haiku-4-5", High), None);
        assert_eq!(apply(None, None, "gemini-3-pro", High), None);
        assert_eq!(
            apply(
                Some(json!([1])),
                Some(ReasoningWire::ChatCompletions),
                "m",
                High
            ),
            Some(json!([1]))
        );
        assert_eq!(
            apply(None, Some(ReasoningWire::Ollama), "qwen3", Off),
            Some(json!({ "think": false }))
        );
    }
}
