//! What a chat turn sends besides the messages: the system prompt, the
//! assistant's user prompt and the sampling parameters. Every host resolves
//! them here from the conversation's saved settings and the active
//! assistant, so desktop, iOS and Android follow one precedence.

use anyhow::Result;

use super::Database;
use super::settings_rows::SettingsRow;
use crate::reasoning_level::ReasoningLevel;
use crate::store::models::{
    Assistant, ModelParameterOverrides, ModelParameterPreset, ModelParameters, PromptMode,
};

/// The prompts and parameters a turn sends.
#[derive(Debug, Clone, Default)]
pub struct TurnSettings {
    /// `None` sends no system prompt.
    pub system_prompt: Option<String>,
    /// The assistant's user prompt, when the conversation did not pick its
    /// own (a picked user prompt is already in the composer text).
    pub user_prompt: Option<String>,
    /// Empty when the provider's defaults apply.
    pub parameters: ModelParameters,
    /// The conversation's reasoning level, applied whichever source the
    /// parameters come from (provider defaults included).
    pub reasoning_level: Option<ReasoningLevel>,
}

/// The stored rows a resolution reads, loaded up front.
#[derive(Debug, Clone, Default)]
pub struct TurnInputs {
    /// The conversation's live settings row; `None` when it has none yet.
    pub settings: Option<SettingsRow>,
    /// The active assistant; `None` for a plain model chat.
    pub assistant: Option<Assistant>,
    /// Content of the system prompt the settings select, when it is live.
    pub selected_system_prompt: Option<String>,
    /// The preset the settings select, when it is live.
    pub selected_preset: Option<ModelParameterPreset>,
}

impl TurnSettings {
    /// Resolve from loaded rows.
    ///
    /// System prompt: a selected prompt ("existing") beats custom text
    /// ("custom"), both beat the assistant's prompt. A selected prompt that
    /// was deleted, and blank custom text, fall through to the assistant.
    ///
    /// Parameters: no settings row → the assistant's preset; provider
    /// defaults → nothing; custom values → the overrides; otherwise the
    /// selected preset, falling back to the assistant's when it is unset or
    /// deleted.
    ///
    /// Reasoning level: the conversation's, independent of the parameter
    /// source.
    pub fn resolve(inputs: &TurnInputs) -> Self {
        let settings = inputs.settings.as_ref();
        let assistant = inputs.assistant.as_ref();
        let mode = |value: Option<&String>| PromptMode::from(value.map_or("", String::as_str));

        let system_mode = mode(settings.and_then(|s| s.system_prompt_mode.as_ref()));
        let chosen = match system_mode {
            PromptMode::Existing => inputs.selected_system_prompt.clone(),
            PromptMode::Custom => settings.and_then(|s| s.custom_system_prompt.clone()),
            PromptMode::None => None,
        };
        let system_prompt =
            non_blank(chosen).or_else(|| non_blank(assistant.map(|a| a.system_prompt.clone())));

        let user_mode = mode(settings.and_then(|s| s.user_prompt_mode.as_ref()));
        let user_prompt = match user_mode {
            PromptMode::None => non_blank(assistant.and_then(|a| a.user_prompt.clone())),
            PromptMode::Existing | PromptMode::Custom => None,
        };

        let assistant_preset = || {
            assistant
                .and_then(|a| a.preset.as_ref())
                .map(ModelParameters::from)
        };
        let parameters = match settings {
            None => assistant_preset().unwrap_or_default(),
            // NULL flag columns read as the schema defaults (provider
            // defaults on, custom values off).
            Some(row) if row.use_provider_defaults.unwrap_or(true) => ModelParameters::default(),
            Some(row) if row.use_custom_parameters == Some(true) => {
                overrides_parameters(row.parameter_overrides.as_deref())
            }
            Some(_) => inputs
                .selected_preset
                .as_ref()
                .map(ModelParameters::from)
                .or_else(assistant_preset)
                .unwrap_or_default(),
        };

        let reasoning_level = settings
            .and_then(|s| s.reasoning_level.as_deref())
            .and_then(ReasoningLevel::parse);

        Self {
            system_prompt,
            user_prompt,
            parameters,
            reasoning_level,
        }
    }
}

/// The text with surrounding whitespace removed; `None` when nothing is left.
fn non_blank(text: Option<String>) -> Option<String> {
    text.map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}

/// Custom values stored as JSON; malformed or missing JSON sends nothing.
fn overrides_parameters(json: Option<&str>) -> ModelParameters {
    let overrides: ModelParameterOverrides = json
        .and_then(|j| serde_json::from_str(j).ok())
        .unwrap_or_default();
    ModelParameters {
        temperature: overrides.temperature,
        max_tokens: overrides.max_tokens,
        top_p: overrides.top_p,
        frequency_penalty: overrides.frequency_penalty,
        presence_penalty: overrides.presence_penalty,
        additional_params: None,
    }
}

impl Database {
    /// The prompts and parameters a turn in `conversation_id` sends with
    /// `assistant_id` active (see [`TurnSettings::resolve`]).
    pub async fn turn_settings(
        &self,
        conversation_id: &str,
        assistant_id: Option<&str>,
    ) -> Result<TurnSettings> {
        let settings = self.settings_row(conversation_id).await?;
        let assistant = match assistant_id {
            Some(id) => self.get_assistant(id).await?,
            None => None,
        };
        let mut inputs = TurnInputs {
            settings,
            assistant,
            ..TurnInputs::default()
        };
        if let Some(row) = inputs.settings.as_ref() {
            if let Some(id) = row.selected_system_prompt_id.as_deref() {
                inputs.selected_system_prompt = self.get_prompt(id).await?.map(|p| p.content);
            }
            if let Some(id) = row.selected_preset_id.as_deref() {
                inputs.selected_preset = self.get_model_parameter_preset(id).await?;
            }
        }
        Ok(TurnSettings::resolve(&inputs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::models::{
        CreateAssistantRequest, CreateConversationRequest, CreateModelParameterPresetRequest,
        CreateModelRequest, CreatePromptRequest, CreateProviderRequest,
    };

    fn row() -> SettingsRow {
        SettingsRow {
            conversation_id: "c".into(),
            use_provider_defaults: Some(false),
            use_custom_parameters: Some(false),
            parameter_overrides: None,
            context_message_count: None,
            selected_preset_id: None,
            system_prompt_mode: Some("none".into()),
            selected_system_prompt_id: None,
            custom_system_prompt: None,
            user_prompt_mode: Some("none".into()),
            selected_user_prompt_id: None,
            custom_user_prompt: None,
            enabled_mcp_server_ids: None,
            enabled_skill_ids: None,
            working_directory: None,
            permission_mode: None,
            reasoning_level: None,
            updated_at: String::new(),
        }
    }

    fn preset(id: &str, temperature: f64) -> ModelParameterPreset {
        ModelParameterPreset {
            id: id.into(),
            name: id.into(),
            description: None,
            temperature: Some(temperature),
            max_tokens: Some(100),
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            additional_params: Some(serde_json::json!({"seed": 1})),
            is_system: false,
            is_default: false,
            created_at: String::new(),
            updated_at: String::new(),
        }
    }

    fn assistant(
        system: &str,
        user: Option<&str>,
        preset: Option<ModelParameterPreset>,
    ) -> Assistant {
        Assistant {
            id: "a".into(),
            name: "A".into(),
            role: None,
            description: None,
            system_prompt: system.into(),
            user_prompt: user.map(Into::into),
            model_id: "m".into(),
            model_parameter_preset_id: preset.as_ref().map(|p| p.id.clone()),
            preset,
            tool_ids: vec![],
            skill_ids: vec![],
            avatar_type: "text".into(),
            avatar_bg: None,
            avatar_text: None,
            avatar_image_path: None,
            avatar_image_url: None,
            group_name: None,
            is_starred: false,
            created_at: String::new(),
            updated_at: String::new(),
        }
    }

    fn resolve(inputs: TurnInputs) -> TurnSettings {
        TurnSettings::resolve(&inputs)
    }

    #[test]
    fn no_settings_row_uses_the_assistant() {
        let got = resolve(TurnInputs {
            assistant: Some(assistant("persona", Some("ask"), Some(preset("p", 0.3)))),
            ..TurnInputs::default()
        });
        assert_eq!(got.system_prompt.as_deref(), Some("persona"));
        assert_eq!(got.user_prompt.as_deref(), Some("ask"));
        assert_eq!(got.parameters.temperature, Some(0.3));
        assert_eq!(
            got.parameters.additional_params,
            Some(serde_json::json!({"seed": 1}))
        );
    }

    #[test]
    fn plain_model_chat_without_settings_sends_nothing() {
        let got = resolve(TurnInputs::default());
        assert_eq!(got.system_prompt, None);
        assert_eq!(got.user_prompt, None);
        assert_eq!(got.parameters.temperature, None);
    }

    #[test]
    fn a_selected_prompt_beats_the_assistant() {
        let got = resolve(TurnInputs {
            settings: Some(SettingsRow {
                system_prompt_mode: Some("existing".into()),
                selected_system_prompt_id: Some("p".into()),
                custom_system_prompt: Some("ignored".into()),
                ..row()
            }),
            assistant: Some(assistant("persona", None, None)),
            selected_system_prompt: Some("library prompt".into()),
            ..TurnInputs::default()
        });
        assert_eq!(got.system_prompt.as_deref(), Some("library prompt"));
    }

    #[test]
    fn a_deleted_selected_prompt_falls_back_to_the_assistant() {
        let got = resolve(TurnInputs {
            settings: Some(SettingsRow {
                system_prompt_mode: Some("existing".into()),
                selected_system_prompt_id: Some("gone".into()),
                ..row()
            }),
            assistant: Some(assistant("persona", None, None)),
            ..TurnInputs::default()
        });
        assert_eq!(got.system_prompt.as_deref(), Some("persona"));
    }

    #[test]
    fn custom_text_is_trimmed_and_blank_text_falls_through() {
        let custom = |text: &str| TurnInputs {
            settings: Some(SettingsRow {
                system_prompt_mode: Some("custom".into()),
                custom_system_prompt: Some(text.into()),
                ..row()
            }),
            assistant: Some(assistant("persona", None, None)),
            ..TurnInputs::default()
        };
        assert_eq!(
            resolve(custom("  mine \n")).system_prompt.as_deref(),
            Some("mine")
        );
        assert_eq!(
            resolve(custom("   ")).system_prompt.as_deref(),
            Some("persona")
        );
    }

    #[test]
    fn a_blank_assistant_prompt_sends_none() {
        let got = resolve(TurnInputs {
            assistant: Some(assistant("  ", Some(""), None)),
            ..TurnInputs::default()
        });
        assert_eq!(got.system_prompt, None);
        assert_eq!(got.user_prompt, None);
    }

    #[test]
    fn a_picked_user_prompt_drops_the_assistant_user_prompt() {
        for picked in ["existing", "custom"] {
            let got = resolve(TurnInputs {
                settings: Some(SettingsRow {
                    user_prompt_mode: Some(picked.into()),
                    ..row()
                }),
                assistant: Some(assistant("persona", Some("ask"), None)),
                ..TurnInputs::default()
            });
            assert_eq!(got.user_prompt, None, "{picked}");
        }
    }

    #[test]
    fn provider_defaults_send_no_parameters() {
        let got = resolve(TurnInputs {
            settings: Some(SettingsRow {
                use_provider_defaults: Some(true),
                use_custom_parameters: Some(true),
                parameter_overrides: Some(r#"{"temperature":1.5}"#.into()),
                ..row()
            }),
            assistant: Some(assistant("persona", None, Some(preset("p", 0.3)))),
            selected_preset: Some(preset("s", 0.9)),
            ..TurnInputs::default()
        });
        assert_eq!(got.parameters.temperature, None);
        assert_eq!(got.parameters.additional_params, None);
    }

    #[test]
    fn the_reasoning_level_applies_whatever_the_parameter_source() {
        for (defaults, custom) in [(true, false), (false, true), (false, false)] {
            let got = resolve(TurnInputs {
                settings: Some(SettingsRow {
                    use_provider_defaults: Some(defaults),
                    use_custom_parameters: Some(custom),
                    reasoning_level: Some("high".into()),
                    ..row()
                }),
                selected_preset: Some(preset("s", 0.9)),
                ..TurnInputs::default()
            });
            assert_eq!(got.reasoning_level, Some(ReasoningLevel::High));
        }
        let unknown = resolve(TurnInputs {
            settings: Some(SettingsRow {
                reasoning_level: Some("extreme".into()),
                ..row()
            }),
            ..TurnInputs::default()
        });
        assert_eq!(unknown.reasoning_level, None);
        assert_eq!(resolve(TurnInputs::default()).reasoning_level, None);
    }

    #[test]
    fn custom_values_beat_presets() {
        let got = resolve(TurnInputs {
            settings: Some(SettingsRow {
                use_custom_parameters: Some(true),
                parameter_overrides: Some(r#"{"temperature":1.5,"top_p":0.5}"#.into()),
                ..row()
            }),
            assistant: Some(assistant("persona", None, Some(preset("p", 0.3)))),
            selected_preset: Some(preset("s", 0.9)),
            ..TurnInputs::default()
        });
        assert_eq!(got.parameters.temperature, Some(1.5));
        assert_eq!(got.parameters.top_p, Some(0.5));
        assert_eq!(got.parameters.max_tokens, None);
    }

    #[test]
    fn malformed_custom_values_send_nothing() {
        let got = resolve(TurnInputs {
            settings: Some(SettingsRow {
                use_custom_parameters: Some(true),
                parameter_overrides: Some("not json".into()),
                ..row()
            }),
            assistant: Some(assistant("persona", None, Some(preset("p", 0.3)))),
            ..TurnInputs::default()
        });
        assert_eq!(got.parameters.temperature, None);
    }

    #[test]
    fn the_selected_preset_beats_the_assistant_preset() {
        let inputs = |selected| TurnInputs {
            settings: Some(SettingsRow {
                selected_preset_id: Some("s".into()),
                ..row()
            }),
            assistant: Some(assistant("persona", None, Some(preset("p", 0.3)))),
            selected_preset: selected,
            ..TurnInputs::default()
        };
        assert_eq!(
            resolve(inputs(Some(preset("s", 0.9))))
                .parameters
                .temperature,
            Some(0.9)
        );
        // Unset or deleted: the assistant's preset.
        assert_eq!(resolve(inputs(None)).parameters.temperature, Some(0.3));
    }

    #[test]
    fn null_columns_read_as_the_schema_defaults() {
        let got = resolve(TurnInputs {
            settings: Some(SettingsRow {
                use_provider_defaults: None,
                use_custom_parameters: None,
                selected_preset_id: Some("s".into()),
                system_prompt_mode: None,
                user_prompt_mode: None,
                ..row()
            }),
            assistant: Some(assistant("persona", Some("ask"), Some(preset("p", 0.3)))),
            selected_preset: Some(preset("s", 0.9)),
            ..TurnInputs::default()
        });
        assert_eq!(got.system_prompt.as_deref(), Some("persona"));
        assert_eq!(got.user_prompt.as_deref(), Some("ask"));
        // use_provider_defaults defaults to on.
        assert_eq!(got.parameters.temperature, None);
    }

    async fn db() -> (Database, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        (db, dir)
    }

    async fn new_preset(db: &Database, name: &str, temperature: f64) -> String {
        db.create_model_parameter_preset(CreateModelParameterPresetRequest {
            name: name.into(),
            description: None,
            temperature: Some(temperature),
            max_tokens: None,
            top_p: None,
            frequency_penalty: None,
            presence_penalty: None,
            additional_params: None,
            is_default: None,
        })
        .await
        .unwrap()
        .id
    }

    async fn new_assistant(db: &Database, preset_id: &str) -> String {
        let provider = db
            .create_provider(CreateProviderRequest {
                name: "P".into(),
                provider_type: "openai".into(),
                api_key: None,
                base_url: None,
                description: None,
                is_enabled: None,
                api_style: None,
            })
            .await
            .unwrap();
        let model = db
            .create_model(CreateModelRequest {
                name: "M".into(),
                provider_id: provider.id,
                model_id: "m".into(),
                description: None,
                is_starred: None,
            })
            .await
            .unwrap();
        db.create_assistant(CreateAssistantRequest {
            name: "A".into(),
            role: None,
            description: None,
            system_prompt: "persona".into(),
            user_prompt: Some("ask".into()),
            model_id: model.id,
            model_parameter_preset_id: Some(preset_id.into()),
            tool_ids: None,
            skill_ids: None,
            avatar_type: None,
            avatar_bg: None,
            avatar_text: None,
            avatar_image_path: None,
            avatar_image_url: None,
            group_name: None,
            is_starred: None,
        })
        .await
        .unwrap()
        .id
    }

    #[tokio::test]
    async fn resolves_from_the_store() {
        let (db, _dir) = db().await;
        let conversation = db
            .create_conversation(CreateConversationRequest {
                id: None,
                title: "t".into(),
            })
            .await
            .unwrap()
            .id;
        let assistant_preset = new_preset(&db, "assistant", 0.3).await;
        let assistant = new_assistant(&db, &assistant_preset).await;

        // No settings row yet: the assistant decides.
        let got = db
            .turn_settings(&conversation, Some(&assistant))
            .await
            .unwrap();
        assert_eq!(got.system_prompt.as_deref(), Some("persona"));
        assert_eq!(got.user_prompt.as_deref(), Some("ask"));
        assert_eq!(got.parameters.temperature, Some(0.3));

        // The conversation picks a library prompt and a preset.
        let prompt = db
            .create_prompt(CreatePromptRequest {
                name: "lib".into(),
                content: "library prompt".into(),
                description: None,
                category: None,
                is_system: Some(true),
            })
            .await
            .unwrap()
            .id;
        let chosen = new_preset(&db, "chosen", 0.9).await;
        db.save_system_prompt_section(&conversation, "existing", Some(&prompt), None)
            .await
            .unwrap();
        db.save_parameters_section(&conversation, false, false, Some(&chosen), None)
            .await
            .unwrap();
        let got = db
            .turn_settings(&conversation, Some(&assistant))
            .await
            .unwrap();
        assert_eq!(got.system_prompt.as_deref(), Some("library prompt"));
        assert_eq!(got.parameters.temperature, Some(0.9));

        // Deleting both falls back to the assistant.
        db.delete_prompt(&prompt).await.unwrap();
        db.delete_model_parameter_preset(&chosen).await.unwrap();
        let got = db
            .turn_settings(&conversation, Some(&assistant))
            .await
            .unwrap();
        assert_eq!(got.system_prompt.as_deref(), Some("persona"));
        assert_eq!(got.parameters.temperature, Some(0.3));
    }
}
