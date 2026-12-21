use anyhow::Result;
use chrono::Utc;
use sqlx::Row;

use super::Database;
use crate::reasoning_level::ReasoningLevel;
use crate::store::models::{
    ConversationSettings, ModelParameterOverrides, PermissionMode, PromptMode,
    UpdateConversationSettingsRequest,
};

/// Settings key holding the default permission mode for conversations
/// that never chose one.
pub const DEFAULT_PERMISSION_MODE_KEY: &str = "default_permission_mode";

impl Database {
    /// Get settings for a conversation. Returns default settings if none exist.
    pub async fn get_conversation_settings(
        &self,
        conversation_id: &str,
    ) -> Result<ConversationSettings> {
        let row = sqlx::query(
            "SELECT conversation_id, use_provider_defaults, use_custom_parameters,
             parameter_overrides, context_message_count, selected_preset_id,
             system_prompt_mode, selected_system_prompt_id, custom_system_prompt,
             user_prompt_mode, selected_user_prompt_id, custom_user_prompt,
             enabled_mcp_server_ids, enabled_skill_ids, working_directory,
             permission_mode, reasoning_level
             FROM conversation_settings WHERE conversation_id = ? AND deleted_at IS NULL",
        )
        .bind(conversation_id)
        .fetch_optional(self.pool.as_ref())
        .await?;
        let default_mode = self.default_permission_mode().await;

        match row {
            Some(row) => {
                let mut settings = self.row_to_conversation_settings(&row, default_mode);
                // A NULL selection is no conversation-level choice (a phone
                // saving another section first): it follows the global one,
                // as a conversation without a row does.
                let tools_unset = row
                    .get::<Option<String>, _>("enabled_mcp_server_ids")
                    .is_none();
                let skills_unset = row.get::<Option<String>, _>("enabled_skill_ids").is_none();
                if tools_unset || skills_unset {
                    let (tool_ids, skill_ids) = self.inherited_selection().await?;
                    if tools_unset {
                        settings.enabled_mcp_server_ids = tool_ids;
                    }
                    if skills_unset {
                        settings.enabled_skill_ids = skill_ids;
                    }
                }
                Ok(settings)
            }
            None => {
                let (enabled_tool_ids, enabled_skill_ids) = self.inherited_selection().await?;

                Ok(ConversationSettings {
                    conversation_id: conversation_id.to_string(),
                    use_provider_defaults: true,
                    use_custom_parameters: false,
                    parameter_overrides: ModelParameterOverrides::default(),
                    context_message_count: None,
                    selected_preset_id: None,
                    system_prompt_mode: PromptMode::None,
                    selected_system_prompt_id: None,
                    custom_system_prompt: None,
                    user_prompt_mode: PromptMode::None,
                    selected_user_prompt_id: None,
                    custom_user_prompt: None,
                    enabled_mcp_server_ids: enabled_tool_ids,
                    enabled_skill_ids,
                    working_directory: None,
                    permission_mode: default_mode,
                    reasoning_level: None,
                })
            }
        }
    }

    /// Update settings for a conversation. Creates settings if they don't exist (upsert).
    pub async fn update_conversation_settings(
        &self,
        conversation_id: &str,
        req: UpdateConversationSettingsRequest,
    ) -> Result<ConversationSettings> {
        // Get existing settings or defaults
        let existing = self.get_conversation_settings(conversation_id).await?;

        // Merge updates
        let use_provider_defaults = req
            .use_provider_defaults
            .unwrap_or(existing.use_provider_defaults);
        let use_custom_parameters = req
            .use_custom_parameters
            .unwrap_or(existing.use_custom_parameters);
        let parameter_overrides = req
            .parameter_overrides
            .unwrap_or(existing.parameter_overrides);
        let context_message_count = req
            .context_message_count
            .unwrap_or(existing.context_message_count);
        let selected_preset_id = req
            .selected_preset_id
            .unwrap_or(existing.selected_preset_id);
        let system_prompt_mode = req
            .system_prompt_mode
            .unwrap_or(existing.system_prompt_mode);
        let selected_system_prompt_id = req
            .selected_system_prompt_id
            .unwrap_or(existing.selected_system_prompt_id);
        let custom_system_prompt = req
            .custom_system_prompt
            .unwrap_or(existing.custom_system_prompt);
        let user_prompt_mode = req.user_prompt_mode.unwrap_or(existing.user_prompt_mode);
        let selected_user_prompt_id = req
            .selected_user_prompt_id
            .unwrap_or(existing.selected_user_prompt_id);
        let custom_user_prompt = req
            .custom_user_prompt
            .unwrap_or(existing.custom_user_prompt);
        let enabled_mcp_server_ids = req
            .enabled_mcp_server_ids
            .unwrap_or(existing.enabled_mcp_server_ids);
        let enabled_skill_ids = req.enabled_skill_ids.unwrap_or(existing.enabled_skill_ids);
        let working_directory = req.working_directory.unwrap_or(existing.working_directory);
        let permission_mode = req.permission_mode.unwrap_or(existing.permission_mode);
        let reasoning_level = req.reasoning_level.unwrap_or(existing.reasoning_level);

        // Serialize parameter overrides to JSON
        let parameter_overrides_json = serde_json::to_string(&parameter_overrides)?;
        // Serialize enabled MCP server IDs to JSON
        let enabled_mcp_server_ids_json = serde_json::to_string(&enabled_mcp_server_ids)?;
        // Serialize enabled skill IDs to JSON
        let enabled_skill_ids_json = serde_json::to_string(&enabled_skill_ids)?;

        // Upsert
        sqlx::query(
            "INSERT INTO conversation_settings (
                conversation_id, use_provider_defaults, use_custom_parameters,
                parameter_overrides, context_message_count, selected_preset_id,
                system_prompt_mode, selected_system_prompt_id, custom_system_prompt,
                user_prompt_mode, selected_user_prompt_id, custom_user_prompt,
                enabled_mcp_server_ids, enabled_skill_ids, working_directory,
                permission_mode, reasoning_level, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(conversation_id) DO UPDATE SET
                deleted_at = NULL,
                use_provider_defaults = excluded.use_provider_defaults,
                use_custom_parameters = excluded.use_custom_parameters,
                parameter_overrides = excluded.parameter_overrides,
                context_message_count = excluded.context_message_count,
                selected_preset_id = excluded.selected_preset_id,
                system_prompt_mode = excluded.system_prompt_mode,
                selected_system_prompt_id = excluded.selected_system_prompt_id,
                custom_system_prompt = excluded.custom_system_prompt,
                user_prompt_mode = excluded.user_prompt_mode,
                selected_user_prompt_id = excluded.selected_user_prompt_id,
                custom_user_prompt = excluded.custom_user_prompt,
                enabled_mcp_server_ids = excluded.enabled_mcp_server_ids,
                enabled_skill_ids = excluded.enabled_skill_ids,
                working_directory = excluded.working_directory,
                permission_mode = excluded.permission_mode,
                reasoning_level = excluded.reasoning_level,
                updated_at = excluded.updated_at",
        )
        .bind(conversation_id)
        .bind(use_provider_defaults as i32)
        .bind(use_custom_parameters as i32)
        .bind(&parameter_overrides_json)
        .bind(context_message_count)
        .bind(&selected_preset_id)
        .bind(String::from(system_prompt_mode.clone()))
        .bind(&selected_system_prompt_id)
        .bind(&custom_system_prompt)
        .bind(String::from(user_prompt_mode.clone()))
        .bind(&selected_user_prompt_id)
        .bind(&custom_user_prompt)
        .bind(&enabled_mcp_server_ids_json)
        .bind(&enabled_skill_ids_json)
        .bind(&working_directory)
        .bind(permission_mode.as_str())
        .bind(reasoning_level.map(ReasoningLevel::as_str))
        .bind(Utc::now().to_rfc3339())
        .execute(self.pool.as_ref())
        .await?;

        self.get_conversation_settings(conversation_id).await
    }

    /// Reset only the tools and skills in conversation settings to global defaults.
    /// Preserves all other settings (system prompt, parameters, etc.).
    pub async fn reset_tools_and_skills_to_global(
        &self,
        conversation_id: &str,
    ) -> Result<ConversationSettings> {
        let mut enabled_tool_ids: Vec<String> = Vec::new();
        let mcp_tools = self.list_enabled_tools_by_type("mcp").await?;
        enabled_tool_ids.extend(mcp_tools.into_iter().map(|tool| tool.id));
        let builtin_tools = self.list_enabled_tools_by_type("builtin").await?;
        enabled_tool_ids.extend(builtin_tools.into_iter().map(|tool| tool.id));

        let all_skills = self.list_skills().await?;
        let enabled_skill_ids: Vec<String> = all_skills
            .into_iter()
            .filter(|s| s.is_enabled)
            .map(|s| s.id)
            .collect();

        self.update_conversation_settings(
            conversation_id,
            UpdateConversationSettingsRequest {
                enabled_mcp_server_ids: Some(enabled_tool_ids),
                enabled_skill_ids: Some(enabled_skill_ids),
                ..Default::default()
            },
        )
        .await
    }

    /// Delete settings for a conversation
    /// IDs of live conversations whose settings select this prompt as the
    /// system or user prompt, most recently updated first.
    pub async fn list_conversation_ids_by_prompt(
        &self,
        prompt_id: &str,
        limit: i64,
    ) -> Result<Vec<String>> {
        let rows = sqlx::query(
            "SELECT c.id
             FROM conversations c
             JOIN conversation_settings s
               ON s.conversation_id = c.id AND s.deleted_at IS NULL
             WHERE c.deleted_at IS NULL
               AND ((s.system_prompt_mode = 'existing' AND s.selected_system_prompt_id = ?1)
                 OR (s.user_prompt_mode = 'existing' AND s.selected_user_prompt_id = ?1))
             ORDER BY c.updated_at DESC, c.id DESC
             LIMIT ?2",
        )
        .bind(prompt_id)
        .bind(limit)
        .fetch_all(self.pool.as_ref())
        .await?;

        Ok(rows.iter().map(|row| row.get("id")).collect())
    }

    /// The preset a conversation's settings select as its parameter source,
    /// or None when it uses provider defaults, custom values, no saved
    /// settings, or a preset that no longer exists.
    pub async fn get_active_conversation_preset(
        &self,
        conversation_id: &str,
    ) -> Result<Option<crate::store::models::ModelParameterPreset>> {
        let row = sqlx::query(
            "SELECT selected_preset_id FROM conversation_settings
             WHERE conversation_id = ? AND deleted_at IS NULL
               AND use_provider_defaults = 0 AND use_custom_parameters = 0",
        )
        .bind(conversation_id)
        .fetch_optional(self.pool.as_ref())
        .await?;
        let Some(preset_id) = row.and_then(|r| r.get::<Option<String>, _>("selected_preset_id"))
        else {
            return Ok(None);
        };
        self.get_model_parameter_preset(&preset_id).await
    }

    /// IDs of live conversations whose active parameter source is this
    /// preset, most recently updated first.
    pub async fn list_conversation_ids_by_preset(
        &self,
        preset_id: &str,
        limit: i64,
    ) -> Result<Vec<String>> {
        let rows = sqlx::query(
            "SELECT c.id
             FROM conversations c
             JOIN conversation_settings s
               ON s.conversation_id = c.id AND s.deleted_at IS NULL
             WHERE c.deleted_at IS NULL
               AND s.selected_preset_id = ?1
               AND s.use_provider_defaults = 0
               AND s.use_custom_parameters = 0
             ORDER BY c.updated_at DESC, c.id DESC
             LIMIT ?2",
        )
        .bind(preset_id)
        .bind(limit)
        .fetch_all(self.pool.as_ref())
        .await?;

        Ok(rows.iter().map(|row| row.get("id")).collect())
    }

    pub async fn delete_conversation_settings(&self, conversation_id: &str) -> Result<()> {
        sqlx::query(&crate::store::soft_delete::tombstone_update(
            "conversation_settings",
            "conversation_id = ?2 AND deleted_at IS NULL",
        ))
        .bind(chrono::Utc::now().to_rfc3339())
        .bind(conversation_id)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// What a conversation without its own selections offers: the
    /// globally enabled MCP servers, then the enabled builtin tools, and the
    /// enabled skills.
    async fn inherited_selection(&self) -> Result<(Vec<String>, Vec<String>)> {
        let mut tool_ids: Vec<String> = Vec::new();
        let mcp_tools = self.list_enabled_tools_by_type("mcp").await?;
        tool_ids.extend(mcp_tools.into_iter().map(|tool| tool.id));
        let builtin_tools = self.list_enabled_tools_by_type("builtin").await?;
        tool_ids.extend(builtin_tools.into_iter().map(|tool| tool.id));
        let skill_ids = self
            .list_skills()
            .await?
            .into_iter()
            .filter(|s| s.is_enabled)
            .map(|s| s.id)
            .collect();
        Ok((tool_ids, skill_ids))
    }

    /// The mode new conversations start in: the `default_permission_mode`
    /// setting, or [`PermissionMode::FAIL_SAFE`] when unset or unreadable.
    pub async fn default_permission_mode(&self) -> PermissionMode {
        match self.get_setting(DEFAULT_PERMISSION_MODE_KEY).await {
            Ok(Some(value)) => PermissionMode::parse(&value).unwrap_or(PermissionMode::FAIL_SAFE),
            Ok(None) => PermissionMode::FAIL_SAFE,
            Err(e) => {
                tracing::warn!("default_permission_mode unreadable: {e}");
                PermissionMode::FAIL_SAFE
            }
        }
    }

    /// The mode stored for this conversation, if one was ever chosen.
    pub async fn stored_permission_mode(
        &self,
        conversation_id: &str,
    ) -> Result<Option<PermissionMode>> {
        let stored: Option<Option<String>> = sqlx::query_scalar(
            "SELECT permission_mode FROM conversation_settings
             WHERE conversation_id = ? AND deleted_at IS NULL",
        )
        .bind(conversation_id)
        .fetch_optional(self.pool.as_ref())
        .await?;
        Ok(stored.flatten().as_deref().and_then(PermissionMode::parse))
    }

    /// The mode a turn of this conversation runs in: the one it stores, or
    /// else the device default, which the turn pins so that a later change
    /// of the default leaves a conversation that has run alone. Only the
    /// mode column is written. A failed pin is logged and the turn still
    /// runs in the default.
    pub async fn turn_permission_mode(&self, conversation_id: &str) -> PermissionMode {
        match self.stored_permission_mode(conversation_id).await {
            Ok(Some(mode)) => return mode,
            Ok(None) => {}
            Err(e) => {
                tracing::warn!("stored permission mode unreadable: {e}");
                return self.default_permission_mode().await;
            }
        }
        let mode = self.default_permission_mode().await;
        if let Err(e) = self
            .save_permission_mode_section(conversation_id, mode.as_str())
            .await
        {
            tracing::warn!("could not pin the permission mode: {e}");
        }
        mode
    }

    fn row_to_conversation_settings(
        &self,
        row: &sqlx::sqlite::SqliteRow,
        default_mode: PermissionMode,
    ) -> ConversationSettings {
        // NULL (a row a section save created): the column defaults.
        let use_provider_defaults: i32 = row
            .get::<Option<i32>, _>("use_provider_defaults")
            .unwrap_or(1);
        let use_custom_parameters: i32 = row
            .get::<Option<i32>, _>("use_custom_parameters")
            .unwrap_or(0);
        let parameter_overrides_json: Option<String> = row.get("parameter_overrides");
        let system_prompt_mode_str: String = row.get("system_prompt_mode");
        let user_prompt_mode_str: String = row.get("user_prompt_mode");
        let enabled_mcp_server_ids_json: Option<String> = row.get("enabled_mcp_server_ids");
        let enabled_skill_ids_json: Option<String> = row.get("enabled_skill_ids");

        let parameter_overrides = parameter_overrides_json
            .and_then(|json| serde_json::from_str(&json).ok())
            .unwrap_or_default();

        let enabled_mcp_server_ids = enabled_mcp_server_ids_json
            .and_then(|json| serde_json::from_str(&json).ok())
            .unwrap_or_default();

        let enabled_skill_ids = enabled_skill_ids_json
            .and_then(|json| serde_json::from_str(&json).ok())
            .unwrap_or_default();

        ConversationSettings {
            conversation_id: row.get("conversation_id"),
            use_provider_defaults: use_provider_defaults != 0,
            use_custom_parameters: use_custom_parameters != 0,
            parameter_overrides,
            context_message_count: row.get("context_message_count"),
            selected_preset_id: row.get("selected_preset_id"),
            system_prompt_mode: PromptMode::from(system_prompt_mode_str.as_str()),
            selected_system_prompt_id: row.get("selected_system_prompt_id"),
            custom_system_prompt: row.get("custom_system_prompt"),
            user_prompt_mode: PromptMode::from(user_prompt_mode_str.as_str()),
            selected_user_prompt_id: row.get("selected_user_prompt_id"),
            custom_user_prompt: row.get("custom_user_prompt"),
            enabled_mcp_server_ids,
            enabled_skill_ids,
            working_directory: row.get("working_directory"),
            permission_mode: row
                .get::<Option<String>, _>("permission_mode")
                .as_deref()
                .and_then(PermissionMode::parse)
                .unwrap_or(default_mode),
            reasoning_level: row
                .get::<Option<String>, _>("reasoning_level")
                .as_deref()
                .and_then(ReasoningLevel::parse),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::models::{CreateConversationRequest, CreatePromptRequest};

    async fn test_db() -> (Database, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        (db, dir)
    }

    async fn new_conversation(db: &Database) -> String {
        db.create_conversation(CreateConversationRequest {
            id: None,
            title: "Test conversation".to_string(),
        })
        .await
        .unwrap()
        .id
    }

    /// The tool ids the default path inherits: enabled MCP servers plus
    /// enabled builtin tools, in the order the implementation collects them.
    async fn global_tool_ids(db: &Database) -> Vec<String> {
        let mut ids: Vec<String> = db
            .list_enabled_tools_by_type("mcp")
            .await
            .unwrap()
            .into_iter()
            .map(|t| t.id)
            .collect();
        ids.extend(
            db.list_enabled_tools_by_type("builtin")
                .await
                .unwrap()
                .into_iter()
                .map(|t| t.id),
        );
        ids
    }

    async fn new_prompt(db: &Database, name: &str, is_system: bool) -> String {
        db.create_prompt(CreatePromptRequest {
            name: name.to_string(),
            content: format!("{name} content"),
            description: None,
            category: None,
            is_system: Some(is_system),
        })
        .await
        .unwrap()
        .id
    }

    #[tokio::test]
    async fn conversation_ids_by_prompt_matches_selected_prompts_only() {
        let (db, _dir) = test_db().await;
        let system_prompt = new_prompt(&db, "system", true).await;
        let user_prompt = new_prompt(&db, "user", false).await;

        let with_system = new_conversation(&db).await;
        let with_user = new_conversation(&db).await;
        let custom_mode = new_conversation(&db).await;
        let deleted = new_conversation(&db).await;

        db.update_conversation_settings(
            &with_system,
            UpdateConversationSettingsRequest {
                system_prompt_mode: Some(PromptMode::Existing),
                selected_system_prompt_id: Some(Some(system_prompt.clone())),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        db.update_conversation_settings(
            &with_user,
            UpdateConversationSettingsRequest {
                user_prompt_mode: Some(PromptMode::Existing),
                selected_user_prompt_id: Some(Some(user_prompt.clone())),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        // A stale id under a non-existing mode does not count as using it.
        db.update_conversation_settings(
            &custom_mode,
            UpdateConversationSettingsRequest {
                system_prompt_mode: Some(PromptMode::Custom),
                selected_system_prompt_id: Some(Some(system_prompt.clone())),
                custom_system_prompt: Some(Some("custom".to_string())),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        db.update_conversation_settings(
            &deleted,
            UpdateConversationSettingsRequest {
                system_prompt_mode: Some(PromptMode::Existing),
                selected_system_prompt_id: Some(Some(system_prompt.clone())),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        db.delete_conversation(&deleted).await.unwrap();

        assert_eq!(
            db.list_conversation_ids_by_prompt(&system_prompt, 10)
                .await
                .unwrap(),
            vec![with_system]
        );
        assert_eq!(
            db.list_conversation_ids_by_prompt(&user_prompt, 10)
                .await
                .unwrap(),
            vec![with_user]
        );
        assert!(
            db.list_conversation_ids_by_prompt("missing", 10)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn active_conversation_preset_follows_the_parameter_mode() {
        let (db, _dir) = test_db().await;
        let preset = db
            .get_default_model_parameter_preset()
            .await
            .unwrap()
            .unwrap();
        let conversation = new_conversation(&db).await;

        // No settings row and the default provider-defaults mode: no preset
        assert!(
            db.get_active_conversation_preset(&conversation)
                .await
                .unwrap()
                .is_none()
        );

        db.update_conversation_settings(
            &conversation,
            UpdateConversationSettingsRequest {
                use_provider_defaults: Some(false),
                use_custom_parameters: Some(false),
                selected_preset_id: Some(Some(preset.id.clone())),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(
            db.get_active_conversation_preset(&conversation)
                .await
                .unwrap()
                .map(|p| p.id),
            Some(preset.id.clone())
        );

        // Custom parameters take over even though the preset id is remembered
        db.update_conversation_settings(
            &conversation,
            UpdateConversationSettingsRequest {
                use_custom_parameters: Some(true),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert!(
            db.get_active_conversation_preset(&conversation)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn active_conversation_preset_ignores_deleted_presets() {
        let (db, _dir) = test_db().await;
        let preset = db
            .create_model_parameter_preset(
                crate::store::models::CreateModelParameterPresetRequest {
                    name: "Temp".to_string(),
                    description: None,
                    temperature: Some(0.1),
                    max_tokens: None,
                    top_p: None,
                    frequency_penalty: None,
                    presence_penalty: None,
                    additional_params: None,
                    is_default: None,
                },
            )
            .await
            .unwrap();
        let conversation = new_conversation(&db).await;
        db.update_conversation_settings(
            &conversation,
            UpdateConversationSettingsRequest {
                use_provider_defaults: Some(false),
                use_custom_parameters: Some(false),
                selected_preset_id: Some(Some(preset.id.clone())),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        db.delete_model_parameter_preset(&preset.id).await.unwrap();

        assert!(
            db.get_active_conversation_preset(&conversation)
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn conversation_ids_by_preset_requires_the_preset_to_be_active() {
        let (db, _dir) = test_db().await;
        let preset = db
            .get_default_model_parameter_preset()
            .await
            .unwrap()
            .unwrap()
            .id;

        let active = new_conversation(&db).await;
        let overridden = new_conversation(&db).await;
        // A conversation on provider defaults is never listed
        new_conversation(&db).await;

        db.update_conversation_settings(
            &active,
            UpdateConversationSettingsRequest {
                use_provider_defaults: Some(false),
                use_custom_parameters: Some(false),
                selected_preset_id: Some(Some(preset.clone())),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        // A remembered preset id while custom parameters are active does not count
        db.update_conversation_settings(
            &overridden,
            UpdateConversationSettingsRequest {
                use_provider_defaults: Some(false),
                use_custom_parameters: Some(true),
                selected_preset_id: Some(Some(preset.clone())),
                ..Default::default()
            },
        )
        .await
        .unwrap();

        assert_eq!(
            db.list_conversation_ids_by_preset(&preset, 10)
                .await
                .unwrap(),
            vec![active]
        );
        assert!(
            db.list_conversation_ids_by_preset("missing", 10)
                .await
                .unwrap()
                .is_empty()
        );
    }

    #[tokio::test]
    async fn get_returns_global_defaults_when_no_row_exists() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;

        let settings = db
            .get_conversation_settings(&conversation_id)
            .await
            .unwrap();
        assert_eq!(settings.conversation_id, conversation_id);
        assert!(settings.use_provider_defaults);
        assert!(!settings.use_custom_parameters);
        assert_eq!(settings.parameter_overrides.temperature, None);
        assert_eq!(settings.parameter_overrides.max_tokens, None);
        assert_eq!(settings.parameter_overrides.top_p, None);
        assert_eq!(settings.parameter_overrides.frequency_penalty, None);
        assert_eq!(settings.parameter_overrides.presence_penalty, None);
        assert_eq!(settings.context_message_count, None);
        assert_eq!(settings.selected_preset_id, None);
        assert_eq!(settings.system_prompt_mode, PromptMode::None);
        assert_eq!(settings.selected_system_prompt_id, None);
        assert_eq!(settings.custom_system_prompt, None);
        assert_eq!(settings.user_prompt_mode, PromptMode::None);
        assert_eq!(settings.selected_user_prompt_id, None);
        assert_eq!(settings.custom_user_prompt, None);
        assert_eq!(settings.working_directory, None);
        // Inherits globally enabled tools (builtin tools are seeded enabled)
        assert_eq!(settings.enabled_mcp_server_ids, global_tool_ids(&db).await);
        assert!(!settings.enabled_mcp_server_ids.is_empty());
        // No skills are seeded
        assert!(settings.enabled_skill_ids.is_empty());
    }

    #[tokio::test]
    async fn update_creates_and_round_trips_all_fields() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;
        let preset_id = db
            .get_default_model_parameter_preset()
            .await
            .unwrap()
            .unwrap()
            .id;
        let prompt = db
            .create_prompt(CreatePromptRequest {
                name: "User Prompt".to_string(),
                content: "Answer concisely".to_string(),
                description: None,
                category: None,
                is_system: Some(false),
            })
            .await
            .unwrap();

        let saved = db
            .update_conversation_settings(
                &conversation_id,
                UpdateConversationSettingsRequest {
                    use_provider_defaults: Some(false),
                    use_custom_parameters: Some(true),
                    parameter_overrides: Some(ModelParameterOverrides {
                        temperature: Some(0.2),
                        max_tokens: Some(512),
                        top_p: Some(0.9),
                        frequency_penalty: Some(0.0),
                        presence_penalty: Some(0.1),
                    }),
                    context_message_count: Some(Some(50)),
                    selected_preset_id: Some(Some(preset_id.clone())),
                    system_prompt_mode: Some(PromptMode::Custom),
                    selected_system_prompt_id: None,
                    custom_system_prompt: Some(Some("Custom system prompt".to_string())),
                    user_prompt_mode: Some(PromptMode::Existing),
                    selected_user_prompt_id: Some(Some(prompt.id.clone())),
                    custom_user_prompt: None,
                    enabled_mcp_server_ids: Some(vec!["tool-a".to_string(), "tool-b".to_string()]),
                    enabled_skill_ids: Some(vec!["skill-1".to_string()]),
                    working_directory: Some(Some("/tmp/chatshell".to_string())),
                    permission_mode: Some(PermissionMode::Ask),
                    reasoning_level: Some(Some(ReasoningLevel::Low)),
                },
            )
            .await
            .unwrap();
        assert_eq!(saved.conversation_id, conversation_id);

        // Read back through a fresh query: JSON columns are re-parsed
        let settings = db
            .get_conversation_settings(&conversation_id)
            .await
            .unwrap();
        assert!(!settings.use_provider_defaults);
        assert!(settings.use_custom_parameters);
        assert_eq!(settings.parameter_overrides.temperature, Some(0.2));
        assert_eq!(settings.parameter_overrides.max_tokens, Some(512));
        assert_eq!(settings.parameter_overrides.top_p, Some(0.9));
        assert_eq!(settings.parameter_overrides.frequency_penalty, Some(0.0));
        assert_eq!(settings.parameter_overrides.presence_penalty, Some(0.1));
        assert_eq!(settings.context_message_count, Some(50));
        assert_eq!(
            settings.selected_preset_id.as_deref(),
            Some(preset_id.as_str())
        );
        assert_eq!(settings.system_prompt_mode, PromptMode::Custom);
        assert_eq!(
            settings.custom_system_prompt.as_deref(),
            Some("Custom system prompt")
        );
        assert_eq!(settings.user_prompt_mode, PromptMode::Existing);
        assert_eq!(
            settings.selected_user_prompt_id.as_deref(),
            Some(prompt.id.as_str())
        );
        assert_eq!(
            settings.enabled_mcp_server_ids,
            vec!["tool-a".to_string(), "tool-b".to_string()]
        );
        assert_eq!(settings.enabled_skill_ids, vec!["skill-1".to_string()]);
        assert_eq!(settings.reasoning_level, Some(ReasoningLevel::Low));
        assert_eq!(
            settings.working_directory.as_deref(),
            Some("/tmp/chatshell")
        );
        assert_eq!(settings.permission_mode, PermissionMode::Ask);
    }

    #[tokio::test]
    async fn partial_update_preserves_untouched_fields() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;

        db.update_conversation_settings(
            &conversation_id,
            UpdateConversationSettingsRequest {
                use_custom_parameters: Some(true),
                context_message_count: Some(Some(20)),
                custom_system_prompt: Some(Some("Keep me".to_string())),
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let settings = db
            .update_conversation_settings(
                &conversation_id,
                UpdateConversationSettingsRequest {
                    enabled_mcp_server_ids: Some(vec!["only-tool".to_string()]),
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        // Only the tool list changed; the rest merged from the stored row
        assert_eq!(
            settings.enabled_mcp_server_ids,
            vec!["only-tool".to_string()]
        );
        assert!(settings.use_custom_parameters);
        assert_eq!(settings.context_message_count, Some(20));
        assert_eq!(settings.custom_system_prompt.as_deref(), Some("Keep me"));
    }

    #[tokio::test]
    async fn explicit_null_clears_stored_values() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;

        db.update_conversation_settings(
            &conversation_id,
            UpdateConversationSettingsRequest {
                context_message_count: Some(Some(20)),
                working_directory: Some(Some("/tmp/old".to_string())),
                custom_user_prompt: Some(Some("old".to_string())),
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let settings = db
            .update_conversation_settings(
                &conversation_id,
                UpdateConversationSettingsRequest {
                    context_message_count: Some(None),
                    working_directory: Some(None),
                    custom_user_prompt: Some(None),
                    ..Default::default()
                },
            )
            .await
            .unwrap();

        assert_eq!(settings.context_message_count, None);
        assert_eq!(settings.working_directory, None);
        assert_eq!(settings.custom_user_prompt, None);
    }

    #[tokio::test]
    async fn the_reasoning_level_is_set_kept_and_cleared_through_json() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;
        let update = |json: &str| -> UpdateConversationSettingsRequest {
            serde_json::from_str(json).unwrap()
        };

        let set = db
            .update_conversation_settings(&conversation_id, update(r#"{"reasoning_level":"high"}"#))
            .await
            .unwrap();
        assert_eq!(set.reasoning_level, Some(ReasoningLevel::High));

        // Another section's save leaves the level alone.
        let kept = db
            .update_conversation_settings(
                &conversation_id,
                update(r#"{"context_message_count":5}"#),
            )
            .await
            .unwrap();
        assert_eq!(kept.reasoning_level, Some(ReasoningLevel::High));
        db.save_permission_mode_section(&conversation_id, "yolo")
            .await
            .unwrap();
        let row = db.settings_row(&conversation_id).await.unwrap().unwrap();
        assert_eq!(row.reasoning_level.as_deref(), Some("high"));

        let cleared = db
            .update_conversation_settings(&conversation_id, update(r#"{"reasoning_level":null}"#))
            .await
            .unwrap();
        assert_eq!(cleared.reasoning_level, None);

        db.save_reasoning_level_section(&conversation_id, Some("off"))
            .await
            .unwrap();
        let settings = db
            .get_conversation_settings(&conversation_id)
            .await
            .unwrap();
        assert_eq!(settings.reasoning_level, Some(ReasoningLevel::Off));
        assert_eq!(settings.permission_mode, PermissionMode::Yolo);
    }

    #[tokio::test]
    async fn reset_tools_and_skills_restores_global_and_keeps_other_settings() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;

        db.update_conversation_settings(
            &conversation_id,
            UpdateConversationSettingsRequest {
                use_custom_parameters: Some(true),
                custom_system_prompt: Some(Some("Preserved prompt".to_string())),
                enabled_mcp_server_ids: Some(vec!["custom-tool".to_string()]),
                enabled_skill_ids: Some(vec!["custom-skill".to_string()]),
                ..Default::default()
            },
        )
        .await
        .unwrap();

        let settings = db
            .reset_tools_and_skills_to_global(&conversation_id)
            .await
            .unwrap();

        assert_eq!(settings.enabled_mcp_server_ids, global_tool_ids(&db).await);
        assert!(settings.enabled_skill_ids.is_empty());
        // Everything outside tools and skills is untouched by the reset
        assert!(settings.use_custom_parameters);
        assert_eq!(
            settings.custom_system_prompt.as_deref(),
            Some("Preserved prompt")
        );
    }

    #[tokio::test]
    async fn reset_without_existing_row_starts_from_defaults() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;

        let settings = db
            .reset_tools_and_skills_to_global(&conversation_id)
            .await
            .unwrap();
        assert_eq!(settings.conversation_id, conversation_id);
        assert_eq!(settings.enabled_mcp_server_ids, global_tool_ids(&db).await);
        // Fields the reset does not touch fall back to the defaults path
        assert!(settings.use_provider_defaults);
    }

    #[tokio::test]
    async fn delete_tombstones_row_and_upsert_revives_it() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;

        db.update_conversation_settings(
            &conversation_id,
            UpdateConversationSettingsRequest {
                context_message_count: Some(Some(10)),
                ..Default::default()
            },
        )
        .await
        .unwrap();

        db.delete_conversation_settings(&conversation_id)
            .await
            .unwrap();

        let deleted_at: Option<String> = sqlx::query_scalar(
            "SELECT deleted_at FROM conversation_settings WHERE conversation_id = ?",
        )
        .bind(&conversation_id)
        .fetch_one(db.pool())
        .await
        .unwrap();
        assert!(
            deleted_at.is_some(),
            "row must be tombstoned, not hard-deleted"
        );

        // Reads filter tombstones, so a deleted settings row falls back to
        // the computed defaults instead of the wiped payload.
        let defaults = db
            .get_conversation_settings(&conversation_id)
            .await
            .unwrap();
        assert!(defaults.use_provider_defaults);
        assert_eq!(defaults.context_message_count, None);
        assert!(
            !defaults.enabled_mcp_server_ids.is_empty(),
            "defaults inherit the seeded builtin tools"
        );
        assert_eq!(defaults.enabled_skill_ids, Vec::<String>::new());

        // The upsert overwrites the tombstone and the row reads normally again
        let revived = db
            .update_conversation_settings(
                &conversation_id,
                UpdateConversationSettingsRequest {
                    context_message_count: Some(Some(30)),
                    ..Default::default()
                },
            )
            .await
            .unwrap();
        assert_eq!(revived.context_message_count, Some(30));
    }

    #[tokio::test]
    async fn delete_missing_settings_is_ok() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;
        // No settings row was ever written for this conversation
        db.delete_conversation_settings(&conversation_id)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn new_conversations_follow_the_default_mode_setting() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;
        // A new database starts in auto; no setting falls back to ask.
        assert_eq!(db.default_permission_mode().await, PermissionMode::Auto);
        sqlx::query("DELETE FROM settings WHERE key = ?")
            .bind(DEFAULT_PERMISSION_MODE_KEY)
            .execute(db.pool.as_ref())
            .await
            .unwrap();
        assert_eq!(db.default_permission_mode().await, PermissionMode::Ask);
        assert_eq!(
            db.get_conversation_settings(&conversation_id)
                .await
                .unwrap()
                .permission_mode,
            PermissionMode::Ask
        );
        assert_eq!(
            db.stored_permission_mode(&conversation_id).await.unwrap(),
            None
        );
        // The setting drives conversations that never chose a mode.
        db.set_setting(DEFAULT_PERMISSION_MODE_KEY, "auto")
            .await
            .unwrap();
        assert_eq!(
            db.get_conversation_settings(&conversation_id)
                .await
                .unwrap()
                .permission_mode,
            PermissionMode::Auto
        );
        // Unknown values fail safe to ask.
        db.set_setting(DEFAULT_PERMISSION_MODE_KEY, "bogus")
            .await
            .unwrap();
        assert_eq!(db.default_permission_mode().await, PermissionMode::Ask);
    }

    #[tokio::test]
    async fn a_pinned_mode_ignores_later_default_changes() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;
        db.update_conversation_settings(
            &conversation_id,
            UpdateConversationSettingsRequest {
                permission_mode: Some(PermissionMode::Ask),
                ..Default::default()
            },
        )
        .await
        .unwrap();
        assert_eq!(
            db.stored_permission_mode(&conversation_id).await.unwrap(),
            Some(PermissionMode::Ask)
        );
        db.set_setting(DEFAULT_PERMISSION_MODE_KEY, "yolo")
            .await
            .unwrap();
        assert_eq!(
            db.get_conversation_settings(&conversation_id)
                .await
                .unwrap()
                .permission_mode,
            PermissionMode::Ask
        );
    }

    #[tokio::test]
    async fn a_first_turn_pins_the_default_mode() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;
        db.set_setting(DEFAULT_PERMISSION_MODE_KEY, "auto")
            .await
            .unwrap();

        assert_eq!(
            db.turn_permission_mode(&conversation_id).await,
            PermissionMode::Auto
        );
        assert_eq!(
            db.stored_permission_mode(&conversation_id).await.unwrap(),
            Some(PermissionMode::Auto)
        );
        // Later default changes leave the conversation alone.
        db.set_setting(DEFAULT_PERMISSION_MODE_KEY, "yolo")
            .await
            .unwrap();
        assert_eq!(
            db.turn_permission_mode(&conversation_id).await,
            PermissionMode::Auto
        );
        // The pin writes the mode only: the selections still follow the
        // global ones.
        let row = db.settings_row(&conversation_id).await.unwrap().unwrap();
        assert_eq!(row.enabled_mcp_server_ids, None);
        let settings = db
            .get_conversation_settings(&conversation_id)
            .await
            .unwrap();
        assert!(settings.use_provider_defaults);
        assert_eq!(settings.enabled_mcp_server_ids, global_tool_ids(&db).await);
    }

    #[tokio::test]
    async fn a_turn_keeps_the_mode_the_conversation_chose() {
        let (db, _dir) = test_db().await;
        let conversation_id = new_conversation(&db).await;
        db.save_permission_mode_section(&conversation_id, "yolo")
            .await
            .unwrap();
        db.set_setting(DEFAULT_PERMISSION_MODE_KEY, "ask")
            .await
            .unwrap();
        assert_eq!(
            db.turn_permission_mode(&conversation_id).await,
            PermissionMode::Yolo
        );
    }
}
