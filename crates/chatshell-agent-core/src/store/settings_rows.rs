//! `conversation_settings` as the mobile chats keep it: the raw row (JSON
//! columns as text, unset columns NULL), and one save per section (system
//! prompt, parameter source, MCP and skill selections, permission mode,
//! reasoning level).
//! A save creates the row when the conversation has none (unset columns
//! NULL, system prompt mode `none`), revives a tombstoned one, and leaves
//! the other sections' columns as they are.

use anyhow::Result;
use chrono::Utc;
use sqlx::FromRow;

use super::Database;

/// A conversation's settings row, column for column.
#[derive(Debug, Clone, Default, PartialEq, Eq, FromRow)]
pub struct SettingsRow {
    pub conversation_id: String,
    pub use_provider_defaults: Option<bool>,
    pub use_custom_parameters: Option<bool>,
    /// JSON object of parameter overrides.
    pub parameter_overrides: Option<String>,
    pub context_message_count: Option<i32>,
    pub selected_preset_id: Option<String>,
    pub system_prompt_mode: Option<String>,
    pub selected_system_prompt_id: Option<String>,
    pub custom_system_prompt: Option<String>,
    pub user_prompt_mode: Option<String>,
    pub selected_user_prompt_id: Option<String>,
    pub custom_user_prompt: Option<String>,
    /// JSON array of server ids; NULL: no conversation-level choice.
    pub enabled_mcp_server_ids: Option<String>,
    /// JSON array of skill ids; NULL: no conversation-level choice.
    pub enabled_skill_ids: Option<String>,
    pub working_directory: Option<String>,
    pub permission_mode: Option<String>,
    /// `off` | `low` | `medium` | `high`; NULL: no conversation-level choice.
    pub reasoning_level: Option<String>,
    pub updated_at: String,
}

/// One column value of a section save.
enum Value<'a> {
    Text(Option<&'a str>),
    Flag(bool),
}

impl Database {
    /// The conversation's live settings row, if it has one.
    pub async fn settings_row(&self, conversation_id: &str) -> Result<Option<SettingsRow>> {
        Ok(sqlx::query_as::<_, SettingsRow>(
            "SELECT conversation_id, use_provider_defaults, use_custom_parameters, \
                 parameter_overrides, context_message_count, selected_preset_id, \
                 system_prompt_mode, selected_system_prompt_id, custom_system_prompt, \
                 user_prompt_mode, selected_user_prompt_id, custom_user_prompt, \
                 enabled_mcp_server_ids, enabled_skill_ids, working_directory, \
                 permission_mode, reasoning_level, updated_at \
             FROM conversation_settings WHERE conversation_id = ? AND deleted_at IS NULL",
        )
        .bind(conversation_id)
        .fetch_optional(self.pool.as_ref())
        .await?)
    }

    /// `row` becomes the conversation's settings when it has none (a draft's
    /// first write); an existing live row is kept as it is, a tombstoned one
    /// is replaced.
    pub async fn insert_settings_row(&self, row: &SettingsRow) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(
            "INSERT INTO conversation_settings (conversation_id, use_provider_defaults, \
                 use_custom_parameters, parameter_overrides, context_message_count, \
                 selected_preset_id, system_prompt_mode, selected_system_prompt_id, \
                 custom_system_prompt, user_prompt_mode, selected_user_prompt_id, \
                 custom_user_prompt, enabled_mcp_server_ids, enabled_skill_ids, \
                 working_directory, permission_mode, reasoning_level, updated_at) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(conversation_id) DO UPDATE SET \
                 use_provider_defaults = excluded.use_provider_defaults, \
                 use_custom_parameters = excluded.use_custom_parameters, \
                 parameter_overrides = excluded.parameter_overrides, \
                 context_message_count = excluded.context_message_count, \
                 selected_preset_id = excluded.selected_preset_id, \
                 system_prompt_mode = excluded.system_prompt_mode, \
                 selected_system_prompt_id = excluded.selected_system_prompt_id, \
                 custom_system_prompt = excluded.custom_system_prompt, \
                 user_prompt_mode = excluded.user_prompt_mode, \
                 selected_user_prompt_id = excluded.selected_user_prompt_id, \
                 custom_user_prompt = excluded.custom_user_prompt, \
                 enabled_mcp_server_ids = excluded.enabled_mcp_server_ids, \
                 enabled_skill_ids = excluded.enabled_skill_ids, \
                 working_directory = excluded.working_directory, \
                 permission_mode = excluded.permission_mode, \
                 reasoning_level = excluded.reasoning_level, \
                 updated_at = excluded.updated_at, deleted_at = NULL \
             WHERE conversation_settings.deleted_at IS NOT NULL",
        )
        .bind(&row.conversation_id)
        .bind(row.use_provider_defaults)
        .bind(row.use_custom_parameters)
        .bind(&row.parameter_overrides)
        .bind(row.context_message_count)
        .bind(&row.selected_preset_id)
        .bind(&row.system_prompt_mode)
        .bind(&row.selected_system_prompt_id)
        .bind(&row.custom_system_prompt)
        .bind(&row.user_prompt_mode)
        .bind(&row.selected_user_prompt_id)
        .bind(&row.custom_user_prompt)
        .bind(&row.enabled_mcp_server_ids)
        .bind(&row.enabled_skill_ids)
        .bind(&row.working_directory)
        .bind(&row.permission_mode)
        .bind(&row.reasoning_level)
        .bind(&now)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Save the system prompt section (mode, selected prompt, custom text).
    pub async fn save_system_prompt_section(
        &self,
        conversation_id: &str,
        mode: &str,
        selected_prompt_id: Option<&str>,
        custom_prompt: Option<&str>,
    ) -> Result<()> {
        self.save_section(
            conversation_id,
            &[
                ("system_prompt_mode", Value::Text(Some(mode))),
                ("selected_system_prompt_id", Value::Text(selected_prompt_id)),
                ("custom_system_prompt", Value::Text(custom_prompt)),
            ],
        )
        .await
    }

    /// Save the parameter source section together (the caller applied the
    /// flag rules).
    pub async fn save_parameters_section(
        &self,
        conversation_id: &str,
        use_provider_defaults: bool,
        use_custom_parameters: bool,
        selected_preset_id: Option<&str>,
        parameter_overrides: Option<&str>,
    ) -> Result<()> {
        self.save_section(
            conversation_id,
            &[
                ("use_provider_defaults", Value::Flag(use_provider_defaults)),
                ("use_custom_parameters", Value::Flag(use_custom_parameters)),
                ("selected_preset_id", Value::Text(selected_preset_id)),
                ("parameter_overrides", Value::Text(parameter_overrides)),
            ],
        )
        .await
    }

    /// Save the MCP server and skill selections (JSON arrays; `None`: no
    /// conversation-level choice).
    pub async fn save_selections_section(
        &self,
        conversation_id: &str,
        enabled_mcp_server_ids: Option<&str>,
        enabled_skill_ids: Option<&str>,
    ) -> Result<()> {
        self.save_section(
            conversation_id,
            &[
                (
                    "enabled_mcp_server_ids",
                    Value::Text(enabled_mcp_server_ids),
                ),
                ("enabled_skill_ids", Value::Text(enabled_skill_ids)),
            ],
        )
        .await
    }

    /// Save the tool-approval mode (`ask` | `auto` | `yolo`).
    pub async fn save_permission_mode_section(
        &self,
        conversation_id: &str,
        mode: &str,
    ) -> Result<()> {
        self.save_section(
            conversation_id,
            &[("permission_mode", Value::Text(Some(mode)))],
        )
        .await
    }

    /// Save the reasoning level (`off` | `low` | `medium` | `high`; `None`:
    /// the parameter source and the provider decide).
    pub async fn save_reasoning_level_section(
        &self,
        conversation_id: &str,
        level: Option<&str>,
    ) -> Result<()> {
        self.save_section(conversation_id, &[("reasoning_level", Value::Text(level))])
            .await
    }

    async fn save_section(
        &self,
        conversation_id: &str,
        columns: &[(&str, Value<'_>)],
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut tx = self.pool.begin().await?;
        sqlx::query(
            "INSERT OR IGNORE INTO conversation_settings (conversation_id, \
                 use_provider_defaults, use_custom_parameters, system_prompt_mode, \
                 user_prompt_mode, updated_at) VALUES (?, NULL, NULL, 'none', NULL, ?)",
        )
        .bind(conversation_id)
        .bind(&now)
        .execute(&mut *tx)
        .await?;
        let assignments: Vec<String> = columns
            .iter()
            .map(|(column, _)| format!("{column} = ?"))
            .collect();
        let sql = format!(
            "UPDATE conversation_settings SET {}, updated_at = ?, deleted_at = NULL \
             WHERE conversation_id = ?",
            assignments.join(", ")
        );
        let mut query = sqlx::query(&sql);
        for (_, value) in columns {
            query = match value {
                Value::Text(text) => query.bind(*text),
                Value::Flag(flag) => query.bind(*flag),
            };
        }
        query
            .bind(&now)
            .bind(conversation_id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::models::CreateConversationRequest;

    async fn conversation() -> (Database, tempfile::TempDir, String) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        let conversation = db
            .create_conversation(CreateConversationRequest {
                id: None,
                title: "c".into(),
            })
            .await
            .unwrap();
        (db, dir, conversation.id)
    }

    #[tokio::test]
    async fn a_first_save_creates_the_row_and_sections_keep_each_other() {
        let (db, _dir, id) = conversation().await;
        assert!(db.settings_row(&id).await.unwrap().is_none());

        db.save_permission_mode_section(&id, "auto").await.unwrap();
        let row = db.settings_row(&id).await.unwrap().unwrap();
        assert_eq!(row.permission_mode.as_deref(), Some("auto"));
        assert_eq!(row.system_prompt_mode.as_deref(), Some("none"));
        assert_eq!(row.use_provider_defaults, None, "unset columns stay NULL");
        assert_eq!(row.user_prompt_mode, None);

        db.save_parameters_section(&id, false, true, None, Some(r#"{"temperature":0.5}"#))
            .await
            .unwrap();
        db.save_system_prompt_section(&id, "custom", None, Some("Be brief."))
            .await
            .unwrap();
        db.save_selections_section(&id, Some(r#"["s1"]"#), None)
            .await
            .unwrap();

        let row = db.settings_row(&id).await.unwrap().unwrap();
        assert_eq!(row.permission_mode.as_deref(), Some("auto"));
        assert_eq!(row.use_provider_defaults, Some(false));
        assert_eq!(row.use_custom_parameters, Some(true));
        assert_eq!(
            row.parameter_overrides.as_deref(),
            Some(r#"{"temperature":0.5}"#)
        );
        assert_eq!(row.system_prompt_mode.as_deref(), Some("custom"));
        assert_eq!(row.custom_system_prompt.as_deref(), Some("Be brief."));
        assert_eq!(row.enabled_mcp_server_ids.as_deref(), Some(r#"["s1"]"#));
        assert_eq!(row.enabled_skill_ids, None);
    }

    #[tokio::test]
    async fn a_whole_row_lands_only_where_none_lives() {
        let (db, _dir, id) = conversation().await;
        let draft = SettingsRow {
            conversation_id: id.clone(),
            system_prompt_mode: Some("custom".into()),
            custom_system_prompt: Some("Draft prompt".into()),
            permission_mode: Some("auto".into()),
            ..Default::default()
        };
        db.insert_settings_row(&draft).await.unwrap();
        let row = db.settings_row(&id).await.unwrap().unwrap();
        assert_eq!(row.custom_system_prompt.as_deref(), Some("Draft prompt"));
        assert_eq!(row.permission_mode.as_deref(), Some("auto"));

        // A live row is kept.
        db.insert_settings_row(&SettingsRow {
            permission_mode: Some("yolo".into()),
            ..draft.clone()
        })
        .await
        .unwrap();
        assert_eq!(
            db.settings_row(&id)
                .await
                .unwrap()
                .unwrap()
                .permission_mode
                .as_deref(),
            Some("auto")
        );
    }

    #[tokio::test]
    async fn a_save_revives_a_tombstoned_row() {
        let (db, _dir, id) = conversation().await;
        db.save_permission_mode_section(&id, "ask").await.unwrap();
        sqlx::query("UPDATE conversation_settings SET deleted_at = 'x' WHERE conversation_id = ?")
            .bind(&id)
            .execute(db.pool())
            .await
            .unwrap();
        assert!(db.settings_row(&id).await.unwrap().is_none());

        db.save_system_prompt_section(&id, "none", None, None)
            .await
            .unwrap();
        let row = db.settings_row(&id).await.unwrap().unwrap();
        assert_eq!(row.system_prompt_mode.as_deref(), Some("none"));
        assert_eq!(row.permission_mode.as_deref(), Some("ask"));
    }
}
