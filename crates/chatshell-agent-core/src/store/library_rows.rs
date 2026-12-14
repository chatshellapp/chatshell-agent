//! `prompts` and `model_parameter_presets` as the mobile apps keep them:
//! raw rows, saves that keep a row's id (and bring a tombstone back), the
//! payload-wiping deletes, and the lookups their editors need.

use anyhow::Result;
use chrono::Utc;
use sqlx::FromRow;

use super::Database;
use super::soft_delete::tombstone_update;

/// One `prompts` row, column for column.
#[derive(Debug, Clone, Default, PartialEq, FromRow)]
pub struct PromptRow {
    pub id: String,
    pub name: String,
    pub content: String,
    pub description: Option<String>,
    pub category: Option<String>,
    /// NULL on wiped tombstones.
    pub is_system: Option<bool>,
    pub is_starred: Option<bool>,
    pub created_at: String,
    pub updated_at: String,
}

/// One `model_parameter_presets` row, column for column.
#[derive(Debug, Clone, Default, PartialEq, FromRow)]
pub struct PresetRow {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub temperature: Option<f64>,
    pub max_tokens: Option<i64>,
    pub top_p: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    /// JSON object of provider-specific parameters.
    pub additional_params: Option<String>,
    pub is_system: Option<bool>,
    pub is_default: Option<bool>,
    pub created_at: String,
    pub updated_at: String,
    pub deleted_at: Option<String>,
}

const PROMPT_COLUMNS: &str =
    "id, name, content, description, category, is_system, is_starred, created_at, updated_at";

const PRESET_COLUMNS: &str = "id, name, description, temperature, max_tokens, top_p, \
     frequency_penalty, presence_penalty, additional_params, is_system, is_default, \
     created_at, updated_at, deleted_at";

impl Database {
    // ---- Prompts ----

    /// Live prompts, starred first, then by category (uncategorized last)
    /// and name. `is_system` keeps only system or only user prompts.
    pub async fn prompt_rows(&self, is_system: Option<bool>) -> Result<Vec<PromptRow>> {
        let filter = match is_system {
            Some(true) => "AND ifnull(is_system, 0) = 1 ",
            Some(false) => "AND ifnull(is_system, 0) = 0 ",
            None => "",
        };
        Ok(sqlx::query_as(&format!(
            "SELECT {PROMPT_COLUMNS} FROM prompts WHERE deleted_at IS NULL {filter}\
             ORDER BY ifnull(is_starred, 0) DESC, category IS NULL, category COLLATE NOCASE, \
                 name COLLATE NOCASE, id"
        ))
        .fetch_all(self.pool.as_ref())
        .await?)
    }

    pub async fn prompt_row(&self, id: &str) -> Result<Option<PromptRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {PROMPT_COLUMNS} FROM prompts WHERE id = ? AND deleted_at IS NULL"
        ))
        .bind(id)
        .fetch_optional(self.pool.as_ref())
        .await?)
    }

    /// Insert or replace a prompt by id. An existing row (a tombstone
    /// included) keeps its creation time and comes back to life; an empty
    /// `created_at` on a new row means now.
    pub async fn put_prompt_row(&self, row: &PromptRow) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let created_at = if row.created_at.is_empty() {
            &now
        } else {
            &row.created_at
        };
        sqlx::query(
            "INSERT INTO prompts (id, name, content, description, category, is_system, \
                 is_starred, created_at, updated_at) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET \
                 name = excluded.name, content = excluded.content, \
                 description = excluded.description, category = excluded.category, \
                 is_system = excluded.is_system, is_starred = excluded.is_starred, \
                 updated_at = excluded.updated_at, deleted_at = NULL",
        )
        .bind(&row.id)
        .bind(&row.name)
        .bind(&row.content)
        .bind(&row.description)
        .bind(&row.category)
        .bind(row.is_system)
        .bind(row.is_starred)
        .bind(created_at)
        .bind(&row.updated_at)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    pub async fn set_prompt_starred(&self, id: &str, starred: bool) -> Result<()> {
        sqlx::query(
            "UPDATE prompts SET is_starred = ?, updated_at = ? WHERE id = ? AND deleted_at IS NULL",
        )
        .bind(starred)
        .bind(Utc::now().to_rfc3339())
        .bind(id)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Tombstone a prompt with the payload wipe.
    pub async fn delete_prompt_row(&self, id: &str) -> Result<()> {
        sqlx::query(&tombstone_update(
            "prompts",
            "id = ?2 AND deleted_at IS NULL",
        ))
        .bind(Utc::now().to_rfc3339())
        .bind(id)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Move a category's live prompts to `new_name` (None: uncategorized).
    pub async fn rename_prompt_category(
        &self,
        category: &str,
        new_name: Option<&str>,
    ) -> Result<()> {
        sqlx::query(
            "UPDATE prompts SET category = ?, updated_at = ? \
             WHERE category = ? AND deleted_at IS NULL",
        )
        .bind(new_name)
        .bind(Utc::now().to_rfc3339())
        .bind(category)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    // ---- Parameter presets ----

    /// Live presets: the default first, then system ones, then by name.
    pub async fn preset_rows(&self) -> Result<Vec<PresetRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {PRESET_COLUMNS} FROM model_parameter_presets WHERE deleted_at IS NULL \
             ORDER BY ifnull(is_default, 0) DESC, ifnull(is_system, 0) DESC, name, id"
        ))
        .fetch_all(self.pool.as_ref())
        .await?)
    }

    /// A preset by id; `include_deleted` also finds a tombstone.
    pub async fn preset_row(&self, id: &str, include_deleted: bool) -> Result<Option<PresetRow>> {
        let filter = if include_deleted {
            ""
        } else {
            " AND deleted_at IS NULL"
        };
        Ok(sqlx::query_as(&format!(
            "SELECT {PRESET_COLUMNS} FROM model_parameter_presets WHERE id = ?{filter}"
        ))
        .bind(id)
        .fetch_optional(self.pool.as_ref())
        .await?)
    }

    /// Whether another row, a tombstone included, holds `name` (the column
    /// is unique across all rows).
    pub async fn preset_name_taken(&self, name: &str, except_id: &str) -> Result<bool> {
        let (count,): (i64,) = sqlx::query_as(
            "SELECT COUNT(*) FROM model_parameter_presets WHERE name = ? AND id <> ?",
        )
        .bind(name)
        .bind(except_id)
        .fetch_one(self.pool.as_ref())
        .await?;
        Ok(count > 0)
    }

    /// Insert or replace a preset by id, bringing a tombstone back. An
    /// existing row keeps its creation time; a default preset clears the
    /// other defaults in the same transaction.
    pub async fn put_preset_row(&self, row: &PresetRow) -> Result<()> {
        let mut tx = self.pool.begin().await?;
        if row.is_default == Some(true) {
            sqlx::query(
                "UPDATE model_parameter_presets SET is_default = 0, updated_at = ? \
                 WHERE is_default = 1 AND deleted_at IS NULL AND id <> ?",
            )
            .bind(&row.updated_at)
            .bind(&row.id)
            .execute(&mut *tx)
            .await?;
        }
        sqlx::query(
            "INSERT INTO model_parameter_presets (id, name, description, temperature, max_tokens, \
                 top_p, frequency_penalty, presence_penalty, additional_params, is_system, \
                 is_default, created_at, updated_at) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET \
                 name = excluded.name, description = excluded.description, \
                 temperature = excluded.temperature, max_tokens = excluded.max_tokens, \
                 top_p = excluded.top_p, frequency_penalty = excluded.frequency_penalty, \
                 presence_penalty = excluded.presence_penalty, \
                 additional_params = excluded.additional_params, is_system = excluded.is_system, \
                 is_default = excluded.is_default, updated_at = excluded.updated_at, \
                 deleted_at = NULL",
        )
        .bind(&row.id)
        .bind(&row.name)
        .bind(&row.description)
        .bind(row.temperature)
        .bind(row.max_tokens)
        .bind(row.top_p)
        .bind(row.frequency_penalty)
        .bind(row.presence_penalty)
        .bind(&row.additional_params)
        .bind(row.is_system)
        .bind(row.is_default)
        .bind(&row.created_at)
        .bind(&row.updated_at)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Make a live preset the only default.
    pub async fn set_default_preset_row(&self, id: &str) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut tx = self.pool.begin().await?;
        sqlx::query(
            "UPDATE model_parameter_presets SET is_default = 0, updated_at = ? \
             WHERE is_default = 1 AND deleted_at IS NULL AND id <> ?",
        )
        .bind(&now)
        .bind(id)
        .execute(&mut *tx)
        .await?;
        sqlx::query(
            "UPDATE model_parameter_presets SET is_default = 1, updated_at = ? \
             WHERE id = ? AND deleted_at IS NULL",
        )
        .bind(&now)
        .bind(id)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Tombstone a preset with the payload wipe. The editor's rules (no
    /// system preset, not the default, not used by an assistant) are the
    /// caller's to check first.
    pub async fn delete_preset_row(&self, id: &str) -> Result<()> {
        sqlx::query(&tombstone_update(
            "model_parameter_presets",
            "id = ?2 AND deleted_at IS NULL",
        ))
        .bind(Utc::now().to_rfc3339())
        .bind(id)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Live assistants on a preset, by name.
    pub async fn assistants_using_preset(&self, preset_id: &str) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT id FROM assistants \
             WHERE deleted_at IS NULL AND model_parameter_preset_id = ? ORDER BY name, id",
        )
        .bind(preset_id)
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok(rows.into_iter().map(|(id,)| id).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn db() -> (Database, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        (db, dir)
    }

    fn prompt(id: &str, name: &str, category: Option<&str>, is_system: bool) -> PromptRow {
        PromptRow {
            id: id.into(),
            name: name.into(),
            content: "text".into(),
            category: category.map(Into::into),
            is_system: Some(is_system),
            is_starred: Some(false),
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
            ..Default::default()
        }
    }

    fn names(rows: &[PromptRow]) -> Vec<&str> {
        rows.iter().map(|r| r.name.as_str()).collect()
    }

    #[tokio::test]
    async fn prompts_list_in_library_order_and_by_kind() {
        let (db, _dir) = db().await;
        db.put_prompt_row(&prompt("1", "b", None, false))
            .await
            .unwrap();
        db.put_prompt_row(&prompt("2", "a", Some("Work"), false))
            .await
            .unwrap();
        db.put_prompt_row(&prompt("3", "z", Some("art"), true))
            .await
            .unwrap();
        db.put_prompt_row(&prompt("4", "c", None, false))
            .await
            .unwrap();
        db.set_prompt_starred("4", true).await.unwrap();

        assert_eq!(
            names(&db.prompt_rows(None).await.unwrap()),
            ["c", "z", "a", "b"]
        );
        assert_eq!(names(&db.prompt_rows(Some(true)).await.unwrap()), ["z"]);
        assert_eq!(
            names(&db.prompt_rows(Some(false)).await.unwrap()),
            ["c", "a", "b"]
        );
    }

    #[tokio::test]
    async fn prompt_save_keeps_creation_and_revives_and_categories_rename() {
        let (db, _dir) = db().await;
        let mut new = prompt("p", "n", Some("Old"), false);
        new.created_at = String::new();
        db.put_prompt_row(&new).await.unwrap();
        let created = db.prompt_row("p").await.unwrap().unwrap().created_at;
        assert!(!created.is_empty(), "an empty creation time means now");

        db.delete_prompt_row("p").await.unwrap();
        assert!(db.prompt_row("p").await.unwrap().is_none());
        let mut again = prompt("p", "n2", Some("Old"), false);
        again.created_at = "2030-01-01T00:00:00Z".into();
        db.put_prompt_row(&again).await.unwrap();
        let row = db.prompt_row("p").await.unwrap().unwrap();
        assert_eq!(row.name, "n2", "saving revives the tombstone");
        assert_eq!(row.created_at, created, "keeps its creation time");

        db.rename_prompt_category("Old", Some("New")).await.unwrap();
        assert_eq!(
            db.prompt_row("p")
                .await
                .unwrap()
                .unwrap()
                .category
                .as_deref(),
            Some("New")
        );
        db.rename_prompt_category("New", None).await.unwrap();
        assert_eq!(db.prompt_row("p").await.unwrap().unwrap().category, None);
    }

    fn preset(id: &str, name: &str) -> PresetRow {
        PresetRow {
            id: id.into(),
            name: name.into(),
            temperature: Some(0.5),
            is_system: Some(false),
            is_default: Some(false),
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn presets_one_default_names_and_delete() {
        let (db, _dir) = db().await;
        // A fresh database seeds the system presets; count from there.
        let seeded = db.preset_rows().await.unwrap().len();
        db.put_preset_row(&preset("a", "Alpha")).await.unwrap();
        let mut b = preset("b", "Beta");
        b.is_default = Some(true);
        db.put_preset_row(&b).await.unwrap();
        let defaults: Vec<_> = db
            .preset_rows()
            .await
            .unwrap()
            .into_iter()
            .filter(|p| p.is_default == Some(true))
            .map(|p| p.id)
            .collect();
        assert_eq!(defaults, ["b"], "one default");
        assert_eq!(
            db.preset_rows().await.unwrap()[0].id,
            "b",
            "the default first"
        );

        db.set_default_preset_row("a").await.unwrap();
        assert_eq!(
            db.preset_row("b", false).await.unwrap().unwrap().is_default,
            Some(false)
        );

        assert!(db.preset_name_taken("Alpha", "b").await.unwrap());
        assert!(!db.preset_name_taken("Alpha", "a").await.unwrap());

        db.delete_preset_row("b").await.unwrap();
        assert!(db.preset_row("b", false).await.unwrap().is_none());
        let gone = db.preset_row("b", true).await.unwrap().unwrap();
        assert_eq!(gone.temperature, None, "payload wiped");
        assert!(
            db.preset_name_taken("Beta", "x").await.unwrap(),
            "a tombstone keeps its name"
        );
        assert_eq!(db.preset_rows().await.unwrap().len(), seeded + 1);

        db.put_preset_row(&preset("b", "Beta")).await.unwrap();
        assert!(
            db.preset_row("b", false).await.unwrap().is_some(),
            "saving revives it"
        );
    }

    #[tokio::test]
    async fn assistants_on_a_preset() {
        let (db, _dir) = db().await;
        db.put_preset_row(&preset("p", "P")).await.unwrap();
        sqlx::raw_sql(
            "INSERT INTO providers (id, name, provider_type, created_at, updated_at) \
                 VALUES ('pv', 'P', 'openai', '', ''); \
             INSERT INTO models (id, name, provider_id, model_id, created_at, updated_at) \
                 VALUES ('m', 'm', 'pv', 'm', '', ''); \
             INSERT INTO assistants (id, name, system_prompt, model_id, model_parameter_preset_id, \
                 created_at, updated_at) VALUES \
                 ('a2', 'Zed', 's', 'm', 'p', '', ''), ('a1', 'Amy', 's', 'm', 'p', '', ''), \
                 ('a3', 'Other', 's', 'm', NULL, '', '');",
        )
        .execute(db.pool.as_ref())
        .await
        .unwrap();
        assert_eq!(db.assistants_using_preset("p").await.unwrap(), ["a1", "a2"]);
    }
}
