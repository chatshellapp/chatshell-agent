//! `skills` as the mobile apps keep them: raw rows (the required tools and
//! the files manifest as JSON text), whole-row saves that keep the id and
//! revive a tombstone, the enable switch, the delete that tombstones the
//! skill and its assistant links, and the global selections a conversation
//! without its own settings starts from.

use anyhow::Result;
use chrono::Utc;
use sqlx::FromRow;

use super::Database;
use super::assistant_rows::replace_links;
use super::soft_delete::tombstone_update;

/// One `skills` row, column for column.
#[derive(Debug, Clone, Default, PartialEq, Eq, FromRow)]
pub struct SkillRow {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub source: String,
    /// The folder; kept on tombstones (peers match their folder by it).
    pub path: String,
    pub icon: Option<String>,
    /// JSON array of tool ids.
    pub required_tool_ids: Option<String>,
    pub allow_model_invocation: Option<bool>,
    pub allow_user_invocation: Option<bool>,
    pub content_hash: Option<String>,
    pub cached_instructions: Option<String>,
    /// NULL on wiped tombstones.
    pub is_enabled: Option<bool>,
    /// JSON array of `{path, hash, size, executable}`.
    pub files_manifest: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub deleted_at: Option<String>,
}

const COLUMNS: &str = "id, name, description, source, path, icon, required_tool_ids, \
     allow_model_invocation, allow_user_invocation, content_hash, cached_instructions, \
     is_enabled, files_manifest, created_at, updated_at, deleted_at";

impl Database {
    /// Live skills by name (case ignored), then source.
    pub async fn skill_rows(&self) -> Result<Vec<SkillRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM skills WHERE deleted_at IS NULL \
             ORDER BY name COLLATE NOCASE, source, id"
        ))
        .fetch_all(self.pool.as_ref())
        .await?)
    }

    /// Live skills among `ids`, in `ids` order.
    pub async fn skill_rows_by_ids(&self, ids: &[String]) -> Result<Vec<SkillRow>> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        let rows: Vec<SkillRow> = sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM skills \
             WHERE id IN (SELECT value FROM json_each(?)) AND deleted_at IS NULL"
        ))
        .bind(serde_json::to_string(ids)?)
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok(ids
            .iter()
            .filter_map(|id| rows.iter().find(|r| &r.id == id).cloned())
            .collect())
    }

    pub async fn skill_row(&self, id: &str) -> Result<Option<SkillRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM skills WHERE id = ? AND deleted_at IS NULL"
        ))
        .bind(id)
        .fetch_optional(self.pool.as_ref())
        .await?)
    }

    /// The row holding a skill's natural key, live or a tombstone (the
    /// key is unique across both).
    pub async fn skill_row_by_name(&self, name: &str, source: &str) -> Result<Option<SkillRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM skills WHERE name = ? AND source = ?"
        ))
        .bind(name)
        .bind(source)
        .fetch_optional(self.pool.as_ref())
        .await?)
    }

    /// Whether a live user skill already lives in folder `path`.
    pub async fn skill_folder_taken(&self, path: &str) -> Result<bool> {
        Ok(sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM skills \
             WHERE source = 'user' AND path = ? AND deleted_at IS NULL)",
        )
        .bind(path)
        .fetch_one(self.pool.as_ref())
        .await?)
    }

    /// Insert or replace a skill by id; an existing row (a tombstone too)
    /// keeps its creation time and comes back to life.
    pub async fn put_skill_row(&self, row: &SkillRow) -> Result<()> {
        sqlx::query(
            "INSERT INTO skills (id, name, description, source, path, icon, required_tool_ids, \
                 allow_model_invocation, allow_user_invocation, content_hash, \
                 cached_instructions, is_enabled, files_manifest, created_at, updated_at) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET \
                 name = excluded.name, description = excluded.description, \
                 source = excluded.source, path = excluded.path, icon = excluded.icon, \
                 required_tool_ids = excluded.required_tool_ids, \
                 allow_model_invocation = excluded.allow_model_invocation, \
                 allow_user_invocation = excluded.allow_user_invocation, \
                 content_hash = excluded.content_hash, \
                 cached_instructions = excluded.cached_instructions, \
                 is_enabled = excluded.is_enabled, files_manifest = excluded.files_manifest, \
                 updated_at = excluded.updated_at, deleted_at = NULL",
        )
        .bind(&row.id)
        .bind(&row.name)
        .bind(&row.description)
        .bind(&row.source)
        .bind(&row.path)
        .bind(&row.icon)
        .bind(&row.required_tool_ids)
        .bind(row.allow_model_invocation)
        .bind(row.allow_user_invocation)
        .bind(&row.content_hash)
        .bind(&row.cached_instructions)
        .bind(row.is_enabled)
        .bind(&row.files_manifest)
        .bind(&row.created_at)
        .bind(&row.updated_at)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Turn live skills on or off; a skill already in that state is not
    /// touched (its `updated_at` stays, so nothing syncs for it).
    pub async fn set_skill_rows_enabled(&self, ids: &[String], enabled: bool) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut tx = self.pool.begin().await?;
        for id in ids {
            sqlx::query(
                "UPDATE skills SET is_enabled = ?, updated_at = ? \
                 WHERE id = ? AND deleted_at IS NULL AND COALESCE(is_enabled, 1) <> ?",
            )
            .bind(enabled)
            .bind(&now)
            .bind(id)
            .bind(enabled)
            .execute(&mut *tx)
            .await?;
        }
        tx.commit().await?;
        Ok(())
    }

    /// Tombstone a skill with the payload wipe (keeping `path`) and its
    /// assistant links, in one transaction.
    pub async fn delete_skill_row(&self, id: &str) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut tx = self.pool.begin().await?;
        sqlx::query(
            "UPDATE assistant_skills SET deleted_at = ?, updated_at = ? \
             WHERE skill_id = ? AND deleted_at IS NULL",
        )
        .bind(&now)
        .bind(&now)
        .bind(id)
        .execute(&mut *tx)
        .await?;
        sqlx::query(&tombstone_update(
            "skills",
            "id = ?2 AND deleted_at IS NULL",
        ))
        .bind(&now)
        .bind(id)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Make `skill_ids` an assistant's live skill links, in order.
    pub async fn set_assistant_skill_ids(
        &self,
        assistant_id: &str,
        skill_ids: &[String],
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut tx = self.pool.begin().await?;
        replace_links(
            &mut tx,
            ("assistant_skills", "skill_id"),
            assistant_id,
            skill_ids,
            &now,
        )
        .await?;
        tx.commit().await?;
        Ok(())
    }

    /// What a conversation without its own selections starts from: the
    /// enabled tools (MCP servers by name, then builtin tools) and the
    /// enabled skills by name. The tool ids are what desktop's
    /// `resetToolsAndSkillsToGlobal` restores and what
    /// `get_conversation_settings` inherits: builtins included, or a
    /// conversation reset on a phone would lose them on every device.
    pub async fn global_selection_ids(&self) -> Result<(Vec<String>, Vec<String>)> {
        let servers: Vec<(String,)> = sqlx::query_as(
            "SELECT id FROM tools WHERE type IN ('mcp', 'builtin') AND deleted_at IS NULL \
                 AND COALESCE(is_enabled, 1) != 0 \
                 ORDER BY type = 'builtin', name COLLATE NOCASE, id",
        )
        .fetch_all(self.pool.as_ref())
        .await?;
        let skills: Vec<(String,)> = sqlx::query_as(
            "SELECT id FROM skills WHERE deleted_at IS NULL \
                 AND COALESCE(is_enabled, 1) != 0 ORDER BY name COLLATE NOCASE, id",
        )
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok((
            servers.into_iter().map(|(id,)| id).collect(),
            skills.into_iter().map(|(id,)| id).collect(),
        ))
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

    fn skill(id: &str, name: &str, path: &str) -> SkillRow {
        SkillRow {
            id: id.into(),
            name: name.into(),
            description: Some("d".into()),
            source: "user".into(),
            path: path.into(),
            required_tool_ids: Some("[]".into()),
            allow_model_invocation: Some(true),
            allow_user_invocation: Some(true),
            cached_instructions: Some("do it".into()),
            is_enabled: Some(true),
            files_manifest: Some("[]".into()),
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn save_list_lookup_switch_and_delete() {
        let (db, _dir) = db().await;
        db.put_skill_row(&skill("s2", "beta", "beta"))
            .await
            .unwrap();
        db.put_skill_row(&skill("s1", "Alpha", "alpha"))
            .await
            .unwrap();
        let names: Vec<_> = db
            .skill_rows()
            .await
            .unwrap()
            .into_iter()
            .map(|s| s.name)
            .collect();
        assert_eq!(names, ["Alpha", "beta"]);
        let by_ids: Vec<_> = db
            .skill_rows_by_ids(&["s2".into(), "nope".into(), "s1".into()])
            .await
            .unwrap()
            .into_iter()
            .map(|s| s.id)
            .collect();
        assert_eq!(by_ids, ["s2", "s1"], "in the order asked, missing skipped");
        assert!(db.skill_folder_taken("alpha").await.unwrap());

        db.set_skill_rows_enabled(&["s1".into()], false)
            .await
            .unwrap();
        let before = db.skill_row("s1").await.unwrap().unwrap().updated_at;
        db.set_skill_rows_enabled(&["s1".into()], false)
            .await
            .unwrap();
        assert_eq!(
            db.skill_row("s1").await.unwrap().unwrap().updated_at,
            before,
            "no-op untouched"
        );
        assert_eq!(db.global_selection_ids().await.unwrap().1, ["s2"]);

        db.delete_skill_row("s1").await.unwrap();
        assert!(db.skill_row("s1").await.unwrap().is_none());
        let gone = db
            .skill_row_by_name("Alpha", "user")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(gone.path, "alpha", "the tombstone keeps its folder");
        assert_eq!(gone.cached_instructions, None);
        assert!(!db.skill_folder_taken("alpha").await.unwrap());

        let mut again = skill("s1", "Alpha", "alpha");
        again.created_at = "2030-01-01T00:00:00Z".into();
        db.put_skill_row(&again).await.unwrap();
        let row = db.skill_row("s1").await.unwrap().unwrap();
        assert_eq!(
            row.created_at, "2026-01-01T00:00:00Z",
            "revived, keeping its creation time"
        );
    }

    #[tokio::test]
    async fn assistant_links_and_global_servers() {
        let (db, _dir) = db().await;
        db.put_skill_row(&skill("s1", "a", "a")).await.unwrap();
        db.put_skill_row(&skill("s2", "b", "b")).await.unwrap();
        sqlx::raw_sql(
            "INSERT INTO providers (id, name, provider_type, created_at, updated_at) \
                 VALUES ('pv', 'P', 'openai', '', ''); \
             INSERT INTO models (id, name, provider_id, model_id, created_at, updated_at) \
                 VALUES ('m', 'm', 'pv', 'm', '', ''); \
             INSERT INTO assistants (id, name, system_prompt, model_id, created_at, updated_at) \
                 VALUES ('a', 'A', 's', 'm', '', ''); \
             INSERT INTO tools (id, name, type, is_enabled, created_at, updated_at) VALUES \
                 ('t2', 'beta', 'mcp', 1, '', ''), ('t1', 'Alpha', 'mcp', 1, '', ''), \
                 ('t3', 'off', 'mcp', 0, '', '');",
        )
        .execute(db.pool.as_ref())
        .await
        .unwrap();
        db.set_assistant_skill_ids("a", &["s2".into(), "s1".into()])
            .await
            .unwrap();
        assert_eq!(db.assistant_skill_ids("a").await.unwrap(), ["s2", "s1"]);
        db.delete_skill_row("s2").await.unwrap();
        assert_eq!(db.assistant_skill_ids("a").await.unwrap(), ["s1"]);
        db.set_assistant_skill_ids("a", &[]).await.unwrap();
        assert!(db.assistant_skill_ids("a").await.unwrap().is_empty());

        let (tools, skills) = db.global_selection_ids().await.unwrap();
        let servers: Vec<&String> = tools
            .iter()
            .filter(|id| !crate::store::tools::is_builtin_tool_id(id))
            .collect();
        assert_eq!(servers, ["t1", "t2"], "enabled, by name");
        let builtins = crate::store::tools::BUILTIN_TOOLS.len();
        assert_eq!(tools.len(), 2 + builtins, "the enabled builtins follow");
        assert!(
            tools[2..]
                .iter()
                .all(|id| crate::store::tools::is_builtin_tool_id(id))
        );
        assert_eq!(skills, ["s1"]);
    }
}
