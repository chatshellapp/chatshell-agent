//! `assistants` and their tool and skill links as the mobile apps keep
//! them: raw rows, a save that writes the row and replaces its links in one
//! transaction (seeding the builtin tool rows it binds), the payload-wiping
//! delete, and the lookups the editor and contact pages need.

use std::collections::HashSet;

use anyhow::Result;
use chrono::Utc;
use sqlx::{FromRow, Sqlite, Transaction};
use uuid::Uuid;

use super::Database;
use super::soft_delete::tombstone_update;
use super::tools::{BUILTIN_TOOLS, TOOL_TYPE_BUILTIN};

/// One `assistants` row, column for column.
#[derive(Debug, Clone, Default, PartialEq, Eq, FromRow)]
pub struct AssistantRow {
    pub id: String,
    pub name: String,
    pub role: Option<String>,
    pub description: Option<String>,
    pub system_prompt: String,
    pub user_prompt: Option<String>,
    pub model_id: String,
    pub model_parameter_preset_id: Option<String>,
    pub avatar_type: Option<String>,
    pub avatar_bg: Option<String>,
    pub avatar_text: Option<String>,
    pub avatar_image_path: Option<String>,
    pub avatar_image_url: Option<String>,
    pub group_name: Option<String>,
    /// NULL on wiped tombstones.
    pub is_starred: Option<bool>,
    pub created_at: String,
    pub updated_at: String,
}

const COLUMNS: &str = "id, name, role, description, system_prompt, user_prompt, model_id, \
     model_parameter_preset_id, avatar_type, avatar_bg, avatar_text, avatar_image_path, \
     avatar_image_url, group_name, is_starred, created_at, updated_at";

/// The link tables an assistant owns: table and the linked id's column.
const LINKS: [(&str, &str); 2] = [
    ("assistant_tools", "tool_id"),
    ("assistant_skills", "skill_id"),
];

impl Database {
    /// Live assistants: starred first, then by group (ungrouped last) and name.
    pub async fn assistant_rows(&self) -> Result<Vec<AssistantRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM assistants WHERE deleted_at IS NULL \
             ORDER BY ifnull(is_starred, 0) DESC, group_name IS NULL, group_name, name, id"
        ))
        .fetch_all(self.pool.as_ref())
        .await?)
    }

    pub async fn assistant_row(&self, id: &str) -> Result<Option<AssistantRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM assistants WHERE id = ? AND deleted_at IS NULL"
        ))
        .bind(id)
        .fetch_optional(self.pool.as_ref())
        .await?)
    }

    /// Write an assistant (by id; a tombstone comes back, an existing row
    /// keeps its creation time, an empty one on a new row means now) and
    /// make `tool_ids` and `skill_ids` its live links, in that order. A kept
    /// pair revives its old link row. Builtin tools being bound get their
    /// row seeded on a device that has none. One transaction.
    pub async fn save_assistant_row(
        &self,
        row: &AssistantRow,
        tool_ids: &[String],
        skill_ids: &[String],
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let created_at = if row.created_at.is_empty() {
            now.clone()
        } else {
            row.created_at.clone()
        };
        let mut tx = self.pool.begin().await?;
        sqlx::query(
            "INSERT INTO assistants (id, name, role, description, system_prompt, user_prompt, \
                 model_id, model_parameter_preset_id, avatar_type, avatar_bg, avatar_text, \
                 avatar_image_path, avatar_image_url, group_name, is_starred, created_at, updated_at) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET \
                 name = excluded.name, role = excluded.role, description = excluded.description, \
                 system_prompt = excluded.system_prompt, user_prompt = excluded.user_prompt, \
                 model_id = excluded.model_id, \
                 model_parameter_preset_id = excluded.model_parameter_preset_id, \
                 avatar_type = excluded.avatar_type, avatar_bg = excluded.avatar_bg, \
                 avatar_text = excluded.avatar_text, avatar_image_path = excluded.avatar_image_path, \
                 avatar_image_url = excluded.avatar_image_url, group_name = excluded.group_name, \
                 is_starred = excluded.is_starred, updated_at = excluded.updated_at, \
                 deleted_at = NULL",
        )
        .bind(&row.id)
        .bind(&row.name)
        .bind(&row.role)
        .bind(&row.description)
        .bind(&row.system_prompt)
        .bind(&row.user_prompt)
        .bind(&row.model_id)
        .bind(&row.model_parameter_preset_id)
        .bind(&row.avatar_type)
        .bind(&row.avatar_bg)
        .bind(&row.avatar_text)
        .bind(&row.avatar_image_path)
        .bind(&row.avatar_image_url)
        .bind(&row.group_name)
        .bind(row.is_starred)
        .bind(&created_at)
        .bind(&row.updated_at)
        .execute(&mut *tx)
        .await?;
        seed_builtin_tools(&mut tx, tool_ids, &now).await?;
        replace_links(&mut tx, LINKS[0], &row.id, tool_ids, &now).await?;
        replace_links(&mut tx, LINKS[1], &row.id, skill_ids, &now).await?;
        tx.commit().await?;
        Ok(())
    }

    /// Make `tool_ids` an assistant's live tool links, in order.
    pub async fn set_assistant_tool_ids(
        &self,
        assistant_id: &str,
        tool_ids: &[String],
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut tx = self.pool.begin().await?;
        seed_builtin_tools(&mut tx, tool_ids, &now).await?;
        replace_links(&mut tx, LINKS[0], assistant_id, tool_ids, &now).await?;
        tx.commit().await?;
        Ok(())
    }

    /// Tombstone an assistant with the payload wipe, and its links.
    /// Conversations with it keep their history.
    pub async fn delete_assistant_row(&self, id: &str) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut tx = self.pool.begin().await?;
        sqlx::query(&tombstone_update(
            "assistants",
            "id = ?2 AND deleted_at IS NULL",
        ))
        .bind(&now)
        .bind(id)
        .execute(&mut *tx)
        .await?;
        for (table, _) in LINKS {
            clear_links(&mut tx, table, id, &now).await?;
        }
        tx.commit().await?;
        Ok(())
    }

    pub async fn set_assistant_starred(&self, id: &str, starred: bool) -> Result<()> {
        sqlx::query(
            "UPDATE assistants SET is_starred = ?, updated_at = ? WHERE id = ? AND deleted_at IS NULL",
        )
        .bind(starred)
        .bind(Utc::now().to_rfc3339())
        .bind(id)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Live tools linked to an assistant, in link order.
    pub async fn assistant_tool_ids(&self, assistant_id: &str) -> Result<Vec<String>> {
        self.linked_ids(assistant_id, "assistant_tools", "tool_id", "tools")
            .await
    }

    /// Live skills linked to an assistant, in link order.
    pub async fn assistant_skill_ids(&self, assistant_id: &str) -> Result<Vec<String>> {
        self.linked_ids(assistant_id, "assistant_skills", "skill_id", "skills")
            .await
    }

    async fn linked_ids(
        &self,
        assistant_id: &str,
        table: &str,
        column: &str,
        target: &str,
    ) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(&format!(
            "SELECT t.id FROM {table} AS l JOIN {target} AS t ON t.id = l.{column} \
             WHERE l.assistant_id = ? AND l.deleted_at IS NULL AND t.deleted_at IS NULL \
             ORDER BY l.created_at, l.id"
        ))
        .bind(assistant_id)
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok(rows.into_iter().map(|(id,)| id).collect())
    }

    /// Live conversations an assistant takes part in, most recently updated first.
    pub async fn conversations_with_assistant(&self, assistant_id: &str) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT c.id FROM conversations AS c \
             WHERE c.deleted_at IS NULL AND EXISTS ( \
                 SELECT 1 FROM conversation_participants AS p \
                 WHERE p.conversation_id = c.id AND p.deleted_at IS NULL \
                   AND p.participant_type = 'assistant' AND p.participant_id = ?) \
             ORDER BY c.updated_at DESC, c.id",
        )
        .bind(assistant_id)
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok(rows.into_iter().map(|(id,)| id).collect())
    }

    /// Group names live assistants use, ignoring case for the order.
    pub async fn assistant_group_names(&self) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT DISTINCT group_name FROM assistants \
             WHERE deleted_at IS NULL AND group_name IS NOT NULL AND group_name <> '' \
             ORDER BY group_name COLLATE NOCASE",
        )
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok(rows.into_iter().map(|(name,)| name).collect())
    }
}

/// Seed (or revive) the rows of builtin tools among `tool_ids`; a live row
/// is left as it is.
async fn seed_builtin_tools(
    tx: &mut Transaction<'static, Sqlite>,
    tool_ids: &[String],
    now: &str,
) -> Result<()> {
    for &(id, name, description) in BUILTIN_TOOLS {
        if !tool_ids.iter().any(|t| t == id) {
            continue;
        }
        sqlx::query(
            "INSERT INTO tools (id, name, type, endpoint, config, description, is_enabled, \
                 created_at, updated_at) \
             VALUES (?, ?, ?, NULL, NULL, ?, 1, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET name = excluded.name, type = excluded.type, \
                 description = excluded.description, is_enabled = 1, \
                 updated_at = excluded.updated_at, deleted_at = NULL \
             WHERE tools.deleted_at IS NOT NULL",
        )
        .bind(id)
        .bind(name)
        .bind(TOOL_TYPE_BUILTIN)
        .bind(description)
        .bind(now)
        .bind(now)
        .execute(&mut **tx)
        .await?;
    }
    Ok(())
}

async fn clear_links(
    tx: &mut Transaction<'static, Sqlite>,
    table: &str,
    assistant_id: &str,
    now: &str,
) -> Result<()> {
    sqlx::query(&format!(
        "UPDATE {table} SET deleted_at = ?, updated_at = ? \
         WHERE assistant_id = ? AND deleted_at IS NULL"
    ))
    .bind(now)
    .bind(now)
    .bind(assistant_id)
    .execute(&mut **tx)
    .await?;
    Ok(())
}

/// Tombstone an assistant's live links in `table`, then link `ids` in
/// order; a pair that had a row (live or not) revives it.
pub(crate) async fn replace_links(
    tx: &mut Transaction<'static, Sqlite>,
    (table, column): (&str, &str),
    assistant_id: &str,
    ids: &[String],
    now: &str,
) -> Result<()> {
    clear_links(tx, table, assistant_id, now).await?;
    let mut seen = HashSet::new();
    for id in ids.iter().filter(|id| seen.insert(id.as_str())) {
        sqlx::query(&format!(
            "INSERT INTO {table} (id, assistant_id, {column}, created_at, updated_at) \
             VALUES (?, ?, ?, ?, ?) \
             ON CONFLICT(assistant_id, {column}) DO UPDATE SET deleted_at = NULL, \
                 created_at = excluded.created_at, updated_at = excluded.updated_at"
        ))
        .bind(Uuid::now_v7().to_string())
        .bind(assistant_id)
        .bind(id)
        .bind(now)
        .bind(now)
        .execute(&mut **tx)
        .await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn db() -> (Database, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        sqlx::raw_sql(
            "INSERT INTO providers (id, name, provider_type, created_at, updated_at) \
                 VALUES ('pv', 'P', 'openai', '', ''); \
             INSERT INTO models (id, name, provider_id, model_id, created_at, updated_at) \
                 VALUES ('m', 'm', 'pv', 'm', '', ''); \
             INSERT INTO tools (id, name, type, created_at, updated_at) \
                 VALUES ('mcp-1', 'Server', 'mcp', '', ''); \
             INSERT INTO skills (id, name, source, path, created_at, updated_at) \
                 VALUES ('s1', 'pdf', 'user', 'pdf', '', ''), ('s2', 'docx', 'user', 'docx', '', '');",
        )
        .execute(db.pool.as_ref())
        .await
        .unwrap();
        (db, dir)
    }

    fn assistant(id: &str, name: &str, group: Option<&str>) -> AssistantRow {
        AssistantRow {
            id: id.into(),
            name: name.into(),
            system_prompt: "be kind".into(),
            model_id: "m".into(),
            avatar_type: Some("text".into()),
            group_name: group.map(Into::into),
            is_starred: Some(false),
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
            ..Default::default()
        }
    }

    fn ids(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[tokio::test]
    async fn save_links_tools_and_skills_and_seeds_builtins() {
        let (db, _dir) = db().await;
        // A fresh store seeds every builtin; drop one to stand for a device
        // that never ran desktop.
        sqlx::query("DELETE FROM tools WHERE id = 'builtin-web-fetch'")
            .execute(db.pool.as_ref())
            .await
            .unwrap();
        db.save_assistant_row(
            &assistant("a", "Amy", None),
            &ids(&["builtin-web-fetch", "mcp-1", "mcp-1"]),
            &ids(&["s2", "s1"]),
        )
        .await
        .unwrap();
        assert_eq!(
            db.assistant_tool_ids("a").await.unwrap(),
            ["builtin-web-fetch", "mcp-1"]
        );
        assert_eq!(db.assistant_skill_ids("a").await.unwrap(), ["s2", "s1"]);
        assert!(
            db.tool_row("builtin-web-fetch").await.unwrap().is_some(),
            "seeded"
        );

        let link_id = |db: &Database| {
            let pool = db.pool.clone();
            async move {
                sqlx::query_scalar::<_, String>(
                    "SELECT id FROM assistant_tools WHERE assistant_id = 'a' AND tool_id = 'mcp-1'",
                )
                .fetch_one(pool.as_ref())
                .await
                .unwrap()
            }
        };
        let before = link_id(&db).await;
        db.set_assistant_tool_ids("a", &ids(&["builtin-web-fetch"]))
            .await
            .unwrap();
        assert_eq!(
            db.assistant_tool_ids("a").await.unwrap(),
            ["builtin-web-fetch"]
        );
        db.set_assistant_tool_ids("a", &ids(&["mcp-1"]))
            .await
            .unwrap();
        assert_eq!(db.assistant_tool_ids("a").await.unwrap(), ["mcp-1"]);
        assert_eq!(
            link_id(&db).await,
            before,
            "a re-linked pair revives its row"
        );
    }

    #[tokio::test]
    async fn list_order_groups_star_and_delete() {
        let (db, _dir) = db().await;
        db.save_assistant_row(&assistant("1", "b", None), &[], &[])
            .await
            .unwrap();
        db.save_assistant_row(&assistant("2", "a", Some("Work")), &[], &[])
            .await
            .unwrap();
        db.save_assistant_row(&assistant("3", "c", Some("art")), &[], &[])
            .await
            .unwrap();
        db.set_assistant_starred("1", true).await.unwrap();
        let names: Vec<_> = db
            .assistant_rows()
            .await
            .unwrap()
            .into_iter()
            .map(|a| a.name)
            .collect();
        assert_eq!(
            names,
            ["b", "a", "c"],
            "starred, then grouped (binary order), then name"
        );
        assert_eq!(db.assistant_group_names().await.unwrap(), ["art", "Work"]);

        db.save_assistant_row(
            &assistant("2", "a", Some("Work")),
            &ids(&["mcp-1"]),
            &ids(&["s1"]),
        )
        .await
        .unwrap();
        db.delete_assistant_row("2").await.unwrap();
        assert!(db.assistant_row("2").await.unwrap().is_none());
        assert!(db.assistant_tool_ids("2").await.unwrap().is_empty());
        assert!(db.assistant_skill_ids("2").await.unwrap().is_empty());

        let mut again = assistant("2", "a2", None);
        again.created_at = "2030-01-01T00:00:00Z".into();
        db.save_assistant_row(&again, &[], &[]).await.unwrap();
        let row = db.assistant_row("2").await.unwrap().unwrap();
        assert_eq!(row.name, "a2", "saving revives the tombstone");
        assert_eq!(
            row.created_at, "2026-01-01T00:00:00Z",
            "keeps its creation time"
        );
    }

    #[tokio::test]
    async fn conversations_with_an_assistant_newest_first() {
        let (db, _dir) = db().await;
        db.save_assistant_row(&assistant("a", "Amy", None), &[], &[])
            .await
            .unwrap();
        sqlx::raw_sql(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES \
                 ('c1', 'x', '', '2026-01-01'), ('c2', 'y', '', '2026-01-02'); \
             INSERT INTO conversation_participants (id, conversation_id, participant_type, \
                 participant_id, joined_at, updated_at) VALUES \
                 ('p1', 'c1', 'assistant', 'a', '', ''), ('p2', 'c2', 'assistant', 'a', '', '');",
        )
        .execute(db.pool.as_ref())
        .await
        .unwrap();
        assert_eq!(
            db.conversations_with_assistant("a").await.unwrap(),
            ["c2", "c1"]
        );
    }
}
