//! `tools` as the mobile apps keep MCP servers: the raw row (config JSON
//! and the sealed token as text), a whole-row save, the enabled switch, and
//! a delete that wipes the row and its assistant links in one transaction.

use anyhow::Result;
use chrono::Utc;
use sqlx::FromRow;

use super::Database;

/// One `tools` row, column for column.
#[derive(Debug, Clone, Default, PartialEq, Eq, FromRow)]
pub struct ToolRow {
    pub id: String,
    pub name: String,
    #[sqlx(rename = "type")]
    pub tool_type: String,
    pub endpoint: Option<String>,
    /// JSON object: transport settings, `oauth_metadata`, ...
    pub config: Option<String>,
    pub description: Option<String>,
    pub is_enabled: Option<bool>,
    /// The token sealed under the device master key.
    pub auth_token: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

const COLUMNS: &str =
    "id, name, type, endpoint, config, description, is_enabled, auth_token, created_at, updated_at";

impl Database {
    /// Live MCP servers, by name.
    pub async fn mcp_tool_rows(&self) -> Result<Vec<ToolRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM tools WHERE type = 'mcp' AND deleted_at IS NULL \
             ORDER BY name COLLATE NOCASE, id"
        ))
        .fetch_all(self.pool.as_ref())
        .await?)
    }

    /// A live tool row of any type.
    pub async fn tool_row(&self, id: &str) -> Result<Option<ToolRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM tools WHERE id = ? AND deleted_at IS NULL"
        ))
        .bind(id)
        .fetch_optional(self.pool.as_ref())
        .await?)
    }

    /// Live tool rows among `ids`, in `ids` order.
    pub async fn tool_rows(&self, ids: &[String]) -> Result<Vec<ToolRow>> {
        let mut rows = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(row) = self.tool_row(id).await? {
                rows.push(row);
            }
        }
        Ok(rows)
    }

    /// Insert or update an MCP server row by id; a tombstoned one comes
    /// back. The row keeps its creation time.
    pub async fn put_mcp_tool_row(&self, row: &ToolRow) -> Result<()> {
        sqlx::query(
            "INSERT INTO tools (id, name, type, endpoint, config, description, is_enabled, \
                 auth_token, created_at, updated_at) \
             VALUES (?, ?, 'mcp', ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET \
                 name = excluded.name, type = 'mcp', endpoint = excluded.endpoint, \
                 config = excluded.config, description = excluded.description, \
                 is_enabled = excluded.is_enabled, auth_token = excluded.auth_token, \
                 updated_at = excluded.updated_at, deleted_at = NULL",
        )
        .bind(&row.id)
        .bind(&row.name)
        .bind(&row.endpoint)
        .bind(&row.config)
        .bind(&row.description)
        .bind(row.is_enabled)
        .bind(&row.auth_token)
        .bind(&row.created_at)
        .bind(&row.updated_at)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Turn a live tool on or off.
    pub async fn set_tool_row_enabled(&self, id: &str, enabled: bool) -> Result<()> {
        sqlx::query(
            "UPDATE tools SET is_enabled = ?, updated_at = ? WHERE id = ? AND deleted_at IS NULL",
        )
        .bind(enabled)
        .bind(Utc::now().to_rfc3339())
        .bind(id)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Tombstone a tool with the payload wipe, and its assistant links.
    pub async fn delete_tool_row(&self, id: &str) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut tx = self.pool.begin().await?;
        sqlx::query(
            "UPDATE assistant_tools SET deleted_at = ?, updated_at = ? \
             WHERE tool_id = ? AND deleted_at IS NULL",
        )
        .bind(&now)
        .bind(&now)
        .bind(id)
        .execute(&mut *tx)
        .await?;
        sqlx::query(&crate::store::soft_delete::tombstone_update(
            "tools",
            "id = ?2 AND deleted_at IS NULL",
        ))
        .bind(&now)
        .bind(id)
        .execute(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server(id: &str, name: &str) -> ToolRow {
        ToolRow {
            id: id.into(),
            name: name.into(),
            tool_type: "mcp".into(),
            endpoint: Some("https://mcp.test/mcp".into()),
            config: Some(r#"{"transport":"http"}"#.into()),
            description: None,
            is_enabled: Some(true),
            auth_token: Some("sealed".into()),
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
        }
    }

    #[tokio::test]
    async fn servers_save_list_switch_and_delete() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        db.put_mcp_tool_row(&server("s2", "beta")).await.unwrap();
        db.put_mcp_tool_row(&server("s1", "Alpha")).await.unwrap();
        let names: Vec<_> = db
            .mcp_tool_rows()
            .await
            .unwrap()
            .into_iter()
            .map(|r| r.name)
            .collect();
        assert_eq!(
            names,
            ["Alpha", "beta"],
            "by name, ignoring case; builtins left out"
        );

        let mut renamed = server("s1", "Alpha 2");
        renamed.created_at = "2027-01-01T00:00:00Z".into();
        db.put_mcp_tool_row(&renamed).await.unwrap();
        let row = db.tool_row("s1").await.unwrap().unwrap();
        assert_eq!(row.name, "Alpha 2");
        assert_eq!(
            row.created_at, "2026-01-01T00:00:00Z",
            "keeps its creation time"
        );

        db.set_tool_row_enabled("s1", false).await.unwrap();
        assert_eq!(
            db.tool_row("s1").await.unwrap().unwrap().is_enabled,
            Some(false)
        );
        assert_eq!(
            db.tool_rows(&["s2".into(), "nope".into(), "s1".into()])
                .await
                .unwrap()
                .into_iter()
                .map(|r| r.id)
                .collect::<Vec<_>>(),
            ["s2", "s1"]
        );

        db.delete_tool_row("s1").await.unwrap();
        assert!(db.tool_row("s1").await.unwrap().is_none());
        let wiped: Option<String> =
            sqlx::query_scalar("SELECT auth_token FROM tools WHERE id = 's1'")
                .fetch_one(db.pool())
                .await
                .unwrap();
        assert_eq!(wiped, None, "the token goes with the delete");
        db.put_mcp_tool_row(&server("s1", "Back")).await.unwrap();
        assert_eq!(db.tool_row("s1").await.unwrap().unwrap().name, "Back");
    }

    #[tokio::test]
    async fn a_tombstoned_setting_reads_as_absent() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        db.set_setting("theme", "dark").await.unwrap();
        sqlx::query("UPDATE settings SET deleted_at = 'x' WHERE key = 'theme'")
            .execute(db.pool())
            .await
            .unwrap();
        assert_eq!(db.get_setting("theme").await.unwrap(), None);
        db.set_setting("theme", "light").await.unwrap();
        assert_eq!(
            db.get_setting("theme").await.unwrap().as_deref(),
            Some("light")
        );
    }
}
