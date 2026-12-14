//! `providers` and `models` as the mobile apps keep them: raw rows (the API
//! key is sealed by the host under the synced master key and stored as
//! text), whole-row saves, the provider delete that tombstones its models,
//! and the model-list reconciliation of the provider editor.

use std::collections::{HashMap, HashSet};

use anyhow::Result;
use chrono::Utc;
use sqlx::FromRow;
use uuid::Uuid;

use super::Database;
use super::soft_delete::tombstone_update;

/// One `providers` row, column for column.
#[derive(Debug, Clone, Default, PartialEq, Eq, FromRow)]
pub struct ProviderRow {
    pub id: String,
    pub name: String,
    pub provider_type: String,
    /// The key sealed under the synced master key.
    pub api_key: Option<String>,
    pub base_url: Option<String>,
    pub api_style: Option<String>,
    pub description: Option<String>,
    /// NULL on wiped tombstones.
    pub is_enabled: Option<bool>,
    pub created_at: String,
    pub updated_at: String,
}

/// One `models` row, column for column.
#[derive(Debug, Clone, Default, PartialEq, Eq, FromRow)]
pub struct ModelRow {
    pub id: String,
    pub name: String,
    pub provider_id: String,
    pub model_id: String,
    pub description: Option<String>,
    /// NULL on wiped tombstones.
    pub is_starred: Option<bool>,
    pub is_deleted: Option<bool>,
    pub created_at: String,
    pub updated_at: String,
    pub deleted_at: Option<String>,
}

const PROVIDER_COLUMNS: &str = "id, name, provider_type, api_key, base_url, api_style, \
     description, is_enabled, created_at, updated_at";

const MODEL_COLUMNS: &str = "id, name, provider_id, model_id, description, is_starred, \
     is_deleted, created_at, updated_at, deleted_at";

/// Models tombstone: the row keeps `name` and `model_id`, so conversations
/// that reference a deleted model still show it.
fn model_tombstone(where_clause: &str) -> String {
    tombstone_update("models", where_clause)
}

impl Database {
    /// Live providers, oldest first.
    pub async fn provider_rows(&self) -> Result<Vec<ProviderRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {PROVIDER_COLUMNS} FROM providers WHERE deleted_at IS NULL \
             ORDER BY created_at, id"
        ))
        .fetch_all(self.pool.as_ref())
        .await?)
    }

    pub async fn provider_row(&self, id: &str) -> Result<Option<ProviderRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {PROVIDER_COLUMNS} FROM providers WHERE id = ? AND deleted_at IS NULL"
        ))
        .bind(id)
        .fetch_optional(self.pool.as_ref())
        .await?)
    }

    /// The oldest live provider of a type (built-in types have one row).
    pub async fn provider_row_by_type(&self, provider_type: &str) -> Result<Option<ProviderRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {PROVIDER_COLUMNS} FROM providers \
             WHERE provider_type = ? AND deleted_at IS NULL ORDER BY created_at, id LIMIT 1"
        ))
        .bind(provider_type)
        .fetch_optional(self.pool.as_ref())
        .await?)
    }

    /// Insert or replace a provider; an existing row keeps its creation
    /// time, and a tombstone with this id comes back to life.
    pub async fn put_provider_row(&self, row: &ProviderRow) -> Result<()> {
        sqlx::query(
            "INSERT INTO providers (id, name, provider_type, api_key, base_url, api_style, \
                 description, is_enabled, created_at, updated_at) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET \
                 name = excluded.name, provider_type = excluded.provider_type, \
                 api_key = excluded.api_key, base_url = excluded.base_url, \
                 api_style = excluded.api_style, description = excluded.description, \
                 is_enabled = excluded.is_enabled, updated_at = excluded.updated_at, \
                 deleted_at = NULL",
        )
        .bind(&row.id)
        .bind(&row.name)
        .bind(&row.provider_type)
        .bind(&row.api_key)
        .bind(&row.base_url)
        .bind(&row.api_style)
        .bind(&row.description)
        .bind(row.is_enabled)
        .bind(&row.created_at)
        .bind(&row.updated_at)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Tombstone a provider with the payload wipe, and its models with
    /// theirs (an UPDATE never fires the foreign key's cascade).
    pub async fn delete_provider_row(&self, id: &str) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut tx = self.pool.begin().await?;
        sqlx::query(&tombstone_update(
            "providers",
            "id = ?2 AND deleted_at IS NULL",
        ))
        .bind(&now)
        .bind(id)
        .execute(&mut *tx)
        .await?;
        sqlx::query(&model_tombstone("provider_id = ?2 AND deleted_at IS NULL"))
            .bind(&now)
            .bind(id)
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        Ok(())
    }

    /// Every model row; `include_deleted` adds tombstones (for showing the
    /// names of models old conversations used).
    pub async fn model_rows(&self, include_deleted: bool) -> Result<Vec<ModelRow>> {
        let filter = if include_deleted {
            ""
        } else {
            "WHERE deleted_at IS NULL "
        };
        Ok(sqlx::query_as(&format!(
            "SELECT {MODEL_COLUMNS} FROM models {filter}ORDER BY created_at, id"
        ))
        .fetch_all(self.pool.as_ref())
        .await?)
    }

    /// A model row by id, live or not.
    pub async fn model_row(&self, id: &str) -> Result<Option<ModelRow>> {
        Ok(
            sqlx::query_as(&format!("SELECT {MODEL_COLUMNS} FROM models WHERE id = ?"))
                .bind(id)
                .fetch_optional(self.pool.as_ref())
                .await?,
        )
    }

    /// A provider's live models, starred first then by name, one per
    /// `model_id` (older databases may hold duplicates).
    pub async fn provider_model_rows(&self, provider_id: &str) -> Result<Vec<ModelRow>> {
        let rows: Vec<ModelRow> = sqlx::query_as(&format!(
            "SELECT {MODEL_COLUMNS} FROM models \
             WHERE provider_id = ? AND deleted_at IS NULL \
             ORDER BY ifnull(is_starred, 0) DESC, name, created_at, id"
        ))
        .bind(provider_id)
        .fetch_all(self.pool.as_ref())
        .await?;
        let mut seen = HashSet::new();
        Ok(rows
            .into_iter()
            .filter(|r| seen.insert(r.model_id.clone()))
            .collect())
    }

    /// Live model count per provider, counting a duplicated `model_id` once.
    pub async fn model_counts(&self) -> Result<HashMap<String, i64>> {
        let rows: Vec<(String, i64)> = sqlx::query_as(
            "SELECT provider_id, COUNT(DISTINCT model_id) FROM models \
             WHERE deleted_at IS NULL GROUP BY provider_id",
        )
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok(rows.into_iter().collect())
    }

    /// Insert or replace a model row as given.
    pub async fn put_model_row(&self, row: &ModelRow) -> Result<()> {
        sqlx::query(
            "INSERT INTO models (id, name, provider_id, model_id, description, is_starred, \
                 is_deleted, created_at, updated_at, deleted_at) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET \
                 name = excluded.name, provider_id = excluded.provider_id, \
                 model_id = excluded.model_id, description = excluded.description, \
                 is_starred = excluded.is_starred, is_deleted = excluded.is_deleted, \
                 updated_at = excluded.updated_at, deleted_at = excluded.deleted_at",
        )
        .bind(&row.id)
        .bind(&row.name)
        .bind(&row.provider_id)
        .bind(&row.model_id)
        .bind(&row.description)
        .bind(row.is_starred)
        .bind(row.is_deleted)
        .bind(&row.created_at)
        .bind(&row.updated_at)
        .bind(&row.deleted_at)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Star or unstar a live model.
    pub async fn set_model_starred(&self, id: &str, starred: bool) -> Result<()> {
        sqlx::query(
            "UPDATE models SET is_starred = ?, updated_at = ? WHERE id = ? AND deleted_at IS NULL",
        )
        .bind(starred)
        .bind(Utc::now().to_rfc3339())
        .bind(id)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Reconcile a provider's live models to exactly `model_ids`. Rows that
    /// fall out (or duplicate a kept `model_id`) become tombstones, never
    /// hard deletes, which a peer's next snapshot would undo. A re-added
    /// model revives its newest tombstone, so conversations that reference
    /// that row reattach; anything else gets a new row.
    pub async fn sync_provider_models(
        &self,
        provider_id: &str,
        model_ids: &[String],
    ) -> Result<()> {
        let mut seen = HashSet::new();
        let wanted: Vec<&String> = model_ids.iter().filter(|m| seen.insert(*m)).collect();
        let now = Utc::now().to_rfc3339();
        // It reads before it writes: take the write lock first, so a
        // concurrent writer makes it wait (busy timeout) instead of failing
        // the upgrade with SQLITE_BUSY.
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;

        let live: Vec<ModelRow> = sqlx::query_as(&format!(
            "SELECT {MODEL_COLUMNS} FROM models WHERE provider_id = ? AND deleted_at IS NULL \
             ORDER BY created_at, id"
        ))
        .bind(provider_id)
        .fetch_all(&mut *tx)
        .await?;
        let mut kept = HashSet::new();
        for row in live {
            if !seen.contains(&row.model_id) || !kept.insert(row.model_id.clone()) {
                sqlx::query(&model_tombstone("id = ?2 AND deleted_at IS NULL"))
                    .bind(&now)
                    .bind(&row.id)
                    .execute(&mut *tx)
                    .await?;
                continue;
            }
            sqlx::query(
                "UPDATE models SET name = model_id, is_deleted = 0, updated_at = ? WHERE id = ?",
            )
            .bind(&now)
            .bind(&row.id)
            .execute(&mut *tx)
            .await?;
        }

        let tombstones: Vec<ModelRow> = sqlx::query_as(&format!(
            "SELECT {MODEL_COLUMNS} FROM models WHERE provider_id = ? AND deleted_at IS NOT NULL \
             ORDER BY updated_at DESC, id"
        ))
        .bind(provider_id)
        .fetch_all(&mut *tx)
        .await?;
        let mut newest: HashMap<String, String> = HashMap::new();
        for row in tombstones {
            newest.entry(row.model_id).or_insert(row.id);
        }

        for model_id in wanted {
            if kept.contains(model_id) {
                continue;
            }
            if let Some(id) = newest.get(model_id) {
                sqlx::query(
                    "UPDATE models SET name = ?, is_starred = 0, is_deleted = 0, \
                         deleted_at = NULL, updated_at = ? WHERE id = ?",
                )
                .bind(model_id)
                .bind(&now)
                .bind(id)
                .execute(&mut *tx)
                .await?;
            } else {
                sqlx::query(
                    "INSERT INTO models (id, name, provider_id, model_id, is_starred, is_deleted, \
                         created_at, updated_at) VALUES (?, ?, ?, ?, 0, 0, ?, ?)",
                )
                .bind(Uuid::now_v7().to_string())
                .bind(model_id)
                .bind(provider_id)
                .bind(model_id)
                .bind(&now)
                .bind(&now)
                .execute(&mut *tx)
                .await?;
            }
        }
        tx.commit().await?;
        Ok(())
    }

    /// Live conversations a model takes part in, most recently updated first.
    pub async fn conversations_with_model(&self, model_id: &str) -> Result<Vec<String>> {
        let rows: Vec<(String,)> = sqlx::query_as(
            "SELECT c.id FROM conversations AS c \
             WHERE c.deleted_at IS NULL AND EXISTS ( \
                 SELECT 1 FROM conversation_participants AS p \
                 WHERE p.conversation_id = c.id AND p.deleted_at IS NULL \
                   AND p.participant_type = 'model' AND p.participant_id = ?) \
             ORDER BY c.updated_at DESC, c.id",
        )
        .bind(model_id)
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

    fn provider(id: &str, provider_type: &str, created_at: &str) -> ProviderRow {
        ProviderRow {
            id: id.into(),
            name: id.into(),
            provider_type: provider_type.into(),
            api_key: Some("sealed".into()),
            base_url: Some("https://api.test".into()),
            is_enabled: Some(true),
            created_at: created_at.into(),
            updated_at: created_at.into(),
            ..Default::default()
        }
    }

    fn ids(rows: &[ModelRow]) -> Vec<&str> {
        rows.iter().map(|r| r.model_id.as_str()).collect()
    }

    #[tokio::test]
    async fn providers_save_list_find_and_revive() {
        let (db, _dir) = db().await;
        db.put_provider_row(&provider("p2", "custom_openai", "2026-01-02T00:00:00Z"))
            .await
            .unwrap();
        db.put_provider_row(&provider("p1", "openai", "2026-01-01T00:00:00Z"))
            .await
            .unwrap();
        let all: Vec<_> = db
            .provider_rows()
            .await
            .unwrap()
            .into_iter()
            .map(|p| p.id)
            .collect();
        assert_eq!(all, ["p1", "p2"], "oldest first");
        assert_eq!(
            db.provider_row_by_type("custom_openai")
                .await
                .unwrap()
                .unwrap()
                .id,
            "p2"
        );

        let mut edited = provider("p1", "openai", "2030-01-01T00:00:00Z");
        edited.api_key = None;
        db.put_provider_row(&edited).await.unwrap();
        let row = db.provider_row("p1").await.unwrap().unwrap();
        assert_eq!(row.api_key, None);
        assert_eq!(
            row.created_at, "2026-01-01T00:00:00Z",
            "keeps its creation time"
        );

        db.delete_provider_row("p1").await.unwrap();
        assert!(db.provider_row("p1").await.unwrap().is_none());
        db.put_provider_row(&provider("p1", "openai", "2026-01-01T00:00:00Z"))
            .await
            .unwrap();
        assert!(
            db.provider_row("p1").await.unwrap().is_some(),
            "saving revives the id"
        );
    }

    #[tokio::test]
    async fn sync_tombstones_revives_and_inserts() {
        let (db, _dir) = db().await;
        db.put_provider_row(&provider("p", "openai", "2026-01-01T00:00:00Z"))
            .await
            .unwrap();
        let wanted = |ids: &[&str]| ids.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        db.sync_provider_models("p", &wanted(&["b", "a", "a"]))
            .await
            .unwrap();
        let first = db.provider_model_rows("p").await.unwrap();
        assert_eq!(ids(&first), ["a", "b"]);
        let a_id = first.iter().find(|r| r.model_id == "a").unwrap().id.clone();

        db.set_model_starred(&first[1].id, true).await.unwrap();
        assert_eq!(
            ids(&db.provider_model_rows("p").await.unwrap()),
            ["b", "a"],
            "starred first"
        );

        db.sync_provider_models("p", &wanted(&["b"])).await.unwrap();
        assert_eq!(ids(&db.provider_model_rows("p").await.unwrap()), ["b"]);
        let gone = db.model_row(&a_id).await.unwrap().unwrap();
        assert!(gone.deleted_at.is_some());
        assert_eq!(gone.model_id, "a", "the tombstone keeps its identity");
        assert_eq!(db.model_rows(false).await.unwrap().len(), 1);
        assert_eq!(db.model_rows(true).await.unwrap().len(), 2);

        db.sync_provider_models("p", &wanted(&["b", "a", "c"]))
            .await
            .unwrap();
        let after = db.provider_model_rows("p").await.unwrap();
        assert_eq!(after.len(), 3);
        let a = after.iter().find(|r| r.model_id == "a").unwrap();
        assert_eq!(a.id, a_id, "a re-added model revives its row");
        assert_eq!(a.is_starred, Some(false));
        assert_eq!(db.model_counts().await.unwrap().get("p"), Some(&3));
    }

    #[tokio::test]
    async fn sync_tombstones_a_duplicated_model_id() {
        let (db, _dir) = db().await;
        db.put_provider_row(&provider("p", "openai", "2026-01-01T00:00:00Z"))
            .await
            .unwrap();
        for (id, at) in [
            ("m1", "2026-01-01T00:00:00Z"),
            ("m2", "2026-01-02T00:00:00Z"),
        ] {
            db.put_model_row(&ModelRow {
                id: id.into(),
                name: "x".into(),
                provider_id: "p".into(),
                model_id: "x".into(),
                is_starred: Some(false),
                is_deleted: Some(false),
                created_at: at.into(),
                updated_at: at.into(),
                ..Default::default()
            })
            .await
            .unwrap();
        }
        assert_eq!(
            db.provider_model_rows("p").await.unwrap().len(),
            1,
            "read once"
        );
        assert_eq!(db.model_counts().await.unwrap().get("p"), Some(&1));
        db.sync_provider_models("p", &["x".to_string()])
            .await
            .unwrap();
        assert!(
            db.model_row("m1")
                .await
                .unwrap()
                .unwrap()
                .deleted_at
                .is_none(),
            "oldest kept"
        );
        assert!(
            db.model_row("m2")
                .await
                .unwrap()
                .unwrap()
                .deleted_at
                .is_some()
        );
    }

    #[tokio::test]
    async fn deleting_a_provider_tombstones_its_models() {
        let (db, _dir) = db().await;
        db.put_provider_row(&provider("p", "openai", "2026-01-01T00:00:00Z"))
            .await
            .unwrap();
        db.sync_provider_models("p", &["a".to_string()])
            .await
            .unwrap();
        db.delete_provider_row("p").await.unwrap();
        assert!(db.provider_model_rows("p").await.unwrap().is_empty());
        let row = &db.model_rows(true).await.unwrap()[0];
        assert_eq!(row.is_deleted, Some(true));
        assert_eq!(row.name, "a", "name survives for old conversations");
    }

    #[tokio::test]
    async fn conversations_with_a_model_newest_first() {
        let (db, _dir) = db().await;
        let pool = db.pool.as_ref();
        sqlx::raw_sql(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES \
                 ('c1', 'a', '2026-01-01', '2026-01-01'), ('c2', 'b', '2026-01-01', '2026-01-03'), \
                 ('c3', 'gone', '2026-01-01', '2026-01-04');
             UPDATE conversations SET deleted_at = '2026-01-05' WHERE id = 'c3';
             INSERT INTO conversation_participants (id, conversation_id, participant_type, \
                 participant_id, display_name, role, status, joined_at, updated_at) VALUES \
                 ('p1', 'c1', 'model', 'm', 'M', 'member', 'active', '2026-01-01', '2026-01-01'), \
                 ('p2', 'c2', 'model', 'm', 'M', 'member', 'active', '2026-01-01', '2026-01-01'), \
                 ('p3', 'c3', 'model', 'm', 'M', 'member', 'active', '2026-01-01', '2026-01-01');",
        )
        .execute(pool)
        .await
        .unwrap();
        assert_eq!(
            db.conversations_with_model("m").await.unwrap(),
            ["c2", "c1"]
        );
    }
}
