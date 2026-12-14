//! `conversation_participants` as the mobile apps keep them: raw rows, the
//! idempotent join that revives a tombstoned natural key, and the agent
//! avatar rows the conversation list draws (participant joined with its
//! assistant persona or model).

use anyhow::Result;
use chrono::Utc;
use sqlx::FromRow;
use uuid::Uuid;

use super::Database;

/// One `conversation_participants` row, column for column.
#[derive(Debug, Clone, Default, PartialEq, Eq, FromRow)]
pub struct ParticipantRow {
    pub id: String,
    pub conversation_id: String,
    pub participant_type: String,
    pub participant_id: Option<String>,
    pub display_name: Option<String>,
    pub role: Option<String>,
    pub status: Option<String>,
    pub joined_at: String,
    pub left_at: Option<String>,
    pub last_read_at: Option<String>,
    pub metadata: Option<String>,
    pub updated_at: String,
    pub deleted_at: Option<String>,
}

/// An active model or assistant participant with what its avatar needs:
/// the live assistant's persona, or the model row (tombstones included,
/// they keep name and model id).
#[derive(Debug, Clone, Default, PartialEq, Eq, FromRow)]
pub struct AgentAvatarRow {
    pub conversation_id: String,
    pub participant_type: String,
    pub participant_id: Option<String>,
    /// The name stored on the participant when it joined.
    pub display_name: Option<String>,
    /// The participant's JSON snapshot (assistant avatar fields).
    pub metadata: Option<String>,
    pub assistant_name: Option<String>,
    pub assistant_avatar_type: Option<String>,
    pub assistant_avatar_bg: Option<String>,
    pub assistant_avatar_text: Option<String>,
    pub assistant_avatar_image_path: Option<String>,
    pub assistant_avatar_image_url: Option<String>,
    pub model_id: Option<String>,
    pub model_name: Option<String>,
    /// The model row exists and is not a tombstone.
    pub model_live: bool,
}

const COLUMNS: &str = "id, conversation_id, participant_type, participant_id, display_name, \
     role, status, joined_at, left_at, last_read_at, metadata, updated_at, deleted_at";

impl Database {
    /// A conversation's participants in join order; `include_deleted`
    /// adds tombstones.
    pub async fn participant_rows(
        &self,
        conversation_id: &str,
        include_deleted: bool,
    ) -> Result<Vec<ParticipantRow>> {
        let filter = if include_deleted {
            ""
        } else {
            " AND deleted_at IS NULL"
        };
        Ok(sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM conversation_participants \
             WHERE conversation_id = ?{filter} ORDER BY joined_at, rowid"
        ))
        .bind(conversation_id)
        .fetch_all(self.pool.as_ref())
        .await?)
    }

    /// A conversation's active, live model and assistant participants in
    /// join order (insertion order breaks a tie: `joined_at` can repeat).
    pub async fn agent_participant_rows(
        &self,
        conversation_id: &str,
    ) -> Result<Vec<ParticipantRow>> {
        Ok(sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM conversation_participants \
             WHERE conversation_id = ? AND participant_type IN ('model', 'assistant') \
               AND status = 'active' AND deleted_at IS NULL \
             ORDER BY joined_at, rowid"
        ))
        .bind(conversation_id)
        .fetch_all(self.pool.as_ref())
        .await?)
    }

    /// Make a participant active in a conversation: a live row is left as
    /// it is, a tombstone of the same natural key comes back (rejoined
    /// now), and otherwise a row is added. One transaction.
    pub async fn ensure_participant(
        &self,
        conversation_id: &str,
        participant_type: &str,
        participant_id: &str,
        display_name: &str,
    ) -> Result<ParticipantRow> {
        let now = Utc::now().to_rfc3339();
        // It reads before it writes: take the write lock first, so a
        // concurrent writer makes it wait (busy timeout) instead of failing
        // the upgrade with SQLITE_BUSY.
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let existing: Option<ParticipantRow> = sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM conversation_participants \
             WHERE conversation_id = ? AND participant_type = ? AND participant_id = ?"
        ))
        .bind(conversation_id)
        .bind(participant_type)
        .bind(participant_id)
        .fetch_optional(&mut *tx)
        .await?;
        let id = match existing {
            Some(row) if row.deleted_at.is_none() => {
                tx.commit().await?;
                return Ok(row);
            }
            Some(row) => {
                sqlx::query(
                    "UPDATE conversation_participants SET display_name = ?, role = 'member', \
                         status = 'active', joined_at = ?, left_at = NULL, deleted_at = NULL, \
                         updated_at = ? WHERE id = ?",
                )
                .bind(display_name)
                .bind(&now)
                .bind(&now)
                .bind(&row.id)
                .execute(&mut *tx)
                .await?;
                row.id
            }
            None => {
                let id = Uuid::now_v7().to_string();
                sqlx::query(
                    "INSERT INTO conversation_participants (id, conversation_id, participant_type, \
                         participant_id, display_name, role, status, joined_at, updated_at) \
                     VALUES (?, ?, ?, ?, ?, 'member', 'active', ?, ?)",
                )
                .bind(&id)
                .bind(conversation_id)
                .bind(participant_type)
                .bind(participant_id)
                .bind(display_name)
                .bind(&now)
                .bind(&now)
                .execute(&mut *tx)
                .await?;
                id
            }
        };
        let row = sqlx::query_as(&format!(
            "SELECT {COLUMNS} FROM conversation_participants WHERE id = ?"
        ))
        .bind(&id)
        .fetch_one(&mut *tx)
        .await?;
        tx.commit().await?;
        Ok(row)
    }

    /// Every active, live model and assistant participant with its avatar
    /// sources, by conversation then join order. The user's own row (desktop
    /// writes one per chat) is never included.
    pub async fn agent_avatar_rows(&self) -> Result<Vec<AgentAvatarRow>> {
        Ok(sqlx::query_as(
            "SELECT cp.conversation_id, cp.participant_type, cp.participant_id, \
                 cp.display_name, cp.metadata, \
                 a.name AS assistant_name, a.avatar_type AS assistant_avatar_type, \
                 a.avatar_bg AS assistant_avatar_bg, a.avatar_text AS assistant_avatar_text, \
                 a.avatar_image_path AS assistant_avatar_image_path, \
                 a.avatar_image_url AS assistant_avatar_image_url, \
                 m.model_id AS model_id, m.name AS model_name, \
                 (m.id IS NOT NULL AND m.deleted_at IS NULL) AS model_live \
             FROM conversation_participants AS cp \
             LEFT JOIN assistants AS a ON a.id = cp.participant_id \
                 AND cp.participant_type = 'assistant' AND a.deleted_at IS NULL \
             LEFT JOIN models AS m ON m.id = cp.participant_id AND cp.participant_type = 'model' \
             WHERE cp.participant_type IN ('model', 'assistant') \
               AND cp.status = 'active' AND cp.deleted_at IS NULL \
             ORDER BY cp.conversation_id, cp.joined_at, cp.rowid",
        )
        .fetch_all(self.pool.as_ref())
        .await?)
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
        sqlx::raw_sql(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES \
                 ('c1', 'one', '', ''), ('c2', 'two', '', ''); \
             INSERT INTO providers (id, name, provider_type, created_at, updated_at) \
                 VALUES ('pv', 'P', 'openai', '', ''); \
             INSERT INTO models (id, name, provider_id, model_id, created_at, updated_at) VALUES \
                 ('m1', 'GPT', 'pv', 'gpt-x', '', ''), ('m2', 'Old', 'pv', 'old-x', '', ''); \
             UPDATE models SET deleted_at = '2026-01-01' WHERE id = 'm2'; \
             INSERT INTO assistants (id, name, system_prompt, model_id, avatar_text, avatar_bg, \
                 created_at, updated_at) VALUES ('a1', 'Amy', 's', 'm1', 'A', '#fff', '', '');",
        )
        .execute(db.pool.as_ref())
        .await
        .unwrap();
        (db, dir)
    }

    #[tokio::test]
    async fn ensure_adds_keeps_and_revives() {
        let (db, _dir) = db().await;
        let first = db
            .ensure_participant("c1", "model", "m1", "GPT")
            .await
            .unwrap();
        let again = db
            .ensure_participant("c1", "model", "m1", "Renamed")
            .await
            .unwrap();
        assert_eq!(first, again, "a live row is left as it is");

        sqlx::query("UPDATE conversation_participants SET deleted_at = 'x' WHERE id = ?")
            .bind(&first.id)
            .execute(db.pool.as_ref())
            .await
            .unwrap();
        assert!(db.participant_rows("c1", false).await.unwrap().is_empty());
        assert_eq!(db.participant_rows("c1", true).await.unwrap().len(), 1);

        let back = db
            .ensure_participant("c1", "model", "m1", "GPT 2")
            .await
            .unwrap();
        assert_eq!(back.id, first.id, "the tombstone comes back");
        assert_eq!(back.display_name.as_deref(), Some("GPT 2"));
        assert_eq!(back.deleted_at, None);
        assert_eq!(back.status.as_deref(), Some("active"));
    }

    #[tokio::test]
    async fn agents_in_join_order_and_avatars() {
        let (db, _dir) = db().await;
        db.ensure_participant("c1", "model", "m1", "GPT")
            .await
            .unwrap();
        db.ensure_participant("c1", "assistant", "a1", "Amy")
            .await
            .unwrap();
        db.ensure_participant("c1", "user", "me", "Me")
            .await
            .unwrap();
        db.ensure_participant("c2", "model", "m2", "Old snapshot")
            .await
            .unwrap();

        let agents: Vec<_> = db
            .agent_participant_rows("c1")
            .await
            .unwrap()
            .into_iter()
            .map(|r| r.participant_type)
            .collect();
        assert_eq!(agents, ["model", "assistant"], "join order, no user");

        let avatars = db.agent_avatar_rows().await.unwrap();
        assert_eq!(avatars.len(), 3);
        let amy = avatars
            .iter()
            .find(|r| r.participant_type == "assistant")
            .unwrap();
        assert_eq!(amy.assistant_name.as_deref(), Some("Amy"));
        assert_eq!(amy.assistant_avatar_text.as_deref(), Some("A"));
        let gpt = avatars
            .iter()
            .find(|r| r.participant_id.as_deref() == Some("m1"))
            .unwrap();
        assert_eq!(gpt.model_id.as_deref(), Some("gpt-x"));
        assert!(gpt.model_live);
        let old = avatars.iter().find(|r| r.conversation_id == "c2").unwrap();
        assert_eq!(
            old.model_name.as_deref(),
            Some("Old"),
            "a deleted model keeps its name"
        );
        assert!(!old.model_live);

        sqlx::query("UPDATE assistants SET deleted_at = 'x' WHERE id = 'a1'")
            .execute(db.pool.as_ref())
            .await
            .unwrap();
        let avatars = db.agent_avatar_rows().await.unwrap();
        let amy = avatars
            .iter()
            .find(|r| r.participant_type == "assistant")
            .unwrap();
        assert_eq!(
            amy.assistant_name, None,
            "a deleted persona falls back to the snapshot"
        );
        assert_eq!(amy.display_name.as_deref(), Some("Amy"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_joins_and_model_syncs_wait_instead_of_failing() {
        let (db, _dir) = db().await;
        let mut tasks = Vec::new();
        for i in 0..24 {
            let db = db.clone();
            tasks.push(tokio::spawn(async move {
                if i % 2 == 0 {
                    db.ensure_participant("c1", "model", &format!("m-{i}"), "M")
                        .await
                        .map(|_| ())
                } else {
                    db.sync_provider_models("pv", &[format!("x-{i}")]).await
                }
            }));
        }
        for task in tasks {
            task.await
                .unwrap()
                .expect("a busy write waits for the lock");
        }
        assert_eq!(db.participant_rows("c1", false).await.unwrap().len(), 12);
    }
}
