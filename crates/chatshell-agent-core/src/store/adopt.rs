//! Adopting a database another SQLite library managed: the iOS app's file,
//! which GRDB kept until the store owned the whole file (ADR 12 decision
//! 3), and the Android app's, which Room kept. Released iOS data must
//! survive the move; Android's is kept the same way.
//!
//! The iOS tables already have the canonical layout (the sync schema
//! desktop's own matches column for column), but GRDB tracked its schema
//! in its own migration log and left SQLite's `user_version` at 0, which
//! the store's ladder would read as a new file. Adoption runs once, in one
//! transaction, before the ladder: it adds anything the canonical schema
//! has that the file lacks, creates desktop's named indexes (the iOS link
//! tables already enforce the same uniqueness inline), drops the foreign
//! migration log and stamps the store's version. Every row is kept.

use anyhow::Result;
use sqlx::sqlite::SqlitePool;

/// The migration log tables of the libraries a file may come from (they
/// leave `user_version` at 0).
const FOREIGN_MIGRATION_LOGS: &[&str] = &["schema_migrations", "grdb_migrations"];

/// Room's identity table; Room keeps its own version in `user_version`.
const ROOM_MASTER_TABLE: &str = "room_master_table";

/// Adopt the file behind `pool` when another library managed it. Returns
/// whether it did.
pub(crate) async fn adopt_foreign_file(pool: SqlitePool, version: i32) -> Result<bool> {
    let (user_version,): (i32,) = sqlx::query_as("PRAGMA user_version")
        .fetch_one(&pool)
        .await?;
    let mut logs: Vec<String> = Vec::new();
    if table_exists(pool.clone(), ROOM_MASTER_TABLE.to_string()).await? {
        logs.push(ROOM_MASTER_TABLE.to_string());
    } else if user_version != 0 {
        return Ok(false);
    }
    for table in FOREIGN_MIGRATION_LOGS {
        if table_exists(pool.clone(), table.to_string()).await? {
            logs.push(table.to_string());
        }
    }
    if logs.is_empty() || !table_exists(pool.clone(), "messages".to_string()).await? {
        return Ok(false);
    }

    // The canonical schema first: idempotent DDL (IF NOT EXISTS), so a
    // failure after it leaves a file the next open adopts again.
    sqlx::raw_sql(crate::sync_schema::SYNC_SCHEMA_SQL)
        .execute(&pool)
        .await?;
    let mut tx = pool.begin().await?;
    for statement in [
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_message_attachments_uniq \
         ON message_attachments(message_id, attachment_id)",
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_message_contexts_uniq \
         ON message_contexts(message_id, context_type, context_id)",
        "CREATE INDEX IF NOT EXISTS idx_messages_conversation_created \
         ON messages(conversation_id, created_at DESC)",
    ] {
        sqlx::query(statement).execute(&mut *tx).await?;
    }
    for log in &logs {
        sqlx::query(&format!("DROP TABLE {log}"))
            .execute(&mut *tx)
            .await?;
    }
    sqlx::query(&format!("PRAGMA user_version = {version}"))
        .execute(&mut *tx)
        .await?;
    tx.commit().await?;
    tracing::info!(
        "📦 [store] adopted a {} database at version {version}",
        logs.join("/")
    );
    Ok(true)
}

async fn table_exists(pool: SqlitePool, name: String) -> Result<bool> {
    Ok(sqlx::query_scalar::<_, i64>(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?",
    )
    .bind(name)
    .fetch_one(&pool)
    .await?
        > 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Database;

    fn testflight_copy(dir: &tempfile::TempDir) -> String {
        let path = dir.path().join("chatshell.sqlite");
        std::fs::copy(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/ios-testflight.sqlite"
            ),
            &path,
        )
        .unwrap();
        path.to_string_lossy().into_owned()
    }

    /// A database the TestFlight build wrote (tests/fixtures; made by that
    /// build's own repositories) opens as the store's own, with its data.
    #[tokio::test]
    async fn the_testflight_database_is_adopted_with_its_data() {
        let dir = tempfile::tempdir().unwrap();
        let path = testflight_copy(&dir);

        let db = Database::new(&path).await.unwrap();

        let (version,): (i32,) = sqlx::query_as("PRAGMA user_version")
            .fetch_one(db.pool())
            .await
            .unwrap();
        assert_eq!(version, crate::store::schema::CURRENT_SCHEMA_VERSION);
        assert!(
            !table_exists(db.pool().clone(), "schema_migrations".into())
                .await
                .unwrap()
        );

        let conversation = db
            .list_conversations()
            .await
            .unwrap()
            .into_iter()
            .find(|c| c.title == "Kyoto trip")
            .expect("the conversation");
        let messages = db
            .list_messages_by_conversation(&conversation.id, None, None)
            .await
            .unwrap();
        assert_eq!(
            messages
                .iter()
                .map(|m| m.content.as_str())
                .collect::<Vec<_>>(),
            ["plan the Kyoto itinerary", "Here is a three-day plan."]
        );
        let steps = db.message_steps(&messages[1].id).await.unwrap();
        assert_eq!(
            steps.tool_calls[0].call_id.as_deref(),
            Some("call_8f2a9c1d7b")
        );
        assert_eq!(
            steps.tool_calls[0].tool_output.as_deref(),
            Some("Kinkaku-ji, Fushimi Inari")
        );
        assert_eq!(steps.thinking[0].content, "Consider temples first.");
        let settings = db.settings_row(&conversation.id).await.unwrap().unwrap();
        assert_eq!(settings.system_prompt_mode.as_deref(), Some("existing"));
        assert!(
            db.list_prompts()
                .await
                .unwrap()
                .iter()
                .any(|p| p.name == "Brief")
        );
        assert!(
            db.list_models()
                .await
                .unwrap()
                .iter()
                .any(|m| m.model_id == "gpt-4o")
        );
        assert!(
            !db.search_message_rows("Kyoto", 10, 0)
                .await
                .unwrap()
                .is_empty()
        );

        // Opening again is an ordinary open: nothing more to adopt.
        drop(db);
        let again = Database::new(&path).await.unwrap();
        assert!(!adopt_foreign_file(again.pool().clone(), 13).await.unwrap());
        assert_eq!(again.list_conversations().await.unwrap().len(), 1);
    }

    /// A database the Android app wrote before the store owned the file
    /// (Room's tables, `user_version` 5, plus rows the attached store
    /// wrote) opens as the store's own, with its data, instead of running
    /// the store's ladder from version 5.
    #[tokio::test]
    async fn the_android_room_database_is_adopted_with_its_data() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("chatshell.sqlite");
        std::fs::copy(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/fixtures/android-room.sqlite"
            ),
            &path,
        )
        .unwrap();

        let db = Database::new(path.to_str().unwrap()).await.unwrap();

        let (version,): (i32,) = sqlx::query_as("PRAGMA user_version")
            .fetch_one(db.pool())
            .await
            .unwrap();
        assert_eq!(version, crate::store::schema::CURRENT_SCHEMA_VERSION);
        assert!(
            !table_exists(db.pool().clone(), ROOM_MASTER_TABLE.into())
                .await
                .unwrap()
        );
        let conversation = db
            .list_conversations()
            .await
            .unwrap()
            .into_iter()
            .find(|c| c.title == "Lisbon trip")
            .expect("the conversation");
        let messages = db
            .list_messages_by_conversation(&conversation.id, None, None)
            .await
            .unwrap();
        assert_eq!(messages[0].content, "plan two days in Lisbon");
        assert!(
            db.provider_rows()
                .await
                .unwrap()
                .iter()
                .any(|p| p.name == "OpenAI")
        );
        assert!(
            db.prompt_rows(None)
                .await
                .unwrap()
                .iter()
                .any(|p| p.name == "Brief")
        );

        drop(db);
        let again = Database::new(path.to_str().unwrap()).await.unwrap();
        assert!(!adopt_foreign_file(again.pool().clone(), 13).await.unwrap());
    }

    #[tokio::test]
    async fn a_desktop_file_is_not_touched() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.db");
        let db = Database::new(path.to_str().unwrap()).await.unwrap();
        assert!(!adopt_foreign_file(db.pool().clone(), 13).await.unwrap());
    }

    fn message(conversation_id: &str, content: &str) -> crate::store::models::CreateMessageRequest {
        crate::store::models::CreateMessageRequest {
            conversation_id: Some(conversation_id.into()),
            parent_id: None,
            sender_type: "user".into(),
            sender_id: None,
            content: content.into(),
            tokens: None,
        }
    }

    /// An iOS file from before search existed has no `messages_fts`; it is
    /// adopted at the current version, so the ladder step that creates the
    /// table never runs. Opening it creates and fills the table, and new
    /// messages save.
    #[tokio::test]
    async fn a_file_without_the_search_table_gets_one() {
        let dir = tempfile::tempdir().unwrap();
        let path = testflight_copy(&dir);
        {
            let pool = sqlx::SqlitePool::connect(&format!("sqlite:{path}"))
                .await
                .unwrap();
            sqlx::query("DROP TABLE messages_fts")
                .execute(&pool)
                .await
                .unwrap();
            pool.close().await;
        }

        let db = Database::new(&path).await.unwrap();

        assert!(
            !db.search_message_rows("Kyoto", 10, 0)
                .await
                .unwrap()
                .is_empty(),
            "existing messages are indexed"
        );
        let conversation = db.list_conversations().await.unwrap().remove(0);
        db.create_message(message(&conversation.id, "and Nara afterwards"))
            .await
            .unwrap();
        assert!(
            !db.search_message_rows("Nara", 10, 0)
                .await
                .unwrap()
                .is_empty()
        );
    }

    /// A message insert that fails part-way leaves nothing behind, so the
    /// retry with the same id succeeds once the cause is gone.
    #[tokio::test]
    async fn a_failed_insert_can_be_retried_with_its_id() {
        let dir = tempfile::tempdir().unwrap();
        let path = testflight_copy(&dir);
        let db = Database::new(&path).await.unwrap();
        let conversation = db.list_conversations().await.unwrap().remove(0);

        sqlx::query("ALTER TABLE messages_fts RENAME TO messages_fts_away")
            .execute(db.pool())
            .await
            .unwrap();
        let id = uuid::Uuid::now_v7().to_string();
        assert!(
            db.create_message_with_id(id.clone(), message(&conversation.id, "first try"))
                .await
                .is_err()
        );
        assert!(db.get_message(&id).await.unwrap().is_none());

        sqlx::query("ALTER TABLE messages_fts_away RENAME TO messages_fts")
            .execute(db.pool())
            .await
            .unwrap();
        db.create_message_with_id(id.clone(), message(&conversation.id, "first try"))
            .await
            .unwrap();
        assert!(db.get_message(&id).await.unwrap().is_some());
    }
}
