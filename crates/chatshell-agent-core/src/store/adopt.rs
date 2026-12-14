//! Adopting a database another SQLite library managed: the iOS app's file,
//! which GRDB kept until the store owned the whole file (ADR 12 decision
//! 3). Released iOS data must survive the move.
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

/// The migration log tables of the libraries a file may come from.
const FOREIGN_MIGRATION_LOGS: &[&str] = &["schema_migrations", "grdb_migrations"];

/// Adopt the file behind `pool` when another library managed it. Returns
/// whether it did.
pub(crate) async fn adopt_foreign_file(pool: &SqlitePool, version: i32) -> Result<bool> {
    let (user_version,): (i32,) = sqlx::query_as("PRAGMA user_version")
        .fetch_one(pool)
        .await?;
    if user_version != 0 {
        return Ok(false);
    }
    let mut logs = Vec::new();
    for table in FOREIGN_MIGRATION_LOGS {
        if table_exists(pool, table).await? {
            logs.push(*table);
        }
    }
    if logs.is_empty() || !table_exists(pool, "messages").await? {
        return Ok(false);
    }

    let mut conn = pool.acquire().await?;
    sqlx::query("BEGIN IMMEDIATE").execute(&mut *conn).await?;
    let adopted = async {
        sqlx::raw_sql(crate::sync_schema::SYNC_SCHEMA_SQL)
            .execute(&mut *conn)
            .await?;
        for statement in [
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_message_attachments_uniq \
             ON message_attachments(message_id, attachment_id)",
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_message_contexts_uniq \
             ON message_contexts(message_id, context_type, context_id)",
            "CREATE INDEX IF NOT EXISTS idx_messages_conversation_created \
             ON messages(conversation_id, created_at DESC)",
        ] {
            sqlx::query(statement).execute(&mut *conn).await?;
        }
        for log in &logs {
            sqlx::query(&format!("DROP TABLE {log}"))
                .execute(&mut *conn)
                .await?;
        }
        sqlx::query(&format!("PRAGMA user_version = {version}"))
            .execute(&mut *conn)
            .await?;
        anyhow::Ok(())
    }
    .await;
    match adopted {
        Ok(()) => {
            sqlx::query("COMMIT").execute(&mut *conn).await?;
            tracing::info!(
                "📦 [store] adopted a {} database at version {version}",
                logs.join("/")
            );
            Ok(true)
        }
        Err(error) => {
            let _ = sqlx::query("ROLLBACK").execute(&mut *conn).await;
            Err(error)
        }
    }
}

async fn table_exists(pool: &SqlitePool, name: &str) -> Result<bool> {
    Ok(sqlx::query_scalar::<_, i64>(
        "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?",
    )
    .bind(name)
    .fetch_one(pool)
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
        assert!(!table_exists(db.pool(), "schema_migrations").await.unwrap());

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
        assert!(!adopt_foreign_file(again.pool(), 13).await.unwrap());
        assert_eq!(again.list_conversations().await.unwrap().len(), 1);
    }

    #[tokio::test]
    async fn a_desktop_file_is_not_touched() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.db");
        let db = Database::new(path.to_str().unwrap()).await.unwrap();
        assert!(!adopt_foreign_file(db.pool(), 13).await.unwrap());
    }
}
