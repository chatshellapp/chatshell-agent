//! The shared store: the database every host reads and writes through
//! core (ADR 12, ADR 13). Desktop's data layer, moved: the canonical
//! database (published whole as the sync snapshot) plus a device-local
//! companion for data that never leaves the device.

mod adopt;
pub mod assistant_rows;
mod assistants;
mod attachments;
pub mod catalog_rows;
pub mod compactions;
mod contexts;
mod conversation_settings;
mod conversations;
mod fetch_results;
pub mod keys;
pub mod library_rows;
pub mod message_files;
mod messages;
mod model_parameter_presets;
mod model_rows;
pub mod models;
pub mod participant_rows;
mod prompt_history;
mod prompts;
mod providers;
pub mod raw_sql;
pub mod reply;
mod schema;
pub mod search_provider;
mod search_results;
mod settings;
pub mod settings_rows;
pub mod skill_file;
pub mod skill_rows;
pub mod skills;
pub mod snippet;
pub mod soft_delete;
mod steps;
pub mod system_ids;
pub mod tool_rows;
pub mod tools;
mod translation_history;
mod users;

pub use conversation_settings::DEFAULT_PERMISSION_MODE_KEY;
pub use messages::MessageSearchRow;

use anyhow::Result;
use sqlx::sqlite::{
    SqliteConnectOptions, SqliteJournalMode, SqlitePool, SqlitePoolOptions, SqliteSynchronous,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;

#[derive(Clone)]
pub struct Database {
    /// The canonical database. Published whole (`VACUUM INTO`) as the sync
    /// snapshot, so everything in it travels to other devices.
    pool: Arc<SqlitePool>,
    /// Device-local database for data that must never leave this device
    /// (input and translation history). A separate file, so it is never part
    /// of the snapshot.
    local_pool: Arc<SqlitePool>,
}

/// Path of the device-local database that accompanies `db_path`:
/// `data.db` -> `data.local.db`, in the same directory.
pub fn local_db_path(db_path: &Path) -> PathBuf {
    let stem = db_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("data");
    db_path.with_file_name(format!("{stem}.local.db"))
}

/// Open a database pool in WAL mode. sqlx leaves SQLite's default
/// rollback journal unless asked, and in that mode a write waits for every
/// in-progress read on the other connections: a message insert waited over
/// a second behind the sidebar's queries. With WAL, reads and one write run
/// together. Sync publishes with `VACUUM INTO`, which folds the WAL in.
async fn open_pool(path: &str) -> Result<SqlitePool> {
    let options = SqliteConnectOptions::new()
        .filename(path)
        .create_if_missing(true)
        .journal_mode(SqliteJournalMode::Wal)
        // Durable across app crashes; the standard pairing with WAL
        .synchronous(SqliteSynchronous::Normal)
        .busy_timeout(std::time::Duration::from_secs(5));
    Ok(SqlitePoolOptions::new()
        .max_connections(5)
        .connect_with(options)
        .await?)
}

/// Open a pool for a file another SQLite library also has open (a mobile
/// app's Room or GRDB during ADR 12's step 3a). Connections are never
/// retired: closing the last connection of this library checkpoints and
/// unlinks the WAL under the other library's open connection, which
/// corrupts its next write (the hazard `SnapshotSyncService` works around).
async fn open_shared_pool(path: &str) -> Result<SqlitePool> {
    let options = SqliteConnectOptions::new()
        .filename(path)
        .create_if_missing(true)
        .journal_mode(SqliteJournalMode::Wal)
        .synchronous(SqliteSynchronous::Normal)
        .foreign_keys(true)
        .busy_timeout(std::time::Duration::from_secs(5));
    Ok(SqlitePoolOptions::new()
        .min_connections(1)
        .max_connections(5)
        .idle_timeout(None)
        .max_lifetime(None)
        .connect_with(options)
        .await?)
}

impl Database {
    /// Open the store on a file whose schema version another library owns
    /// (a mobile app's Room or GRDB, until ADR 12's step 3b). The shared
    /// tables are created when missing, but nothing else is touched: no
    /// `user_version` (Room keeps its own version there and would wipe a
    /// file it does not recognize), no migration ladder, and no seed rows
    /// in the configuration tables the other library still owns. The
    /// device-local companion is the store's own and opens normally.
    pub async fn open_attached(db_path: &str) -> Result<Self> {
        let local_path = local_db_path(Path::new(db_path));
        let local_path = local_path
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("invalid local database path"))?;
        let db = Database {
            pool: Arc::new(open_shared_pool(db_path).await?),
            local_pool: Arc::new(open_pool(local_path).await?),
        };
        sqlx::raw_sql(crate::sync_schema::SYNC_SCHEMA_SQL)
            .execute(db.pool.as_ref())
            .await?;
        schema::ensure_search_index(&db.pool).await?;
        schema::init_local_schema(&db.local_pool).await?;
        Ok(db)
    }

    pub async fn new(db_path: &str) -> Result<Self> {
        let local_path = local_db_path(Path::new(db_path));
        let local_path = local_path
            .to_str()
            .ok_or_else(|| anyhow::anyhow!("invalid local database path"))?;

        let db = Database {
            pool: Arc::new(open_pool(db_path).await?),
            local_pool: Arc::new(open_pool(local_path).await?),
        };

        // A file another library managed (the iOS app's) becomes the
        // store's own first, keeping its data.
        adopt::adopt_foreign_file(db.pool.as_ref().clone(), schema::CURRENT_SCHEMA_VERSION).await?;
        schema::init_schema(&db.pool).await?;
        schema::init_local_schema(&db.local_pool).await?;

        // Secrets in the store are sealed with the key the host installed
        // (`keys::install`) before opening it.

        // Ensure default parameter presets exist
        db.ensure_default_presets().await?;
        // Move input history out of the synced database (v0.8.3-v0.9.2
        // layout). Best-effort: a failure leaves the legacy table for the
        // next launch and must not block startup.
        if let Err(e) = db.migrate_legacy_prompt_history().await {
            tracing::warn!("Failed to migrate legacy input history: {e:#}");
        }
        // Backfill global input history from existing user messages once
        db.ensure_prompt_history_seeded().await?;

        // Ensure builtin tools exist (web_search, web_fetch)
        db.ensure_builtin_tools().await?;

        Ok(db)
    }

    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }

    pub fn local_pool(&self) -> &SqlitePool {
        &self.local_pool
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn databases_open_in_wal_so_a_read_does_not_hold_up_a_write() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("data.db").to_str().unwrap())
            .await
            .unwrap();
        for pool in [db.pool(), db.local_pool()] {
            let (mode,): (String,) = sqlx::query_as("PRAGMA journal_mode")
                .fetch_one(pool)
                .await
                .unwrap();
            assert_eq!(mode, "wal");
        }

        // A read transaction left open on one connection (rollback mode
        // made writers wait for it until the busy timeout)
        let mut reader = db.pool().begin().await.unwrap();
        let _: (i64,) = sqlx::query_as("SELECT COUNT(*) FROM conversations")
            .fetch_one(&mut *reader)
            .await
            .unwrap();
        let started = std::time::Instant::now();
        sqlx::query(
            "INSERT INTO settings (key, value, updated_at) VALUES ('wal-test', 'x', 'now')",
        )
        .execute(db.pool())
        .await
        .unwrap();
        assert!(
            started.elapsed() < std::time::Duration::from_millis(500),
            "the write waited {:?}",
            started.elapsed()
        );
        reader.rollback().await.unwrap();
    }

    #[tokio::test]
    async fn an_attached_open_leaves_the_other_librarys_version_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("room.db");
        // What Room leaves: its own version, its own tables.
        {
            let conn = rusqlite::Connection::open(&path).unwrap();
            conn.execute_batch(
                "PRAGMA journal_mode = WAL; PRAGMA user_version = 5;
                 CREATE TABLE room_master_table (id INTEGER PRIMARY KEY, identity_hash TEXT);",
            )
            .unwrap();
        }
        let db = Database::open_attached(path.to_str().unwrap())
            .await
            .unwrap();

        let (version,): (i32,) = sqlx::query_as("PRAGMA user_version")
            .fetch_one(db.pool())
            .await
            .unwrap();
        assert_eq!(version, 5);
        // The shared tables and the search index are there; no seed rows.
        let conversation = db
            .create_conversation(crate::store::models::CreateConversationRequest {
                id: None,
                title: "Hi".into(),
            })
            .await
            .unwrap();
        assert_eq!(
            db.list_conversations().await.unwrap()[0].id,
            conversation.id
        );
        let (presets,): (i64,) = sqlx::query_as("SELECT COUNT(*) FROM model_parameter_presets")
            .fetch_one(db.pool())
            .await
            .unwrap();
        assert_eq!(presets, 0);
        let (fts,): (i64,) =
            sqlx::query_as("SELECT COUNT(*) FROM sqlite_master WHERE name = 'messages_fts'")
                .fetch_one(db.pool())
                .await
                .unwrap();
        assert_eq!(fts, 1);
    }

    #[tokio::test]
    async fn deleting_a_conversation_tombstones_rows_another_library_wrote() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shared.db");
        let db = Database::open_attached(path.to_str().unwrap())
            .await
            .unwrap();
        let conversation = db
            .create_conversation(crate::store::models::CreateConversationRequest {
                id: None,
                title: "t".into(),
            })
            .await
            .unwrap();
        let message = db
            .create_message(crate::store::models::CreateMessageRequest {
                conversation_id: Some(conversation.id.clone()),
                parent_id: None,
                sender_type: "user".into(),
                sender_id: None,
                content: "x".into(),
                tokens: None,
            })
            .await
            .unwrap();
        // The other library's write, on its own connection.
        {
            let conn = rusqlite::Connection::open(&path).unwrap();
            conn.execute(
                "INSERT INTO tool_calls (id, message_id, tool_name, tool_input, tool_output, created_at, updated_at)
                 VALUES ('tc', ?1, 'web_search', '{}', 'result', '2026-01-01T00:00:00.000Z', '2026-01-01T00:00:00.000Z')",
                [&message.id],
            )
            .unwrap();
        }

        db.delete_conversation(&conversation.id).await.unwrap();

        let deleted: Option<String> =
            sqlx::query_scalar("SELECT deleted_at FROM tool_calls WHERE id = 'tc'")
                .fetch_one(db.pool())
                .await
                .unwrap();
        assert!(deleted.is_some());
    }

    #[test]
    fn local_db_sits_next_to_the_canonical_db() {
        assert_eq!(
            local_db_path(Path::new("/app/data.db")),
            PathBuf::from("/app/data.local.db")
        );
        assert_eq!(
            local_db_path(Path::new("/tmp/t.sqlite")),
            PathBuf::from("/tmp/t.local.db")
        );
    }
}
