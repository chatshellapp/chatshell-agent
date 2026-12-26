//! Replies this device is streaming, so a reply the app was killed in the
//! middle of can be continued after the next launch.
//!
//! While a turn writes its reply the message's outcome is `running`, and
//! the device-local database lists the reply in `live_replies` under the
//! process that runs it. A turn that ends replaces `running` with how it
//! ended and drops the entry. A process that dies mid-turn (the app was
//! swiped away, the system killed it in the background, it crashed) never
//! gets there: its replies stay listed, and the next open of the store
//! turns them `interrupted`, the outcome a host offers Continue for.
//!
//! Each process holds an exclusive lock on a file of its own for as long
//! as it has the store open; the operating system releases the lock when
//! the process dies, however it dies. A sweep takes over only the replies
//! of processes whose lock it can take, so a second process opening the
//! same store (two desktop windows on Windows or Linux) leaves the first
//! one's live replies alone.
//!
//! The list stays on this device: the synced row carries only `running`,
//! which other devices show as a reply without an ending, and they never
//! sweep it. The device that ran the turn writes the ending, and sync
//! carries it over.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::Utc;
use sqlx::SqlitePool;
use uuid::Uuid;

use super::Database;

/// The outcome of a reply whose turn is still writing it.
pub const RUNNING_OUTCOME: &str = "running";

/// The outcome a sweep gives a reply whose process died.
const INTERRUPTED_OUTCOME: &str = "interrupted";

/// The process that has this store open: its id in `live_replies`, and
/// the lock that tells other processes it is alive.
pub(crate) struct LiveOwner {
    id: String,
    /// Held until the process exits or the store is dropped.
    lock: Option<File>,
}

impl LiveOwner {
    /// Lock a new owner's file in `dir`.
    fn acquire(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let id = Uuid::now_v7().to_string();
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(lock_path(dir, &id))
            .with_context(|| format!("creating the lock file of {id}"))?;
        file.try_lock()
            .map_err(|error| anyhow::anyhow!("locking the file of {id}: {error}"))?;
        Ok(Self {
            id,
            lock: Some(file),
        })
    }

    /// An owner without a lock file (a store opened on bare pools, in
    /// tests, or one whose lock could not be taken). It lists nothing, so
    /// no other process mistakes its replies for a dead one's.
    pub(crate) fn detached() -> Self {
        Self {
            id: Uuid::now_v7().to_string(),
            lock: None,
        }
    }
}

/// Directory of the owners' lock files that accompanies `db_path`:
/// `data.db` -> `data.live/`, in the same directory.
pub fn live_dir(db_path: &Path) -> PathBuf {
    let stem = db_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("data");
    db_path.with_file_name(format!("{stem}.live"))
}

fn lock_path(dir: &Path, owner: &str) -> PathBuf {
    dir.join(format!("{owner}.lock"))
}

/// Whether the process that owns `owner`'s file is gone: its lock can be
/// taken (or its file is missing). The returned lock is held while the
/// caller takes over the owner's replies.
fn dead_owner_lock(dir: &Path, owner: &str) -> Option<Option<File>> {
    let path = lock_path(dir, owner);
    match OpenOptions::new().write(true).open(&path) {
        Ok(file) => match file.try_lock() {
            Ok(()) => Some(Some(file)),
            Err(_) => None,
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Some(None),
        // An unreadable file says nothing about its owner: leave it.
        Err(_) => None,
    }
}

pub(crate) async fn create_live_replies_table(pool: &SqlitePool) -> Result<()> {
    sqlx::query(
        "CREATE TABLE IF NOT EXISTS live_replies (
            message_id TEXT PRIMARY KEY,
            owner TEXT NOT NULL,
            started_at TEXT NOT NULL
        )",
    )
    .execute(pool)
    .await?;
    Ok(())
}

impl Database {
    /// Take this process's lock in `dir`, then turn the replies of
    /// processes that died mid-turn `interrupted`. Run when the store
    /// opens, before any turn starts.
    pub(crate) async fn start_live_replies(&mut self, dir: &Path) -> Result<()> {
        match LiveOwner::acquire(dir) {
            Ok(owner) => self.live = std::sync::Arc::new(owner),
            // Without a lock this process's replies are never swept; the
            // store still opens.
            Err(error) => {
                tracing::warn!("Live reply tracking is off: {error:#}");
                return Ok(());
            }
        }
        match self.sweep_interrupted_replies(dir).await {
            Ok(0) => {}
            Ok(1) => tracing::info!("Marked 1 cut-off reply as interrupted"),
            Ok(count) => tracing::info!("Marked {count} cut-off replies as interrupted"),
            // A failed sweep leaves the list for the next launch and must
            // not block startup.
            Err(error) => tracing::warn!("Sweeping cut-off replies failed: {error:#}"),
        }
        Ok(())
    }

    /// Mark `message_id` as being written by this process: its outcome
    /// becomes `running` and the local list names this process as its
    /// owner (unless it holds no lock).
    pub async fn track_live_reply(&self, message_id: &str) -> Result<()> {
        if self.live.lock.is_some() {
            sqlx::query(
                "INSERT OR REPLACE INTO live_replies (message_id, owner, started_at)
             VALUES (?, ?, ?)",
            )
            .bind(message_id)
            .bind(&self.live.id)
            .bind(Utc::now().to_rfc3339())
            .execute(self.local_pool())
            .await?;
        }
        self.set_message_outcome(message_id, Some(RUNNING_OUTCOME))
            .await
    }

    /// The turn writing `message_id` ended and saved how: drop the entry.
    pub async fn release_live_reply(&self, message_id: &str) -> Result<()> {
        sqlx::query("DELETE FROM live_replies WHERE message_id = ?")
            .bind(message_id)
            .execute(self.local_pool())
            .await?;
        Ok(())
    }

    /// Turn the replies of every dead owner listed in `live_replies`
    /// `interrupted`, drop their entries and lock files, and remove lock
    /// files left by dead owners with nothing listed. Returns how many
    /// replies it marked.
    async fn sweep_interrupted_replies(&self, dir: &Path) -> Result<usize> {
        let owners: Vec<(String,)> =
            sqlx::query_as("SELECT DISTINCT owner FROM live_replies WHERE owner != ?")
                .bind(&self.live.id)
                .fetch_all(self.local_pool())
                .await?;
        let mut marked = 0;
        for (owner,) in owners {
            let Some(lock) = dead_owner_lock(dir, &owner) else {
                continue;
            };
            let ids: Vec<(String,)> =
                sqlx::query_as("SELECT message_id FROM live_replies WHERE owner = ?")
                    .bind(&owner)
                    .fetch_all(self.local_pool())
                    .await?;
            let now = Utc::now().to_rfc3339();
            for (id,) in &ids {
                // Only a reply still `running`: a turn that wrote its ending
                // but died before dropping the entry keeps that ending.
                let done = sqlx::query(
                    "UPDATE messages SET outcome = ?, updated_at = ?
                     WHERE id = ? AND outcome = ? AND deleted_at IS NULL",
                )
                .bind(INTERRUPTED_OUTCOME)
                .bind(&now)
                .bind(id)
                .bind(RUNNING_OUTCOME)
                .execute(self.pool())
                .await?;
                marked += usize::try_from(done.rows_affected()).unwrap_or(0);
            }
            sqlx::query("DELETE FROM live_replies WHERE owner = ?")
                .bind(&owner)
                .execute(self.local_pool())
                .await?;
            drop(lock);
            let _ = std::fs::remove_file(lock_path(dir, &owner));
        }
        remove_dead_lock_files(dir, &self.live.id);
        Ok(marked)
    }
}

/// Remove the lock files of owners that are gone (an exit that ended its
/// turns, or a sweep that took over its replies), keeping `own`.
fn remove_dead_lock_files(dir: &Path, own: &str) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(owner) = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_suffix(".lock"))
        else {
            continue;
        };
        if owner == own {
            continue;
        }
        if let Some(lock) = dead_owner_lock(dir, owner) {
            drop(lock);
            let _ = std::fs::remove_file(&path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::models::{CreateConversationRequest, CreateMessageRequest};

    async fn open(path: &Path) -> Database {
        Database::new(path.to_str().unwrap()).await.unwrap()
    }

    async fn reply(db: &Database) -> String {
        let conversation = db
            .create_conversation(CreateConversationRequest {
                id: None,
                title: "t".into(),
            })
            .await
            .unwrap();
        let message = db
            .create_message(CreateMessageRequest {
                conversation_id: Some(conversation.id),
                parent_id: None,
                sender_type: "assistant".into(),
                sender_id: None,
                content: "partial".into(),
                tokens: None,
            })
            .await
            .unwrap();
        message.id
    }

    async fn outcome(db: &Database, id: &str) -> Option<String> {
        db.get_message(id).await.unwrap().unwrap().outcome
    }

    #[tokio::test]
    async fn a_reply_left_running_by_a_dead_process_is_interrupted_at_the_next_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.db");
        let db = open(&path).await;
        let id = reply(&db).await;
        db.track_live_reply(&id).await.unwrap();
        assert_eq!(outcome(&db, &id).await.as_deref(), Some(RUNNING_OUTCOME));
        // The process dies: its lock goes with it.
        drop(db);

        let db = open(&path).await;
        assert_eq!(outcome(&db, &id).await.as_deref(), Some("interrupted"));
        let (left,): (i64,) = sqlx::query_as("SELECT COUNT(*) FROM live_replies")
            .fetch_one(db.local_pool())
            .await
            .unwrap();
        assert_eq!(left, 0);
        let locks = std::fs::read_dir(live_dir(&path)).unwrap().count();
        assert_eq!(locks, 1, "only the open store's lock file is left");
    }

    #[tokio::test]
    async fn a_second_process_leaves_a_live_owners_replies_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.db");
        let first = open(&path).await;
        let id = reply(&first).await;
        first.track_live_reply(&id).await.unwrap();

        // Another store on the same file while the first still runs.
        let second = open(&path).await;
        assert_eq!(
            outcome(&second, &id).await.as_deref(),
            Some(RUNNING_OUTCOME)
        );

        drop(first);
        drop(second);
        let third = open(&path).await;
        assert_eq!(outcome(&third, &id).await.as_deref(), Some("interrupted"));
    }

    #[tokio::test]
    async fn a_released_reply_keeps_its_ending() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.db");
        let db = open(&path).await;
        let id = reply(&db).await;
        db.track_live_reply(&id).await.unwrap();
        db.set_message_outcome(&id, None).await.unwrap();
        db.release_live_reply(&id).await.unwrap();
        drop(db);

        let db = open(&path).await;
        assert_eq!(outcome(&db, &id).await, None);
    }

    #[tokio::test]
    async fn a_listed_reply_that_already_has_an_ending_keeps_it() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("data.db");
        let db = open(&path).await;
        let id = reply(&db).await;
        db.track_live_reply(&id).await.unwrap();
        // The turn wrote its ending, then died before dropping the entry.
        db.set_message_outcome(&id, Some("stopped")).await.unwrap();
        drop(db);

        let db = open(&path).await;
        assert_eq!(outcome(&db, &id).await.as_deref(), Some("stopped"));
    }
}
