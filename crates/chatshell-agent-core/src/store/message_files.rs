//! Files attached to messages (`files` + `message_attachments`), as the
//! mobile chats read and write them: a message's files in display order,
//! a whole conversation's at once, and the hashed rows sync ships as blobs.
//! The bytes live in each device's own storage; rows carry the local path
//! and the content hash peers fetch by.

use anyhow::Result;
use chrono::Utc;
use uuid::Uuid;

use super::Database;

/// One file attached to a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MessageFile {
    /// The attachment link's id (`message_attachments.id`).
    pub id: String,
    pub message_id: String,
    pub file_id: String,
    pub file_name: String,
    pub mime_type: String,
    pub file_size: i64,
    /// Where this device keeps the bytes; `None` when it holds none.
    pub storage_path: Option<String>,
    /// The bytes' BLAKE3 digest; `None` for a metadata-only row.
    pub content_hash: Option<String>,
}

/// A file to attach; the host already wrote its bytes (or holds none).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewMessageFile {
    /// Chosen by the host, which names the stored bytes after it.
    pub file_id: String,
    pub file_name: String,
    pub mime_type: String,
    pub file_size: i64,
    /// Empty when the bytes could not be stored.
    pub storage_path: String,
    pub content_hash: Option<String>,
}

/// A live file row with a content hash: a blob sync can ship.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HashedFile {
    pub file_id: String,
    pub storage_path: Option<String>,
    pub content_hash: String,
    pub file_size: i64,
}

/// An attachment that carries bytes somewhere, for blob prefetch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachmentRef {
    pub message_id: String,
    pub content_hash: String,
    pub file_size: i64,
}

const FILE_COLUMNS: &str = "ma.id, ma.message_id, f.id, f.file_name, f.mime_type, f.file_size, \
     NULLIF(f.storage_path, ''), f.content_hash";

type FileRow = (
    String,
    String,
    String,
    String,
    String,
    i64,
    Option<String>,
    Option<String>,
);

fn file(row: FileRow) -> MessageFile {
    let (id, message_id, file_id, file_name, mime_type, file_size, storage_path, content_hash) =
        row;
    MessageFile {
        id,
        message_id,
        file_id,
        file_name,
        mime_type,
        file_size,
        storage_path,
        content_hash,
    }
}

impl Database {
    /// The live files of a live message, in display order.
    pub async fn message_files(&self, message_id: &str) -> Result<Vec<MessageFile>> {
        let rows: Vec<FileRow> = sqlx::query_as(&format!(
            "SELECT {FILE_COLUMNS} FROM message_attachments AS ma \
             JOIN files AS f ON f.id = ma.attachment_id \
             JOIN messages AS m ON m.id = ma.message_id \
             WHERE ma.message_id = ? AND ma.deleted_at IS NULL AND f.deleted_at IS NULL \
               AND m.deleted_at IS NULL \
             ORDER BY ma.display_order, ma.created_at"
        ))
        .bind(message_id)
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok(rows.into_iter().map(file).collect())
    }

    /// The live files of every live message of a conversation, each
    /// message's in display order.
    pub async fn conversation_files(&self, conversation_id: &str) -> Result<Vec<MessageFile>> {
        let rows: Vec<FileRow> = sqlx::query_as(&format!(
            "SELECT {FILE_COLUMNS} FROM message_attachments AS ma \
             JOIN files AS f ON f.id = ma.attachment_id \
             JOIN messages AS m ON m.id = ma.message_id \
             WHERE m.conversation_id = ? AND ma.deleted_at IS NULL AND f.deleted_at IS NULL \
               AND m.deleted_at IS NULL \
             ORDER BY ma.message_id, ma.display_order, ma.created_at"
        ))
        .bind(conversation_id)
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok(rows.into_iter().map(file).collect())
    }

    /// Attach `files` to a live message, in order after its current files.
    /// One transaction; nothing is written for a deleted message.
    pub async fn attach_files(
        &self,
        message_id: &str,
        files: &[NewMessageFile],
    ) -> Result<Vec<MessageFile>> {
        let now = Utc::now().to_rfc3339();
        // Reads before it writes: take the write lock first (see
        // `ensure_participant`).
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let live: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM messages WHERE id = ? AND deleted_at IS NULL)",
        )
        .bind(message_id)
        .fetch_one(&mut *tx)
        .await?;
        if !live {
            anyhow::bail!("message {message_id} does not exist");
        }
        let first_order: i64 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(display_order) + 1, 0) FROM message_attachments \
             WHERE message_id = ? AND deleted_at IS NULL",
        )
        .bind(message_id)
        .fetch_one(&mut *tx)
        .await?;
        let mut stored = Vec::with_capacity(files.len());
        for (index, new) in files.iter().enumerate() {
            sqlx::query(
                "INSERT INTO files (id, file_name, file_size, mime_type, storage_path, \
                     content_hash, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            )
            .bind(&new.file_id)
            .bind(&new.file_name)
            .bind(new.file_size)
            .bind(&new.mime_type)
            .bind(&new.storage_path)
            .bind(&new.content_hash)
            .bind(&now)
            .bind(&now)
            .execute(&mut *tx)
            .await?;
            let link_id = Uuid::now_v7().to_string();
            sqlx::query(
                "INSERT INTO message_attachments (id, message_id, attachment_type, \
                     attachment_id, display_order, created_at, updated_at) \
                 VALUES (?, ?, 'file', ?, ?, ?, ?)",
            )
            .bind(&link_id)
            .bind(message_id)
            .bind(&new.file_id)
            .bind(first_order + index as i64)
            .bind(&now)
            .bind(&now)
            .execute(&mut *tx)
            .await?;
            stored.push(MessageFile {
                id: link_id,
                message_id: message_id.to_string(),
                file_id: new.file_id.clone(),
                file_name: new.file_name.clone(),
                mime_type: new.mime_type.clone(),
                file_size: new.file_size,
                storage_path: (!new.storage_path.is_empty()).then(|| new.storage_path.clone()),
                content_hash: new.content_hash.clone(),
            });
        }
        tx.commit().await?;
        Ok(stored)
    }

    /// Attach the live files of `source_id` to `target_id` as well, after
    /// the target's current files and in the source's order (desktop
    /// resend re-links the original's attachments the same way). The file
    /// rows and their bytes are shared, not copied. One transaction; nothing
    /// is written for a deleted target.
    pub async fn copy_message_files(
        &self,
        source_id: &str,
        target_id: &str,
    ) -> Result<Vec<MessageFile>> {
        let now = Utc::now().to_rfc3339();
        // Reads before it writes: take the write lock first (see
        // `ensure_participant`).
        let mut tx = self.pool.begin_with("BEGIN IMMEDIATE").await?;
        let live: bool = sqlx::query_scalar(
            "SELECT EXISTS (SELECT 1 FROM messages WHERE id = ? AND deleted_at IS NULL)",
        )
        .bind(target_id)
        .fetch_one(&mut *tx)
        .await?;
        if !live {
            anyhow::bail!("message {target_id} does not exist");
        }
        let sources: Vec<FileRow> = sqlx::query_as(&format!(
            "SELECT {FILE_COLUMNS} FROM message_attachments AS ma \
             JOIN files AS f ON f.id = ma.attachment_id \
             JOIN messages AS m ON m.id = ma.message_id \
             WHERE ma.message_id = ? AND ma.attachment_type = 'file' \
               AND ma.deleted_at IS NULL AND f.deleted_at IS NULL AND m.deleted_at IS NULL \
             ORDER BY ma.display_order, ma.created_at"
        ))
        .bind(source_id)
        .fetch_all(&mut *tx)
        .await?;
        let first_order: i64 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(display_order) + 1, 0) FROM message_attachments \
             WHERE message_id = ? AND deleted_at IS NULL",
        )
        .bind(target_id)
        .fetch_one(&mut *tx)
        .await?;
        let mut copied = Vec::with_capacity(sources.len());
        for (index, row) in sources.into_iter().enumerate() {
            let mut copy = file(row);
            let link_id = Uuid::now_v7().to_string();
            sqlx::query(
                "INSERT INTO message_attachments (id, message_id, attachment_type, \
                     attachment_id, display_order, created_at, updated_at) \
                 VALUES (?, ?, 'file', ?, ?, ?, ?)",
            )
            .bind(&link_id)
            .bind(target_id)
            .bind(&copy.file_id)
            .bind(first_order + index as i64)
            .bind(&now)
            .bind(&now)
            .execute(&mut *tx)
            .await?;
            copy.id = link_id;
            copy.message_id = target_id.to_string();
            copied.push(copy);
        }
        tx.commit().await?;
        Ok(copied)
    }

    /// Live file rows with a content hash (blob upload candidates).
    pub async fn hashed_files(&self) -> Result<Vec<HashedFile>> {
        let rows: Vec<(String, Option<String>, String, i64)> = sqlx::query_as(
            "SELECT id, NULLIF(storage_path, ''), content_hash, file_size FROM files \
             WHERE deleted_at IS NULL AND content_hash IS NOT NULL",
        )
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok(rows
            .into_iter()
            .map(
                |(file_id, storage_path, content_hash, file_size)| HashedFile {
                    file_id,
                    storage_path,
                    content_hash,
                    file_size,
                },
            )
            .collect())
    }

    /// A conversation's attachments that carry bytes somewhere, newest
    /// message first (blob prefetch order).
    pub async fn attachment_refs(&self, conversation_id: &str) -> Result<Vec<AttachmentRef>> {
        let rows: Vec<(String, String, i64)> = sqlx::query_as(
            "SELECT ma.message_id, f.content_hash, f.file_size \
             FROM message_attachments AS ma \
             JOIN files AS f ON f.id = ma.attachment_id \
             JOIN messages AS m ON m.id = ma.message_id \
             WHERE m.conversation_id = ? AND ma.deleted_at IS NULL AND f.deleted_at IS NULL \
               AND m.deleted_at IS NULL AND f.content_hash IS NOT NULL \
             ORDER BY m.created_at DESC, ma.display_order ASC",
        )
        .bind(conversation_id)
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok(rows
            .into_iter()
            .map(|(message_id, content_hash, file_size)| AttachmentRef {
                message_id,
                content_hash,
                file_size,
            })
            .collect())
    }

    /// Where this device now keeps a file's bytes (a fetched blob).
    pub async fn set_file_storage_path(&self, file_id: &str, storage_path: &str) -> Result<()> {
        sqlx::query("UPDATE files SET storage_path = ?, updated_at = ? WHERE id = ?")
            .bind(storage_path)
            .bind(Utc::now().to_rfc3339())
            .bind(file_id)
            .execute(self.pool.as_ref())
            .await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::models::{CreateConversationRequest, CreateMessageRequest};

    async fn message() -> (Database, tempfile::TempDir, String, String) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        let conversation = db
            .create_conversation(CreateConversationRequest {
                id: None,
                title: "c".into(),
            })
            .await
            .unwrap();
        let message = db
            .create_message(CreateMessageRequest {
                conversation_id: Some(conversation.id.clone()),
                parent_id: None,
                sender_type: "user".into(),
                sender_id: None,
                content: "see attached".into(),
                tokens: None,
            })
            .await
            .unwrap();
        (db, dir, conversation.id, message.id)
    }

    fn new_file(id: &str, path: &str, hash: Option<&str>) -> NewMessageFile {
        NewMessageFile {
            file_id: id.into(),
            file_name: format!("{id}.png"),
            mime_type: "image/png".into(),
            file_size: 10,
            storage_path: path.into(),
            content_hash: hash.map(str::to_string),
        }
    }

    #[tokio::test]
    async fn attached_files_read_back_in_order() {
        let (db, _dir, conversation, message) = message().await;
        let first = db
            .attach_files(
                &message,
                &[
                    new_file("f1", "/a/f1.png", Some("h1")),
                    new_file("f2", "", None),
                ],
            )
            .await
            .unwrap();
        db.attach_files(&message, &[new_file("f3", "/a/f3.png", Some("h3"))])
            .await
            .unwrap();

        let files = db.message_files(&message).await.unwrap();
        assert_eq!(
            files.iter().map(|f| f.file_id.as_str()).collect::<Vec<_>>(),
            ["f1", "f2", "f3"]
        );
        assert_eq!(files[0], first[0]);
        assert_eq!(files[1].storage_path, None, "a row without bytes");
        assert_eq!(db.conversation_files(&conversation).await.unwrap(), files);

        let hashed = db.hashed_files().await.unwrap();
        assert_eq!(hashed.len(), 2);
        let refs = db.attachment_refs(&conversation).await.unwrap();
        assert_eq!(
            refs.iter()
                .map(|r| r.content_hash.as_str())
                .collect::<Vec<_>>(),
            ["h1", "h3"]
        );

        db.set_file_storage_path("f2", "/b/f2.png").await.unwrap();
        assert_eq!(
            db.message_files(&message).await.unwrap()[1]
                .storage_path
                .as_deref(),
            Some("/b/f2.png")
        );
    }

    #[tokio::test]
    async fn copied_files_share_the_source_rows_in_order() {
        let (db, _dir, conversation, source) = message().await;
        db.attach_files(
            &source,
            &[
                new_file("f1", "/a/f1.png", Some("h1")),
                new_file("f2", "/a/f2.png", Some("h2")),
            ],
        )
        .await
        .unwrap();
        let target = db
            .create_message(CreateMessageRequest {
                conversation_id: Some(conversation.clone()),
                parent_id: None,
                sender_type: "user".into(),
                sender_id: None,
                content: "see attached".into(),
                tokens: None,
            })
            .await
            .unwrap()
            .id;

        let copied = db.copy_message_files(&source, &target).await.unwrap();
        let files = db.message_files(&target).await.unwrap();
        assert_eq!(copied, files);
        assert_eq!(
            files.iter().map(|f| f.file_id.as_str()).collect::<Vec<_>>(),
            ["f1", "f2"]
        );
        assert!(files.iter().all(|f| f.message_id == target));
        assert_eq!(files[0].storage_path.as_deref(), Some("/a/f1.png"));
        assert_eq!(db.message_files(&source).await.unwrap().len(), 2);
        // One file row each, linked twice: one blob per hash.
        assert_eq!(db.hashed_files().await.unwrap().len(), 2);

        db.delete_conversation(&conversation).await.unwrap();
        assert!(db.copy_message_files(&source, &target).await.is_err());
    }

    #[tokio::test]
    async fn a_deleted_message_takes_no_files_and_hides_its_own() {
        let (db, _dir, conversation, message) = message().await;
        db.attach_files(&message, &[new_file("f1", "/a", Some("h1"))])
            .await
            .unwrap();
        db.delete_conversation(&conversation).await.unwrap();

        assert!(db.message_files(&message).await.unwrap().is_empty());
        assert!(
            db.conversation_files(&conversation)
                .await
                .unwrap()
                .is_empty()
        );
        assert!(
            db.attach_files(&message, &[new_file("f2", "/a", None)])
                .await
                .is_err()
        );
    }
}
