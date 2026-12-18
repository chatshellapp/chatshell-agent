use anyhow::Result;
use chrono::Utc;
use sqlx::Row;
use uuid::Uuid;

use super::Database;
use crate::store::models::{CreateFileAttachmentRequest, FileAttachment, UserAttachment};

/// A file to store and attach to a message, for
/// [`Database::store_message_file`].
#[derive(Debug, Clone, Copy)]
pub struct MessageFileBytes<'a> {
    pub message_id: &'a str,
    pub file_name: &'a str,
    pub mime_type: &'a str,
    /// Extension of the stored copy (`files/<hash>.<ext>`).
    pub ext: &'a str,
    /// The stored representation (raw bytes, or UTF-8 text).
    pub bytes: &'a [u8],
    pub display_order: Option<i32>,
}

/// What a stored attachment holds, read back for a new request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StoredContent {
    /// Image bytes.
    Image(Vec<u8>),
    /// A binary document (PDF, Office, video) with its text layer (PDFs
    /// only; empty otherwise; the read tool parses the rest).
    Document { text: String, bytes: Vec<u8> },
    /// Text content (code, markdown, extracted PDF text).
    Text(String),
}

/// How a stored attachment is read back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoredKind {
    Image,
    /// Raw container bytes (Office documents, videos).
    BinaryDocument,
    /// Original PDF bytes; the text layer is extracted again.
    Pdf,
    /// Text content (code, markdown, extracted PDF text stored as `.txt`).
    Text,
}

/// The kind of a stored attachment, by MIME type and stored extension.
pub fn stored_kind(mime_type: &str, storage_path: &str) -> StoredKind {
    if mime_type.to_ascii_lowercase().starts_with("image/") {
        return StoredKind::Image;
    }
    let ext = std::path::Path::new(storage_path)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if crate::office::is_office_extension(&ext) || crate::video::is_video_extension(&ext) {
        StoredKind::BinaryDocument
    } else if ext == "pdf" {
        StoredKind::Pdf
    } else {
        StoredKind::Text
    }
}

/// One attachment of a stored message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredAttachment {
    pub file_name: String,
    pub mime_type: String,
    /// Attachments-relative storage path.
    pub storage_path: String,
    pub content: StoredContent,
}

/// Why a generated-image data URL could not be read.
#[derive(Debug, thiserror::Error)]
pub enum ImageDataUrlError {
    #[error("not a data URL")]
    MissingPrefix,
    #[error("data URL has no payload separator")]
    MissingComma,
    #[error("data URL payload is not base64: {0}")]
    Decode(#[from] base64::DecodeError),
}

/// Parse a `data:<mime>;base64,<payload>` URL into its MIME type and decoded
/// bytes. The MIME type defaults to `image/png` when the header is empty.
pub fn parse_image_data_url(data_url: &str) -> Result<(String, Vec<u8>), ImageDataUrlError> {
    let rest = data_url
        .strip_prefix("data:")
        .ok_or(ImageDataUrlError::MissingPrefix)?;
    let (header, payload) = rest
        .split_once(',')
        .ok_or(ImageDataUrlError::MissingComma)?;
    let mime_type = match header.split(';').next() {
        Some(mime) if !mime.is_empty() => mime.to_string(),
        _ => "image/png".to_string(),
    };
    let bytes = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, payload)?;
    Ok((mime_type, bytes))
}

impl Database {
    // File Attachment operations
    pub async fn create_file_attachment(
        &self,
        req: CreateFileAttachmentRequest,
    ) -> Result<FileAttachment> {
        let id = Uuid::now_v7().to_string();
        let now = Utc::now().to_rfc3339();

        sqlx::query(
            "INSERT INTO files (id, file_name, file_size, mime_type, storage_path, content_hash, created_at, updated_at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        )
        .bind(&id)
        .bind(&req.file_name)
        .bind(req.file_size)
        .bind(&req.mime_type)
        .bind(&req.storage_path)
        .bind(&req.content_hash)
        .bind(&now)
        .bind(&now)
        .execute(self.pool.as_ref())
        .await?;

        self.get_file_attachment(&id).await
    }

    pub async fn get_file_attachment(&self, id: &str) -> Result<FileAttachment> {
        let row = sqlx::query(
            "SELECT id, file_name, file_size, mime_type, storage_path, content_hash, created_at
             FROM files WHERE files.deleted_at IS NULL AND id = ?",
        )
        .bind(id)
        .fetch_optional(self.pool.as_ref())
        .await?
        .ok_or_else(|| anyhow::anyhow!("File attachment not found"))?;

        Ok(FileAttachment {
            id: row.get("id"),
            file_name: row.get("file_name"),
            file_size: row.get("file_size"),
            mime_type: row.get("mime_type"),
            storage_path: row.get("storage_path"),
            content_hash: row.get("content_hash"),
            created_at: row.get("created_at"),
        })
    }

    pub async fn find_file_by_hash(&self, content_hash: &str) -> Result<Option<FileAttachment>> {
        let row = sqlx::query(
            "SELECT id, file_name, file_size, mime_type, storage_path, content_hash, created_at
             FROM files WHERE files.deleted_at IS NULL AND content_hash = ? LIMIT 1",
        )
        .bind(content_hash)
        .fetch_optional(self.pool.as_ref())
        .await?;

        match row {
            Some(row) => Ok(Some(FileAttachment {
                id: row.get("id"),
                file_name: row.get("file_name"),
                file_size: row.get("file_size"),
                mime_type: row.get("mime_type"),
                storage_path: row.get("storage_path"),
                content_hash: row.get("content_hash"),
                created_at: row.get("created_at"),
            })),
            None => Ok(None),
        }
    }

    // Message Attachment Link operations (files only)
    pub async fn link_message_attachment(
        &self,
        message_id: &str,
        attachment_id: &str,
        display_order: Option<i32>,
    ) -> Result<()> {
        let id = Uuid::now_v7().to_string();
        let now = Utc::now().to_rfc3339();
        let order = display_order.unwrap_or(0);

        sqlx::query(
            "INSERT OR IGNORE INTO message_attachments
             (id, message_id, attachment_type, attachment_id, display_order, created_at)
             VALUES (?, ?, 'file', ?, ?, ?)",
        )
        .bind(&id)
        .bind(message_id)
        .bind(attachment_id)
        .bind(order)
        .bind(&now)
        .execute(self.pool.as_ref())
        .await?;

        Ok(())
    }

    /// Store a file and attach it to a message. Content already stored
    /// under the same BLAKE3 hash is reused; otherwise `write` puts the
    /// bytes at their attachments-relative path (`files/<hash>.<ext>`), and
    /// `remove` deletes them again when the record cannot be created.
    pub async fn store_message_file(
        &self,
        file: MessageFileBytes<'_>,
        write: impl Fn(&str, &[u8]) -> Result<()>,
        remove: impl Fn(&str),
    ) -> Result<FileAttachment> {
        let content_hash = crate::blob_sync::blob_hash(file.bytes);
        let (storage_path, written) = match self.find_file_by_hash(&content_hash).await {
            Ok(Some(existing)) => (existing.storage_path, false),
            _ => {
                let path = crate::blob_sync::file_storage_path(&content_hash, file.ext);
                write(&path, file.bytes)?;
                (path, true)
            }
        };
        let record = self
            .create_file_attachment(CreateFileAttachmentRequest {
                file_name: file.file_name.to_string(),
                file_size: file.bytes.len() as i64,
                mime_type: file.mime_type.to_string(),
                storage_path: storage_path.clone(),
                content_hash,
            })
            .await;
        let record = match record {
            Ok(record) => record,
            Err(e) => {
                if written {
                    remove(&storage_path);
                }
                return Err(e);
            }
        };
        self.link_message_attachment(file.message_id, &record.id, file.display_order)
            .await?;
        Ok(record)
    }

    /// Store a model's generated images (`data:` URLs) as file attachments
    /// of `message_id`, in order (see [`Self::store_message_file`]). An
    /// image that fails is logged and skipped. Returns how many were linked.
    pub async fn save_generated_images(
        &self,
        message_id: &str,
        images: &[String],
        write: impl Fn(&str, &[u8]) -> Result<()>,
    ) -> usize {
        let mut saved = 0;
        for (i, data_url) in images.iter().enumerate() {
            let n = i + 1;
            let (mime_type, bytes) = match parse_image_data_url(data_url) {
                Ok(parsed) => parsed,
                Err(e) => {
                    tracing::error!("Generated image {n} skipped: {e}");
                    continue;
                }
            };
            let ext = crate::link_attachments::extension_for_content_type(&mime_type);
            let file_name = format!("generated-image-{n}.{ext}");
            let stored = self
                .store_message_file(
                    MessageFileBytes {
                        message_id,
                        file_name: &file_name,
                        mime_type: &mime_type,
                        ext,
                        bytes: &bytes,
                        display_order: Some(i as i32),
                    },
                    &write,
                    |_| {},
                )
                .await;
            match stored {
                Ok(file) => {
                    tracing::info!(
                        "Saved generated image attachment: {file_name} -> {}",
                        file.id
                    );
                    saved += 1;
                }
                Err(e) => tracing::error!("Failed to save generated image {n}: {e:#}"),
            }
        }
        saved
    }

    /// Read back the attachments of `message_id` from `attachments_dir`,
    /// in display order. Files whose bytes are missing on this device (not
    /// yet fetched by sync) are skipped with a warning.
    pub async fn read_message_attachments(
        &self,
        attachments_dir: &std::path::Path,
        message_id: &str,
    ) -> Result<Vec<StoredAttachment>> {
        let mut out = Vec::new();
        for attachment in self.get_message_attachments(message_id).await? {
            let UserAttachment::File(file) = attachment;
            let path = attachments_dir.join(&file.storage_path);
            let content = match stored_kind(&file.mime_type, &file.storage_path) {
                StoredKind::Image => std::fs::read(&path).map(StoredContent::Image),
                StoredKind::BinaryDocument => {
                    std::fs::read(&path).map(|bytes| StoredContent::Document {
                        text: String::new(),
                        bytes,
                    })
                }
                StoredKind::Pdf => std::fs::read(&path).map(|bytes| StoredContent::Document {
                    text: crate::pdf_text::extract_pdf_text(&bytes).unwrap_or_default(),
                    bytes,
                }),
                StoredKind::Text => std::fs::read_to_string(&path).map(StoredContent::Text),
            };
            match content {
                Ok(content) => out.push(StoredAttachment {
                    file_name: file.file_name,
                    mime_type: file.mime_type,
                    storage_path: file.storage_path,
                    content,
                }),
                Err(e) => tracing::warn!(
                    "Attachment {} is not available locally ({e}); continuing without it",
                    file.file_name
                ),
            }
        }
        Ok(out)
    }

    pub async fn get_message_attachments(&self, message_id: &str) -> Result<Vec<UserAttachment>> {
        let rows = sqlx::query(
            "SELECT attachment_id, display_order
             FROM message_attachments
             WHERE message_attachments.deleted_at IS NULL AND message_id = ?
             ORDER BY display_order, created_at",
        )
        .bind(message_id)
        .fetch_all(self.pool.as_ref())
        .await?;

        let mut attachments = Vec::new();
        for row in rows {
            let attachment_id: String = row.get("attachment_id");

            if let Ok(file) = self.get_file_attachment(&attachment_id).await {
                attachments.push(UserAttachment::File(file));
            }
        }

        Ok(attachments)
    }

    /// Attachments for several messages in one query. Used by the LLM
    /// projection, which needs a manifest for every historical user turn.
    pub async fn get_message_attachments_batch(
        &self,
        message_ids: &[String],
    ) -> Result<std::collections::HashMap<String, Vec<UserAttachment>>> {
        let mut by_message: std::collections::HashMap<String, Vec<UserAttachment>> =
            std::collections::HashMap::new();
        // Keep the IN list below SQLite's bound-parameter limit.
        for chunk in message_ids.chunks(800) {
            let placeholders = vec!["?"; chunk.len()].join(",");
            let sql = format!(
                "SELECT ma.message_id, f.id, f.file_name, f.file_size, f.mime_type,
                        f.storage_path, f.content_hash, f.created_at
                 FROM message_attachments ma
                 JOIN files f ON f.id = ma.attachment_id
                 WHERE ma.deleted_at IS NULL AND f.deleted_at IS NULL
                   AND ma.message_id IN ({placeholders})
                 ORDER BY ma.message_id, ma.display_order, ma.created_at"
            );
            let mut query = sqlx::query(&sql);
            for id in chunk {
                query = query.bind(id);
            }
            let rows = query.fetch_all(self.pool.as_ref()).await?;
            for row in rows {
                let message_id: String = row.get("message_id");
                let attachment = FileAttachment {
                    id: row.get("id"),
                    file_name: row.get("file_name"),
                    file_size: row.get("file_size"),
                    mime_type: row.get("mime_type"),
                    storage_path: row.get("storage_path"),
                    content_hash: row.get("content_hash"),
                    created_at: row.get("created_at"),
                };
                by_message
                    .entry(message_id)
                    .or_default()
                    .push(UserAttachment::File(attachment));
            }
        }
        Ok(by_message)
    }

    /// Storage paths of every live file attached to a message of
    /// `conversation_id` (user attachments and saved assistant images).
    /// Backs the read tool's `attachment://` grant: a conversation may only
    /// read its own attachments.
    pub async fn conversation_attachment_storage_paths(
        &self,
        conversation_id: &str,
    ) -> Result<Vec<String>> {
        let rows = sqlx::query_scalar::<_, String>(
            "SELECT DISTINCT f.storage_path
             FROM files f
             JOIN message_attachments ma ON ma.attachment_id = f.id
             JOIN messages m ON m.id = ma.message_id
             WHERE f.deleted_at IS NULL AND ma.deleted_at IS NULL
               AND m.deleted_at IS NULL AND m.conversation_id = ?",
        )
        .bind(conversation_id)
        .fetch_all(self.pool.as_ref())
        .await?;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::models::CreateMessageRequest;

    #[test]
    fn parse_image_data_url_reads_mime_and_bytes() {
        let (mime, bytes) = parse_image_data_url("data:image/png;base64,aGVsbG8=").unwrap();
        assert_eq!(
            (mime.as_str(), bytes.as_slice()),
            ("image/png", &b"hello"[..])
        );
        let (mime, _) = parse_image_data_url("data:image/gif,R0lGODlh").unwrap();
        assert_eq!(mime, "image/gif");
        let (mime, _) = parse_image_data_url("data:;base64,eA==").unwrap();
        assert_eq!(mime, "image/png");
        assert!(matches!(
            parse_image_data_url("https://x/y.png"),
            Err(ImageDataUrlError::MissingPrefix)
        ));
        assert!(matches!(
            parse_image_data_url("data:image/png;base64"),
            Err(ImageDataUrlError::MissingComma)
        ));
        assert!(matches!(
            parse_image_data_url("data:image/png;base64,!!"),
            Err(ImageDataUrlError::Decode(_))
        ));
    }

    #[tokio::test]
    async fn store_message_file_dedups_and_cleans_up() {
        let (db, _dir) = test_db().await;
        let msg = message(&db, "hi").await;
        let writes = std::sync::Mutex::new(0);
        let file = |name: &'static str| MessageFileBytes {
            message_id: &msg,
            file_name: name,
            mime_type: "text/plain",
            ext: ".txt",
            bytes: b"same text",
            display_order: None,
        };
        let write = |_: &str, _: &[u8]| {
            *writes.lock().unwrap() += 1;
            Ok(())
        };
        let a = db
            .store_message_file(file("a.txt"), write, |_| {})
            .await
            .unwrap();
        let b = db
            .store_message_file(file("b.txt"), write, |_| {})
            .await
            .unwrap();
        assert_eq!(
            *writes.lock().unwrap(),
            1,
            "the second copy reuses the stored bytes"
        );
        assert_eq!(a.storage_path, b.storage_path);
        assert!(a.storage_path.starts_with("files/") && a.storage_path.ends_with(".txt"));
        assert_eq!(db.get_message_attachments(&msg).await.unwrap().len(), 2);

        // A failed write stores nothing.
        let failed = db
            .store_message_file(
                MessageFileBytes {
                    bytes: b"other",
                    ..file("c.txt")
                },
                |_, _| anyhow::bail!("disk full"),
                |_| panic!("nothing was written"),
            )
            .await;
        assert!(failed.is_err());
        assert_eq!(db.get_message_attachments(&msg).await.unwrap().len(), 2);
    }

    #[test]
    fn stored_attachments_reenter_by_kind() {
        assert_eq!(stored_kind("image/png", "files/a.png"), StoredKind::Image);
        assert_eq!(
            stored_kind(
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "files/a.docx"
            ),
            StoredKind::BinaryDocument
        );
        // Text-only PDFs persist as `.txt`; PDFs with bytes as `.pdf`.
        assert_eq!(
            stored_kind("application/pdf", "files/a.txt"),
            StoredKind::Text
        );
        assert_eq!(
            stored_kind("application/pdf", "files/a.pdf"),
            StoredKind::Pdf
        );
        assert_eq!(stored_kind("text/markdown", "files/a.md"), StoredKind::Text);
        assert_eq!(
            stored_kind("video/mp4", "files/a.mp4"),
            StoredKind::BinaryDocument
        );
    }

    #[tokio::test]
    async fn read_message_attachments_reads_kinds_and_skips_missing() {
        let (db, dir) = test_db().await;
        let msg = message(&db, "files").await;
        let root = dir.path().join("attachments");
        let write = |path: &str, bytes: &[u8]| {
            let full = root.join(path);
            std::fs::create_dir_all(full.parent().unwrap())?;
            std::fs::write(full, bytes)?;
            Ok(())
        };
        for (name, mime, ext, bytes) in [
            ("a.png", "image/png", "png", &b"\x89PNG"[..]),
            ("notes.md", "text/markdown", "md", &b"# notes"[..]),
            ("deck.pptx", "application/octet-stream", "pptx", &b"PK"[..]),
        ] {
            db.store_message_file(
                MessageFileBytes {
                    message_id: &msg,
                    file_name: name,
                    mime_type: mime,
                    ext,
                    bytes,
                    display_order: None,
                },
                write,
                |_| {},
            )
            .await
            .unwrap();
        }
        std::fs::remove_file(root.join(crate::blob_sync::file_storage_path(
            &crate::blob_sync::blob_hash(b"PK"),
            "pptx",
        )))
        .unwrap();
        let read = db.read_message_attachments(&root, &msg).await.unwrap();
        assert_eq!(read.len(), 2, "the missing pptx is skipped");
        assert_eq!(read[0].content, StoredContent::Image(b"\x89PNG".to_vec()));
        assert_eq!(read[1].content, StoredContent::Text("# notes".into()));
    }

    #[tokio::test]
    async fn save_generated_images_writes_once_and_links_in_order() {
        let (db, _dir) = test_db().await;
        let msg = message(&db, "here").await;
        let written = std::sync::Mutex::new(Vec::new());
        let images = vec![
            "data:image/png;base64,aGVsbG8=".to_string(),
            "not a data url".to_string(),
            "data:image/png;base64,aGVsbG8=".to_string(),
        ];
        let saved = db
            .save_generated_images(&msg, &images, |path, bytes| {
                written
                    .lock()
                    .unwrap()
                    .push((path.to_string(), bytes.to_vec()));
                Ok(())
            })
            .await;
        assert_eq!(saved, 2);
        let written = written.into_inner().unwrap();
        assert_eq!(written.len(), 1, "same bytes are stored once");
        assert!(written[0].0.starts_with("files/") && written[0].0.ends_with(".png"));
        let linked = db.get_message_attachments(&msg).await.unwrap();
        assert_eq!(linked.len(), 2);
    }

    async fn test_db() -> (Database, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        (db, dir)
    }

    async fn message(db: &Database, content: &str) -> String {
        db.create_message(CreateMessageRequest {
            conversation_id: None,
            parent_id: None,
            sender_type: "user".to_string(),
            sender_id: None,
            content: content.to_string(),
            tokens: None,
        })
        .await
        .unwrap()
        .id
    }

    async fn file(db: &Database, name: &str, hash: &str) -> String {
        db.create_file_attachment(CreateFileAttachmentRequest {
            file_name: name.to_string(),
            file_size: 4,
            mime_type: "text/plain".to_string(),
            storage_path: format!("files/{hash}.txt"),
            content_hash: hash.to_string(),
        })
        .await
        .unwrap()
        .id
    }

    #[tokio::test]
    async fn batch_attachments_group_by_message() {
        let (db, _dir) = test_db().await;
        let m1 = message(&db, "one").await;
        let m2 = message(&db, "two").await;
        let f1 = file(&db, "a.txt", "h1").await;
        let f2 = file(&db, "b.txt", "h2").await;

        db.link_message_attachment(&m1, &f1, Some(0)).await.unwrap();
        db.link_message_attachment(&m2, &f2, Some(0)).await.unwrap();

        let map = db
            .get_message_attachments_batch(&[m1.clone(), m2.clone()])
            .await
            .unwrap();
        assert_eq!(map.len(), 2);
        assert_eq!(map[&m1].len(), 1);
        assert_eq!(map[&m2].len(), 1);
        assert!(
            db.get_message_attachments_batch(&[])
                .await
                .unwrap()
                .is_empty()
        );
    }
}
