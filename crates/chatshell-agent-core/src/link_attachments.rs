//! Web pages the user attaches to a message ("attach a web page"), for
//! every host (moved from desktop's `url_processing`).
//!
//! An attached link is fetched through [`crate::web_fetch_chain`] when the
//! message is sent, stored as a `fetch_results` row (`source_type =
//! "user_link"`) whose content lives at `<root>/fetch/<blake3>.<ext>`, and
//! linked to the message through `message_contexts`. The same content is
//! reused, not fetched again, when the message is resent or its reply is
//! regenerated. The page text reaches the model appended to the user's
//! message ([`project_links`]); earlier turns do not replay it.
//!
//! `root` is the host's attachments directory: desktop's
//! `<app data>/attachments`, the mobile apps' attachment root. Stored paths
//! are relative to it, so rows written on one device resolve on another.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use futures::StreamExt;

use crate::store::Database;
use crate::store::models::{ContextType, CreateFetchResultRequest, FetchResult};
use crate::web_fetch::{FetchedWebResource, WebFetchMetadata};
use crate::web_fetch_chain::{FetchOptions, PageRenderer, fetch_resources_unordered};

/// `fetch_results.source_type` of a link the user attached.
pub const USER_LINK_SOURCE: &str = "user_link";

/// Subdirectory of the attachments root that holds fetched pages.
pub const FETCH_DIR: &str = "fetch";

/// Largest number of links fetched at once (the mobile renderers share one
/// WebView, so a wider fan-out only queues loads).
pub const MAX_CONCURRENT_LINKS: usize = crate::web_fetch_chain::MAX_CONCURRENT_FETCHES;

/// Progress of [`attach_links`], for the host's attachment chips.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinkEvent {
    /// New links started fetching (none when only reusing stored pages).
    Started { urls: Vec<String> },
    /// A page is stored and linked to the message.
    Attached { attachment_id: String, url: String },
    /// Every link is done; `attachment_ids` are the linked rows in order of
    /// completion.
    Finished { attachment_ids: Vec<String> },
}

/// Receives [`LinkEvent`]s; called on the fetching task.
pub type LinkListener = Arc<dyn Fn(LinkEvent) + Send + Sync>;

/// What [`attach_links`] produced.
#[derive(Debug, Clone, Default)]
pub struct AttachedLinks {
    /// Every page, failed ones included (they tell the model why).
    pub resources: Vec<FetchedWebResource>,
    /// The `fetch_results` rows linked to the message.
    pub attachment_ids: Vec<String>,
}

/// BLAKE3 hex digest of page content: the dedup key and file name.
pub fn content_hash(content: &str) -> String {
    blake3::hash(content.as_bytes()).to_hex().to_string()
}

/// File extension for a stored content type.
pub fn extension_for_content_type(content_type: &str) -> &'static str {
    match content_type {
        "text/markdown" => "md",
        "text/plain" => "txt",
        "text/html" => "html",
        "application/json" => "json",
        "application/pdf" => "pdf",
        "image/png" => "png",
        "image/jpeg" => "jpg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => "bin",
    }
}

/// Storage path, relative to the attachments root, of a fetched page.
pub fn fetch_storage_path(content_hash: &str, content_type: &str) -> String {
    format!(
        "{FETCH_DIR}/{content_hash}.{}",
        extension_for_content_type(content_type)
    )
}

/// Absolute path of a stored row. A path that is already absolute (an
/// older iOS-authored row) is kept as it is.
fn resolve(root: &Path, storage_path: &str) -> PathBuf {
    let path = Path::new(storage_path);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        root.join(path)
    }
}

/// Rebuild the fetched resource of a stored row from disk. `None` when its
/// content is not on this device (not fetched yet, or deleted).
pub fn resource_from_row(root: &Path, row: &FetchResult) -> Option<FetchedWebResource> {
    let content = match std::fs::read_to_string(resolve(root, &row.storage_path)) {
        Ok(content) => content,
        Err(e) => {
            tracing::warn!(
                "link attachments: content of {} ({}) is not readable: {e}",
                row.id,
                row.storage_path
            );
            return None;
        }
    };
    let headings = row
        .headings
        .as_deref()
        .and_then(|h| serde_json::from_str(h).ok())
        .unwrap_or_default();
    Some(FetchedWebResource {
        url: row.url.clone(),
        title: row.title.clone(),
        description: row.description.clone(),
        mime_type: row
            .original_mime
            .clone()
            .unwrap_or_else(|| row.content_type.clone()),
        content_format: row.content_type.clone(),
        content,
        extraction_error: if row.status == "failed" {
            row.error.clone()
        } else {
            None
        },
        metadata: WebFetchMetadata {
            keywords: row.keywords.clone(),
            headings,
            fetched_at: row.updated_at.clone(),
            original_length: row.original_size.and_then(|s| usize::try_from(s).ok()),
            truncated: false,
            favicon_url: row.favicon_url.clone(),
            tier: None,
            escalated: false,
            partial: false,
        },
    })
}

/// The pages already linked to `message_id`, in display order: what a
/// regenerate projects again instead of fetching.
pub async fn message_links(
    db: &Database,
    root: &Path,
    message_id: &str,
) -> Vec<FetchedWebResource> {
    match db.get_fetch_results_by_message(message_id).await {
        Ok(rows) => rows
            .iter()
            .filter_map(|row| resource_from_row(root, row))
            .collect(),
        Err(e) => {
            tracing::error!("link attachments: loading the pages of {message_id} failed: {e}");
            Vec::new()
        }
    }
}

/// Link stored pages to `message_id` without fetching them again (resend:
/// the model sees what the user attached even if the page has changed).
async fn reuse(
    db: &Database,
    root: &Path,
    ids: &[String],
    message_id: &str,
    listener: &LinkListener,
    out: &mut AttachedLinks,
) {
    for id in ids {
        let row = match db.get_fetch_result(id).await {
            Ok(row) => row,
            Err(e) => {
                tracing::error!("link attachments: stored page {id} is gone: {e}");
                continue;
            }
        };
        let Some(resource) = resource_from_row(root, &row) else {
            continue;
        };
        if let Err(e) = db
            .link_message_context(message_id, ContextType::FetchResult, &row.id, None)
            .await
        {
            tracing::error!("link attachments: linking stored page {id} failed: {e}");
            continue;
        }
        listener(LinkEvent::Attached {
            attachment_id: row.id.clone(),
            url: row.url.clone(),
        });
        out.attachment_ids.push(row.id);
        out.resources.push(resource);
    }
}

/// Store one fetched page (or reuse a row with the same content) and link
/// it to the message. Returns the linked row's id.
async fn store(
    db: &Database,
    root: &Path,
    resource: &FetchedWebResource,
    message_id: &str,
) -> anyhow::Result<String> {
    let hash = content_hash(&resource.content);
    if let Some(existing) = db.find_fetch_by_hash(&hash).await? {
        // The row's file may be missing on this device (a synced row whose
        // content never arrived): write it back so the row resolves.
        let path = resolve(root, &existing.storage_path);
        if !path.exists() {
            write(&path, &resource.content)?;
        }
        db.link_message_context(message_id, ContextType::FetchResult, &existing.id, None)
            .await?;
        return Ok(existing.id);
    }

    let storage_path = fetch_storage_path(&hash, &resource.content_format);
    let path = root.join(&storage_path);
    write(&path, &resource.content)?;
    let created = db
        .create_fetch_result(CreateFetchResultRequest {
            source_type: Some(USER_LINK_SOURCE.to_string()),
            source_id: None,
            url: resource.url.clone(),
            title: resource.title.clone(),
            description: resource.description.clone(),
            storage_path,
            content_type: resource.content_format.clone(),
            original_mime: Some(resource.mime_type.clone()),
            status: Some(
                if resource.extraction_error.is_some() {
                    "failed"
                } else {
                    "success"
                }
                .to_string(),
            ),
            error: resource.extraction_error.clone(),
            keywords: resource.metadata.keywords.clone(),
            headings: serde_json::to_string(&resource.metadata.headings).ok(),
            original_size: resource.metadata.original_length.map(|l| l as i64),
            processed_size: Some(resource.content.len() as i64),
            favicon_url: resource.metadata.favicon_url.clone(),
            content_hash: Some(hash),
        })
        .await;
    let row = match created {
        Ok(row) => row,
        Err(e) => {
            let _ = std::fs::remove_file(&path);
            return Err(e);
        }
    };
    db.link_message_context(message_id, ContextType::FetchResult, &row.id, None)
        .await?;
    Ok(row.id)
}

fn write(path: &Path, content: &str) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, content)?;
    Ok(())
}

/// Attach web pages to `message_id`: link the stored pages `reuse_ids`
/// first, then fetch `urls` through the chain `options` and `renderers`
/// describe, storing and linking each as it completes. A page that failed
/// to fetch is still returned (the model is told why) and still stored.
#[allow(clippy::too_many_arguments)]
pub async fn attach_links(
    db: &Database,
    root: &Path,
    message_id: &str,
    urls: &[String],
    reuse_ids: &[String],
    options: FetchOptions,
    renderers: Vec<Arc<dyn PageRenderer>>,
    listener: LinkListener,
) -> AttachedLinks {
    let mut out = AttachedLinks::default();
    reuse(db, root, reuse_ids, message_id, &listener, &mut out).await;

    let urls: Vec<String> = dedup(urls);
    if urls.is_empty() {
        if !reuse_ids.is_empty() {
            listener(LinkEvent::Finished {
                attachment_ids: out.attachment_ids.clone(),
            });
        }
        return out;
    }

    listener(LinkEvent::Started { urls: urls.clone() });
    let mut pages = fetch_resources_unordered(urls, options, renderers, MAX_CONCURRENT_LINKS);
    while let Some(resource) = pages.next().await {
        match store(db, root, &resource, message_id).await {
            Ok(id) => {
                listener(LinkEvent::Attached {
                    attachment_id: id.clone(),
                    url: resource.url.clone(),
                });
                out.attachment_ids.push(id);
            }
            Err(e) => {
                tracing::error!("link attachments: storing {} failed: {e}", resource.url);
            }
        }
        out.resources.push(resource);
    }
    listener(LinkEvent::Finished {
        attachment_ids: out.attachment_ids.clone(),
    });
    out
}

/// Trimmed, non-empty links in order, each once.
fn dedup(urls: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    urls.iter()
        .map(|u| u.trim().to_string())
        .filter(|u| !u.is_empty() && seen.insert(u.clone()))
        .collect()
}

/// The user's text with the attached pages appended, as the model receives
/// it: each page's content, or a note naming why it could not be fetched.
pub fn project_links(text: &str, resources: &[FetchedWebResource]) -> String {
    let mut content = text.to_string();
    for resource in resources {
        match &resource.extraction_error {
            Some(error) => content.push_str(&format!(
                "\n\n---\n**Note:** Could not fetch content from {}: {}",
                resource.url, error
            )),
            None => content.push_str(&format!(
                "\n\n---\n**Content from {}:**\n\n{}",
                resource.url,
                resource.content.trim()
            )),
        }
    }
    content
}

/// Whether `text` is a link a user can attach: an absolute `http`/`https`
/// URL with a host.
pub fn is_attachable_link(text: &str) -> bool {
    url::Url::parse(text.trim())
        .map(|u| matches!(u.scheme(), "http" | "https") && u.host_str().is_some())
        .unwrap_or(false)
}

/// A typed link made attachable: trimmed, `https://` added when no scheme
/// was given. `None` when it still is not a web link.
pub fn normalize_link(text: &str) -> Option<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return None;
    }
    let candidate = if trimmed.contains("://") {
        trimmed.to_string()
    } else {
        format!("https://{trimmed}")
    };
    is_attachable_link(&candidate).then_some(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::models::{CreateConversationRequest, CreateMessageRequest};
    use futures::future::BoxFuture;
    use std::sync::Mutex;

    async fn test_db() -> (Database, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        (db, dir)
    }

    async fn message(db: &Database) -> String {
        let conversation = db
            .create_conversation(CreateConversationRequest {
                id: None,
                title: "t".into(),
            })
            .await
            .unwrap();
        db.create_message(CreateMessageRequest {
            conversation_id: Some(conversation.id),
            parent_id: None,
            sender_type: "user".into(),
            sender_id: None,
            content: "look".into(),
            tokens: None,
        })
        .await
        .unwrap()
        .id
    }

    /// Renders every URL as a fixed page.
    struct Fixed(&'static str);
    impl PageRenderer for Fixed {
        fn render(
            &self,
            url: String,
            _max_chars: Option<usize>,
        ) -> BoxFuture<'static, FetchedWebResource> {
            let body = self.0;
            Box::pin(async move {
                FetchedWebResource {
                    url,
                    title: Some("Page".into()),
                    description: None,
                    mime_type: "text/html".into(),
                    content_format: "text/markdown".into(),
                    content: body.into(),
                    extraction_error: None,
                    metadata: WebFetchMetadata::now(),
                }
                .with_tier("test")
            })
        }
    }

    fn renderer_only() -> FetchOptions {
        FetchOptions {
            mode: crate::web_fetch_chain::FetchMode::RendererOnly,
            ..FetchOptions::default()
        }
    }

    fn recorder() -> (LinkListener, Arc<Mutex<Vec<LinkEvent>>>) {
        let events = Arc::new(Mutex::new(Vec::new()));
        let sink = events.clone();
        (Arc::new(move |e| sink.lock().unwrap().push(e)), events)
    }

    #[tokio::test]
    async fn attaches_stores_and_links_a_page() {
        let (db, dir) = test_db().await;
        let id = message(&db).await;
        let (listener, events) = recorder();

        let out = attach_links(
            &db,
            dir.path(),
            &id,
            &["https://example.com/a".into()],
            &[],
            renderer_only(),
            vec![Arc::new(Fixed("# Hello"))],
            listener,
        )
        .await;

        assert_eq!(out.resources.len(), 1);
        assert_eq!(out.attachment_ids.len(), 1);
        let row = db.get_fetch_result(&out.attachment_ids[0]).await.unwrap();
        assert_eq!(row.source_type, USER_LINK_SOURCE);
        assert_eq!(row.status, "success");
        assert_eq!(
            row.storage_path,
            fetch_storage_path(&content_hash("# Hello"), "text/markdown")
        );
        assert_eq!(
            std::fs::read_to_string(dir.path().join(&row.storage_path)).unwrap(),
            "# Hello"
        );
        let restored = message_links(&db, dir.path(), &id).await;
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].content, "# Hello");
        assert_eq!(restored[0].url, "https://example.com/a");

        let events = events.lock().unwrap().clone();
        assert_eq!(
            events,
            vec![
                LinkEvent::Started {
                    urls: vec!["https://example.com/a".into()]
                },
                LinkEvent::Attached {
                    attachment_id: out.attachment_ids[0].clone(),
                    url: "https://example.com/a".into()
                },
                LinkEvent::Finished {
                    attachment_ids: out.attachment_ids.clone()
                },
            ]
        );
    }

    #[tokio::test]
    async fn same_content_reuses_the_row_and_restores_a_missing_file() {
        let (db, dir) = test_db().await;
        let first = message(&db).await;
        let second = message(&db).await;
        let fetch = |id: String| {
            let db = db.clone();
            let root = dir.path().to_path_buf();
            async move {
                attach_links(
                    &db,
                    &root,
                    &id,
                    &["https://example.com/a".into()],
                    &[],
                    renderer_only(),
                    vec![Arc::new(Fixed("same"))],
                    Arc::new(|_| {}),
                )
                .await
            }
        };
        let a = fetch(first).await;
        let row = db.get_fetch_result(&a.attachment_ids[0]).await.unwrap();
        std::fs::remove_file(dir.path().join(&row.storage_path)).unwrap();

        let b = fetch(second.clone()).await;

        assert_eq!(a.attachment_ids, b.attachment_ids);
        assert!(dir.path().join(&row.storage_path).exists());
        assert_eq!(message_links(&db, dir.path(), &second).await.len(), 1);
    }

    #[tokio::test]
    async fn reuse_links_stored_pages_without_fetching() {
        let (db, dir) = test_db().await;
        let first = message(&db).await;
        let stored = attach_links(
            &db,
            dir.path(),
            &first,
            &["https://example.com/a".into()],
            &[],
            renderer_only(),
            vec![Arc::new(Fixed("kept"))],
            Arc::new(|_| {}),
        )
        .await;
        let resent = message(&db).await;
        let (listener, events) = recorder();

        let out = attach_links(
            &db,
            dir.path(),
            &resent,
            &[],
            &stored.attachment_ids,
            renderer_only(),
            vec![],
            listener,
        )
        .await;

        assert_eq!(out.attachment_ids, stored.attachment_ids);
        assert_eq!(out.resources[0].content, "kept");
        let events = events.lock().unwrap().clone();
        assert!(matches!(events.first(), Some(LinkEvent::Attached { .. })));
        assert!(matches!(events.last(), Some(LinkEvent::Finished { .. })));
    }

    #[tokio::test]
    async fn a_failed_page_is_stored_as_failed_and_explained() {
        let (db, dir) = test_db().await;
        let id = message(&db).await;

        let out = attach_links(
            &db,
            dir.path(),
            &id,
            &["https://example.com/gone".into()],
            &[],
            renderer_only(),
            vec![],
            Arc::new(|_| {}),
        )
        .await;

        assert!(out.resources[0].extraction_error.is_some());
        let row = db.get_fetch_result(&out.attachment_ids[0]).await.unwrap();
        assert_eq!(row.status, "failed");
        let text = project_links("hi", &out.resources);
        assert!(text.starts_with("hi\n\n---\n**Note:** Could not fetch content from"));
    }

    #[tokio::test]
    async fn duplicate_and_blank_links_are_fetched_once() {
        let (db, dir) = test_db().await;
        let id = message(&db).await;
        let out = attach_links(
            &db,
            dir.path(),
            &id,
            &[
                " https://example.com/a ".into(),
                "https://example.com/a".into(),
                "  ".into(),
            ],
            &[],
            renderer_only(),
            vec![Arc::new(Fixed("x"))],
            Arc::new(|_| {}),
        )
        .await;
        assert_eq!(out.resources.len(), 1);
    }

    #[test]
    fn projection_appends_each_page() {
        let page = FetchedWebResource {
            url: "https://a.test".into(),
            title: None,
            description: None,
            mime_type: "text/html".into(),
            content_format: "text/markdown".into(),
            content: "  body  ".into(),
            extraction_error: None,
            metadata: WebFetchMetadata::default(),
        };
        assert_eq!(project_links("q", &[]), "q");
        assert_eq!(
            project_links("q", &[page]),
            "q\n\n---\n**Content from https://a.test:**\n\nbody"
        );
    }

    #[test]
    fn projection_keeps_page_order_with_failures_between() {
        let page = |url: &str, content: &str| FetchedWebResource {
            url: url.into(),
            title: None,
            description: None,
            mime_type: "text/plain".into(),
            content_format: "text/plain".into(),
            content: content.into(),
            extraction_error: None,
            metadata: WebFetchMetadata::default(),
        };
        let failed =
            FetchedWebResource::error("http://x.test/2", String::new(), "nope".into(), None);
        assert_eq!(
            project_links(
                "base",
                &[
                    page("http://x.test/1", "one"),
                    failed,
                    page("http://x.test/3", "three")
                ]
            ),
            "base\n\n---\n**Content from http://x.test/1:**\n\none\
             \n\n---\n**Note:** Could not fetch content from http://x.test/2: nope\
             \n\n---\n**Content from http://x.test/3:**\n\nthree"
        );
    }

    #[test]
    fn storage_paths_and_extensions() {
        assert_eq!(fetch_storage_path("ab", "text/markdown"), "fetch/ab.md");
        assert_eq!(extension_for_content_type("text/plain"), "txt");
        assert_eq!(extension_for_content_type("application/json"), "json");
        assert_eq!(extension_for_content_type("image/png"), "png");
        assert_eq!(extension_for_content_type("unknown/type"), "bin");
        assert_eq!(content_hash("x").len(), 64);
    }

    #[test]
    fn link_normalization() {
        assert_eq!(
            normalize_link(" example.com/a ").as_deref(),
            Some("https://example.com/a")
        );
        assert_eq!(
            normalize_link("http://x.test").as_deref(),
            Some("http://x.test")
        );
        assert_eq!(normalize_link("ftp://x.test"), None);
        assert_eq!(normalize_link("two words"), None);
        assert_eq!(normalize_link(""), None);
        assert!(is_attachable_link("https://a.b/c?d=e"));
        assert!(!is_attachable_link("mailto:a@b.c"));
    }
}
