//! Web pages the user attaches to a message (core `link_attachments`):
//! fetched through the shared chain with the app's WebView, stored under
//! the app's attachments root, linked to the message, and appended to the
//! user's text for the model.

use super::*;
use chatshell_agent_core as core;
use core::link_attachments::{self as links, LinkEvent};

/// A web page attached to a message, for its chip.
#[derive(Debug, Clone, uniffi::Record)]
pub struct LinkAttachment {
    /// The `fetch_results` row.
    pub id: String,
    pub url: String,
    pub title: Option<String>,
    /// `success` or `failed`.
    pub status: String,
    pub error: Option<String>,
    pub favicon_url: Option<String>,
}

impl From<core::store::models::FetchResult> for LinkAttachment {
    fn from(row: core::store::models::FetchResult) -> Self {
        Self {
            id: row.id,
            url: row.url,
            title: row.title,
            status: row.status,
            error: row.error,
            favicon_url: row.favicon_url,
        }
    }
}

/// Progress of `ChatShellStore::attach_links`, called on a core thread.
#[uniffi::export(with_foreign)]
pub trait LinkAttachmentListener: Send + Sync {
    /// New links started fetching.
    fn started(&self, urls: Vec<String>);
    /// A page is stored and linked to the message.
    fn attached(&self, attachment_id: String, url: String);
    /// Every link is done.
    fn finished(&self, attachment_ids: Vec<String>);
}

/// What `attach_links` produced.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AttachedLinks {
    /// Every page, failed ones included: pass them to `project_links`.
    pub resources: Vec<FetchedResource>,
    /// The rows linked to the message.
    pub attachment_ids: Vec<String>,
}

#[uniffi::export]
impl ChatShellStore {
    /// Attach web pages to a message: link the stored pages `reuse_ids`
    /// (resend), then fetch `urls` (HTTP, then `renderer`, then Jina with a
    /// key) and store each under `root/fetch/`. Never fails: a page that
    /// could not be fetched comes back with its `extraction_error`.
    #[allow(clippy::too_many_arguments)]
    pub async fn attach_links(
        &self,
        root: String,
        message_id: String,
        urls: Vec<String>,
        reuse_ids: Vec<String>,
        mode: WebFetchMode,
        jina_api_key: Option<String>,
        renderer: Option<Arc<dyn PageRenderer>>,
        listener: Option<Arc<dyn LinkAttachmentListener>>,
    ) -> AttachedLinks {
        let db = self.db();
        let options = web::fetch_options(mode, None, jina_api_key);
        let renderers: Vec<Arc<dyn core::web_fetch_chain::PageRenderer>> = renderer
            .map(|r| {
                Arc::new(web::ForeignRenderer(r)) as Arc<dyn core::web_fetch_chain::PageRenderer>
            })
            .into_iter()
            .collect();
        let relay: links::LinkListener = Arc::new(move |event| {
            let Some(listener) = &listener else { return };
            match event {
                LinkEvent::Started { urls } => listener.started(urls),
                LinkEvent::Attached { attachment_id, url } => listener.attached(attachment_id, url),
                LinkEvent::Finished { attachment_ids } => listener.finished(attachment_ids),
            }
        });
        // The foreign caller's executor is not tokio: run on the core's.
        let (tx, rx) = tokio::sync::oneshot::channel();
        RUNTIME.spawn(async move {
            let out = links::attach_links(
                &db,
                std::path::Path::new(&root),
                &message_id,
                &urls,
                &reuse_ids,
                options,
                renderers,
                relay,
            )
            .await;
            let _ = tx.send(out);
        });
        let out = rx.await.unwrap_or_default();
        AttachedLinks {
            resources: out
                .resources
                .into_iter()
                .map(|r| core::FetchedResource::from(r).into())
                .collect(),
            attachment_ids: out.attachment_ids,
        }
    }

    /// The pages linked to a message whose content is on this device, in
    /// display order: what a regenerate appends again.
    pub fn message_links(
        &self,
        root: String,
        message_id: String,
    ) -> Result<Vec<FetchedResource>, StoreError> {
        let db = self.db();
        let pages = blocking(async move {
            Ok(links::message_links(&db, std::path::Path::new(&root), &message_id).await)
        })?;
        Ok(pages
            .into_iter()
            .map(|r| core::FetchedResource::from(r).into())
            .collect())
    }

    /// The links attached in a conversation, by message id, for the
    /// transcript's chips.
    pub fn conversation_link_attachments(
        &self,
        conversation_id: String,
    ) -> Result<std::collections::HashMap<String, Vec<LinkAttachment>>, StoreError> {
        let db = self.db();
        let rows = blocking(async move { db.user_links_by_conversation(&conversation_id).await })?;
        let mut out: std::collections::HashMap<String, Vec<LinkAttachment>> = Default::default();
        for (message_id, row) in rows {
            out.entry(message_id).or_default().push(row.into());
        }
        Ok(out)
    }

    /// The pages linked to a message, for its chips (content not needed).
    pub fn message_link_attachments(
        &self,
        message_id: String,
    ) -> Result<Vec<LinkAttachment>, StoreError> {
        let db = self.db();
        let rows = blocking(async move { db.get_fetch_results_by_message(&message_id).await })?;
        Ok(rows.into_iter().map(Into::into).collect())
    }
}

/// The user's text with the attached pages appended, as the model gets it.
#[uniffi::export]
pub fn project_links(text: String, resources: Vec<FetchedResource>) -> String {
    let pages: Vec<core::web_fetch::FetchedWebResource> = resources
        .into_iter()
        .map(|r| core::FetchedResource::from(r).into())
        .collect();
    links::project_links(&text, &pages)
}

/// A typed link made attachable (`https://` added when no scheme was
/// given); `None` when it is not a web link.
#[uniffi::export]
pub fn normalize_link(text: String) -> Option<String> {
    links::normalize_link(&text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct Pages;
    impl PageRenderer for Pages {
        fn render(
            &self,
            url: String,
            _max_chars: Option<u64>,
            completion: Arc<PageRenderCompletion>,
        ) {
            std::thread::spawn(move || {
                completion.succeed(process_browser_html(
                    url,
                    "<html><head><title>T</title></head><body><article><p>Body text here.</p></article></body></html>".into(),
                    None,
                ));
            });
        }
    }

    #[derive(Default)]
    struct Events(Mutex<Vec<String>>);
    impl LinkAttachmentListener for Events {
        fn started(&self, urls: Vec<String>) {
            self.0
                .lock()
                .unwrap()
                .push(format!("started {}", urls.len()));
        }
        fn attached(&self, _attachment_id: String, url: String) {
            self.0.lock().unwrap().push(format!("attached {url}"));
        }
        fn finished(&self, attachment_ids: Vec<String>) {
            self.0
                .lock()
                .unwrap()
                .push(format!("finished {}", attachment_ids.len()));
        }
    }

    #[test]
    fn attaches_through_the_app_renderer_and_restores() {
        let dir = tempfile::tempdir().unwrap();
        let store =
            open_chat_shell_store(dir.path().join("s.db").to_string_lossy().into()).unwrap();
        let db = store.db();
        let message_id = RUNTIME.block_on(async {
            let c = db
                .create_conversation(core::store::models::CreateConversationRequest {
                    id: None,
                    title: "t".into(),
                })
                .await
                .unwrap();
            db.create_message(core::store::models::CreateMessageRequest {
                conversation_id: Some(c.id),
                parent_id: None,
                sender_type: "user".into(),
                sender_id: None,
                content: "q".into(),
                tokens: None,
            })
            .await
            .unwrap()
            .id
        });
        let root = dir.path().join("attachments").to_string_lossy().to_string();
        let events = Arc::new(Events::default());

        let out = futures::executor::block_on(store.attach_links(
            root.clone(),
            message_id.clone(),
            vec!["https://example.test/page".into()],
            vec![],
            WebFetchMode::RendererOnly,
            None,
            Some(Arc::new(Pages)),
            Some(events.clone()),
        ));

        assert_eq!(out.attachment_ids.len(), 1);
        assert!(out.resources[0].content.contains("Body text here."));
        assert_eq!(
            *events.0.lock().unwrap(),
            vec![
                "started 1".to_string(),
                "attached https://example.test/page".into(),
                "finished 1".into()
            ]
        );
        let chips = store.message_link_attachments(message_id.clone()).unwrap();
        let conversation_id = RUNTIME.block_on(async {
            db.get_message(&message_id)
                .await
                .unwrap()
                .unwrap()
                .conversation_id
                .unwrap()
        });
        let by_message = store
            .conversation_link_attachments(conversation_id)
            .unwrap();
        assert_eq!(by_message[&message_id][0].url, "https://example.test/page");
        assert_eq!(chips.len(), 1);
        assert_eq!(chips[0].status, "success");
        let again = store.message_links(root, message_id).unwrap();
        assert!(again[0].content.contains("Body text here."));
        assert!(
            project_links("q".into(), again)
                .starts_with("q\n\n---\n**Content from https://example.test/page:**")
        );
    }
}
