//! Web fetch (HTTP, Jina Reader) and web search result parsing.

use super::*;
use chatshell_agent_core as core;

// ---------------------------------------------------------------------------
// Web fetch - HTTP + Jina Reader. Same RUNTIME + oneshot pattern as MCP.
// ---------------------------------------------------------------------------

/// Fetch a web resource via HTTP and extract its main content. For HTML,
/// uses Readability + htmd (HTML-to-markdown). For JSON/XML/text, formats
/// as a code block. `max_chars` truncates the output (None = no limit).
#[uniffi::export]
pub async fn fetch_http(url: String, max_chars: Option<u64>) -> FetchedResource {
    let url_for_error = url.clone();
    let (tx, rx) = tokio::sync::oneshot::channel();
    RUNTIME.spawn(async move {
        let result = core::web_fetch::fetch_http(&url, max_chars.map(|n| n as usize)).await;
        let _ = tx.send(result);
    });
    match rx.await {
        Ok(result) => result.into(),
        Err(_) => FetchedResource {
            url: url_for_error,
            title: None,
            description: None,
            content: String::new(),
            mime_type: String::new(),
            extraction_error: Some("Runtime dropped".to_string()),
        },
    }
}

/// Fetch a web resource using the Jina Reader API. Returns markdown content.
/// `api_key` is optional (Jina works without it, but rate limits apply).
#[uniffi::export]
pub async fn fetch_jina(url: String, api_key: Option<String>) -> FetchedResource {
    let url_for_error = url.clone();
    let (tx, rx) = tokio::sync::oneshot::channel();
    RUNTIME.spawn(async move {
        let result = core::web_fetch::fetch_jina(&url, api_key.as_deref()).await;
        let _ = tx.send(result);
    });
    match rx.await {
        Ok(result) => result.into(),
        Err(_) => FetchedResource {
            url: url_for_error,
            title: None,
            description: None,
            content: String::new(),
            mime_type: String::new(),
            extraction_error: Some("Runtime dropped".to_string()),
        },
    }
}

/// Parse DuckDuckGo HTML search results. Pure function - caller fetches
/// the HTML.
#[uniffi::export]
pub fn parse_duckduckgo_results(html: String, max: u64) -> Vec<SearchResult> {
    core::web_search::parse_duckduckgo_results(&html, max as usize)
        .into_iter()
        .map(Into::into)
        .collect()
}

/// Resolve DuckDuckGo's redirect wrapper to the actual URL.
#[uniffi::export]
pub fn resolve_duckduckgo_redirect_url(href: String) -> String {
    core::web_search::resolve_duckduckgo_redirect_url(&href)
}

// ---------------------------------------------------------------------------
// The fetch chain (core `web_fetch_chain`): HTTP, the app's browser, Jina.
// ---------------------------------------------------------------------------

/// Which tiers `fetch_web` may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum WebFetchMode {
    /// HTTP, then the app's renderer (a refused page or a JS shell), then
    /// Jina Reader when a key is given.
    Auto,
    HttpOnly,
    RendererOnly,
    JinaOnly,
}

/// Renders a page in the app's browser (a WebView) and extracts it. Must
/// answer through `completion` exactly once, from any thread.
#[uniffi::export(with_foreign)]
pub trait PageRenderer: Send + Sync {
    fn render(&self, url: String, max_chars: Option<u64>, completion: Arc<PageRenderCompletion>);
}

/// The reply channel for one `PageRenderer::render` call.
#[derive(uniffi::Object)]
pub struct PageRenderCompletion {
    url: String,
    sender: parking_lot::Mutex<Option<tokio::sync::oneshot::Sender<core::FetchedResource>>>,
}

#[uniffi::export]
impl PageRenderCompletion {
    /// The rendered page (an `extraction_error` counts as a failure).
    /// `false` when already answered.
    pub fn succeed(&self, resource: FetchedResource) -> bool {
        self.send(resource.into())
    }

    /// The page could not be rendered. `false` when already answered.
    pub fn fail(&self, message: String) -> bool {
        self.send(core::FetchedResource::error(&self.url, "", &message))
    }
}

impl PageRenderCompletion {
    fn send(&self, resource: core::FetchedResource) -> bool {
        self.sender
            .lock()
            .take()
            .is_some_and(|sender| sender.send(resource).is_ok())
    }
}

struct ForeignRenderer(Arc<dyn PageRenderer>);

impl core::web_fetch_chain::PageRenderer for ForeignRenderer {
    fn render(
        &self,
        url: String,
        max_chars: Option<usize>,
    ) -> futures::future::BoxFuture<'static, core::FetchedResource> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let completion = Arc::new(PageRenderCompletion {
            url: url.clone(),
            sender: parking_lot::Mutex::new(Some(tx)),
        });
        self.0
            .render(url.clone(), max_chars.map(|n| n as u64), completion);
        Box::pin(async move {
            rx.await.unwrap_or_else(|_| {
                core::FetchedResource::error(&url, "", "The browser closed without a result")
            })
        })
    }
}

fn fetch_options(
    mode: WebFetchMode,
    max_chars: Option<u64>,
    jina_api_key: Option<String>,
) -> core::web_fetch_chain::FetchOptions {
    use core::web_fetch_chain::FetchMode;
    core::web_fetch_chain::FetchOptions {
        mode: match mode {
            WebFetchMode::Auto => FetchMode::Auto,
            WebFetchMode::HttpOnly => FetchMode::HttpOnly,
            WebFetchMode::RendererOnly => FetchMode::RendererOnly,
            WebFetchMode::JinaOnly => FetchMode::JinaOnly,
        },
        max_chars: max_chars.map(|n| n as usize),
        jina_api_key: jina_api_key.filter(|key| !key.trim().is_empty()),
    }
}

/// Fetch one page through the shared chain; `renderer` is the app's
/// browser (none: the browser tier is skipped).
#[uniffi::export]
pub async fn fetch_web(
    url: String,
    mode: WebFetchMode,
    max_chars: Option<u64>,
    jina_api_key: Option<String>,
    renderer: Option<Arc<dyn PageRenderer>>,
) -> FetchedResource {
    let mut pages =
        fetch_web_pages(vec![url.clone()], mode, max_chars, jina_api_key, renderer).await;
    pages
        .pop()
        .unwrap_or_else(|| core::FetchedResource::error(&url, "", "Runtime dropped").into())
}

/// Fetch several pages, four at a time; the results keep the order of
/// `urls`.
#[uniffi::export]
pub async fn fetch_web_pages(
    urls: Vec<String>,
    mode: WebFetchMode,
    max_chars: Option<u64>,
    jina_api_key: Option<String>,
    renderer: Option<Arc<dyn PageRenderer>>,
) -> Vec<FetchedResource> {
    let options = fetch_options(mode, max_chars, jina_api_key);
    let renderer = renderer
        .map(|r| Arc::new(ForeignRenderer(r)) as Arc<dyn core::web_fetch_chain::PageRenderer>);
    let (tx, rx) = tokio::sync::oneshot::channel();
    let count = urls.len();
    let requested = urls.clone();
    RUNTIME.spawn(async move {
        let pages = core::web_fetch_chain::fetch_pages(urls, options, renderer).await;
        let _ = tx.send(pages);
    });
    match rx.await {
        Ok(pages) if pages.len() == count => pages.into_iter().map(Into::into).collect(),
        _ => requested
            .iter()
            .map(|url| core::FetchedResource::error(url, "", "Runtime dropped").into())
            .collect(),
    }
}

// ---------------------------------------------------------------------------
// Web search - Yahoo/Bing parsing (sync, pure functions).
// ---------------------------------------------------------------------------

/// Parse Yahoo HTML search results. Pure function - caller fetches the HTML.
#[uniffi::export]
pub fn parse_yahoo_results(html: String, max: u64) -> Vec<SearchResult> {
    core::web_search::parse_yahoo_results(&html, max as usize)
        .into_iter()
        .map(Into::into)
        .collect()
}

/// Decode Yahoo's redirect URL wrapper to extract the real URL.
#[uniffi::export]
pub fn resolve_yahoo_redirect_url(href: String) -> String {
    core::web_search::resolve_yahoo_redirect_url(&href)
}

/// Parse Bing HTML search results. Pure function - caller fetches the HTML.
#[uniffi::export]
pub fn parse_bing_results(html: String, max: u64) -> Vec<SearchResult> {
    core::web_search::parse_bing_results(&html, max as usize)
        .into_iter()
        .map(Into::into)
        .collect()
}

/// Decode Bing's `/ck/a` redirect wrapper to extract the real URL.
#[uniffi::export]
pub fn resolve_bing_redirect_url(href: String) -> String {
    core::web_search::resolve_bing_redirect_url(&href)
}

/// Tokenize text for a local FTS message index (jieba search mode,
/// space-joined). Pure function - callers persist the result in their
/// platform-local `messages_fts` table.
#[uniffi::export]
pub fn tokenize_for_search(text: String) -> String {
    core::tokenizer::tokenize_for_search(&text)
}

/// Tokenize an FTS `MATCH` query the same way indexed content was
/// tokenized, so query terms exist in the index.
#[uniffi::export]
pub fn tokenize_query(query: String) -> String {
    core::tokenizer::tokenize_query(&query)
}

#[cfg(test)]
mod fetch_chain_tests {
    use super::*;

    /// Renders every page from another thread, as a WebView would.
    struct Threaded;

    impl PageRenderer for Threaded {
        fn render(&self, url: String, _max: Option<u64>, completion: Arc<PageRenderCompletion>) {
            std::thread::spawn(move || {
                assert!(completion.succeed(FetchedResource {
                    url,
                    title: None,
                    description: None,
                    content: "rendered".into(),
                    mime_type: "text/markdown".into(),
                    extraction_error: None,
                }));
                assert!(!completion.fail("late".into()), "answered once");
            });
        }
    }

    /// Never answers: the completion is dropped.
    struct Dropping;

    impl PageRenderer for Dropping {
        fn render(&self, _url: String, _max: Option<u64>, _completion: Arc<PageRenderCompletion>) {}
    }

    fn unreachable_url() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/page", listener.local_addr().unwrap());
        drop(listener);
        url
    }

    #[tokio::test]
    async fn an_unreachable_page_comes_from_the_app_browser() {
        let url = unreachable_url();
        let page = fetch_web(
            url.clone(),
            WebFetchMode::Auto,
            None,
            None,
            Some(Arc::new(Threaded)),
        )
        .await;
        assert_eq!(page.content, "rendered");

        let pages = fetch_web_pages(
            vec![url.clone(), url.clone()],
            WebFetchMode::Auto,
            None,
            None,
            Some(Arc::new(Dropping)),
        )
        .await;
        assert_eq!(pages.len(), 2);
        assert_eq!(
            pages[0].extraction_error.as_deref(),
            Some("The browser closed without a result")
        );
    }
}
