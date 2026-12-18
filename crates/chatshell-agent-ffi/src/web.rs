//! Web fetch (HTTP, the app's browser, Jina Reader) and web search.

use super::*;
use chatshell_agent_core as core;

// ---------------------------------------------------------------------------
// The fetch chain (core `web_fetch_chain`): HTTP, the app's browser, Jina.
// ---------------------------------------------------------------------------

/// Process HTML rendered by the platform WebView the way desktop's browser
/// tiers do: favicon, Readability article extraction, HTML-to-markdown. A
/// `PageRenderer` answers with this. `max_chars` truncates the output
/// (None = no limit).
#[uniffi::export]
pub fn process_browser_html(url: String, html: String, max_chars: Option<u64>) -> FetchedResource {
    core::web_fetch::process_browser_html(&url, &html, max_chars.map(|n| n as usize)).into()
}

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

pub(crate) struct ForeignRenderer(pub(crate) Arc<dyn PageRenderer>);

impl core::web_fetch_chain::PageRenderer for ForeignRenderer {
    fn render(
        &self,
        url: String,
        max_chars: Option<usize>,
    ) -> futures::future::BoxFuture<'static, core::web_fetch::FetchedWebResource> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let completion = Arc::new(PageRenderCompletion {
            url: url.clone(),
            sender: parking_lot::Mutex::new(Some(tx)),
        });
        self.0
            .render(url.clone(), max_chars.map(|n| n as u64), completion);
        Box::pin(async move {
            let page = rx.await.unwrap_or_else(|_| {
                core::FetchedResource::error(&url, "", "The browser closed without a result")
            });
            core::web_fetch::FetchedWebResource::from(page).with_tier("webview")
        })
    }
}

pub(crate) fn fetch_options(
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
// Web search (core `web_search_chain`): engine order and fallback, results
// pages loaded in the app's browser.
// ---------------------------------------------------------------------------

/// A search engine the apps scrape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum SearchEngine {
    DuckDuckGo,
    Yahoo,
    Bing,
}

impl From<SearchEngine> for core::web_search_chain::SearchEngine {
    fn from(value: SearchEngine) -> Self {
        match value {
            SearchEngine::DuckDuckGo => Self::DuckDuckGo,
            SearchEngine::Yahoo => Self::Yahoo,
            SearchEngine::Bing => Self::Bing,
        }
    }
}

impl From<core::web_search_chain::SearchEngine> for SearchEngine {
    fn from(value: core::web_search_chain::SearchEngine) -> Self {
        use core::web_search_chain::SearchEngine as Core;
        match value {
            Core::DuckDuckGo => Self::DuckDuckGo,
            Core::Yahoo => Self::Yahoo,
            Core::Bing => Self::Bing,
        }
    }
}

impl From<core::store::search_provider::SearchProvider> for SearchEngine {
    fn from(value: core::store::search_provider::SearchProvider) -> Self {
        core::web_search_chain::SearchEngine::from(value).into()
    }
}

/// The engine used when the user has not chosen one, for an IANA timezone
/// id: Bing in mainland-China timezones (DuckDuckGo and Yahoo are
/// unreachable there), DuckDuckGo elsewhere. Desktop resolves the same
/// default from the system timezone.
#[uniffi::export]
pub fn default_search_engine(time_zone: String) -> SearchEngine {
    core::store::search_provider::SearchProvider::for_timezone(&time_zone).into()
}

/// The engine a stored setting id names ("duckduckgo", "yahoo", "bing",
/// in any case); None for anything else.
#[uniffi::export]
pub fn search_engine_from_id(id: String) -> Option<SearchEngine> {
    core::store::search_provider::SearchProvider::from_id(&id).map(Into::into)
}

/// The results page `engine` serves for `query`.
#[uniffi::export]
pub fn search_results_url(engine: SearchEngine, query: String) -> String {
    core::web_search_chain::SearchEngine::from(engine).results_url(&query)
}

/// At most `max` results from one of `engine`'s results pages.
#[uniffi::export]
pub fn parse_search_results(engine: SearchEngine, html: String, max: u64) -> Vec<SearchResult> {
    core::web_search_chain::SearchEngine::from(engine)
        .parse(&html, max as usize)
        .into_iter()
        .map(Into::into)
        .collect()
}

/// The results in a stored `web_search` tool output, for the result list
/// in a tool-call card. Reads the current markdown and the older plain list.
#[uniffi::export]
pub fn parse_web_search_output(output: String) -> Vec<SearchResult> {
    core::tools::web::parse_search_output(&output)
        .into_iter()
        .map(Into::into)
        .collect()
}

/// One tool call of a reply, for [`link_citations`].
#[derive(Debug, Clone, uniffi::Record)]
pub struct CitationToolCall {
    pub tool_name: String,
    pub output: Option<String>,
}

/// A reply's text for display: each `[cite:id]` marker becomes a numbered
/// markdown link to the `web_search` result or `web_fetch` page it names,
/// taken from the reply's own tool calls; unknown markers are dropped.
#[uniffi::export]
pub fn link_citations(content: String, tool_calls: Vec<CitationToolCall>) -> String {
    let calls: Vec<core::citations::ToolOutput<'_>> = tool_calls
        .iter()
        .filter_map(|call| {
            Some(core::citations::ToolOutput {
                tool_name: &call.tool_name,
                output: call.output.as_deref()?,
            })
        })
        .collect();
    core::citations::link_citations_for_calls(&content, &calls)
}

/// An engine that did not answer the query: "no results", or why its page
/// did not load.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SearchEngineFailure {
    pub engine: SearchEngine,
    pub reason: String,
}

/// The engine that answered (or the last that came back empty, when all
/// did), its results, and the engines tried before it.
#[derive(Debug, Clone, uniffi::Record)]
pub struct WebSearchOutcome {
    pub engine: SearchEngine,
    pub results: Vec<SearchResult>,
    pub failures: Vec<SearchEngineFailure>,
}

#[derive(Debug, Clone, thiserror::Error, uniffi::Error)]
pub enum WebSearchFailed {
    #[error("The search query is empty")]
    InvalidQuery,
    /// Every engine failed: one entry per engine, in the order tried.
    #[error("Every search engine failed")]
    AllEnginesFailed { failures: Vec<SearchEngineFailure> },
}

/// Loads a results page in the app's browser. Must answer through
/// `completion` exactly once, from any thread, within `timeout_secs`.
#[uniffi::export(with_foreign)]
pub trait ResultsPageLoader: Send + Sync {
    fn load(&self, url: String, timeout_secs: u64, completion: Arc<ResultsPageCompletion>);
}

/// The reply channel for one `ResultsPageLoader::load` call.
#[derive(uniffi::Object)]
pub struct ResultsPageCompletion {
    sender: parking_lot::Mutex<Option<tokio::sync::oneshot::Sender<Result<String, String>>>>,
}

#[uniffi::export]
impl ResultsPageCompletion {
    /// The page's HTML. `false` when already answered.
    pub fn succeed(&self, html: String) -> bool {
        self.send(Ok(html))
    }

    /// Why the page did not load. `false` when already answered.
    pub fn fail(&self, reason: String) -> bool {
        self.send(Err(reason))
    }
}

impl ResultsPageCompletion {
    fn send(&self, page: Result<String, String>) -> bool {
        self.sender
            .lock()
            .take()
            .is_some_and(|sender| sender.send(page).is_ok())
    }
}

struct ForeignLoader(Arc<dyn ResultsPageLoader>);

impl core::web_search_chain::ResultsPageLoader for ForeignLoader {
    fn load(
        &self,
        url: String,
        timeout_secs: u64,
    ) -> futures::future::BoxFuture<'static, Result<String, String>> {
        let (tx, rx) = tokio::sync::oneshot::channel();
        let completion = Arc::new(ResultsPageCompletion {
            sender: parking_lot::Mutex::new(Some(tx)),
        });
        self.0.load(url, timeout_secs, completion);
        Box::pin(async move {
            rx.await
                .unwrap_or_else(|_| Err("the browser closed without a page".to_string()))
        })
    }
}

/// Aborts the spawned search when the caller stops waiting (a cancelled
/// Swift `Task` or Kotlin coroutine), so no further engine is started.
struct AbortOnDrop<T>(tokio::task::JoinHandle<T>);

impl<T> Drop for AbortOnDrop<T> {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Search with engine fallback: `preferred` first, then the others; an
/// engine whose page fails or holds no results is followed by the next,
/// so empty `results` means every engine came back empty.
#[uniffi::export]
pub async fn search_web(
    query: String,
    preferred: SearchEngine,
    max_results: u64,
    timeout_secs: u64,
    loader: Arc<dyn ResultsPageLoader>,
) -> Result<WebSearchOutcome, WebSearchFailed> {
    use core::web_search_chain as chain;
    let options = chain::SearchOptions {
        max_results: max_results as usize,
        timeout_secs,
        ..Default::default()
    };
    let loader = ForeignLoader(loader);
    let mut task = AbortOnDrop(RUNTIME.spawn(async move {
        chain::search_with_fallback(&query, preferred.into(), &options, &loader).await
    }));
    let failures = |failures: Vec<chain::EngineFailure>| {
        failures
            .into_iter()
            .map(|f| SearchEngineFailure {
                engine: f.engine.into(),
                reason: f.reason,
            })
            .collect::<Vec<_>>()
    };
    match (&mut task.0).await {
        Ok(Ok(outcome)) => Ok(WebSearchOutcome {
            engine: outcome.engine.into(),
            results: outcome.results.into_iter().map(Into::into).collect(),
            failures: failures(outcome.failures),
        }),
        Ok(Err(chain::SearchError::InvalidQuery)) => Err(WebSearchFailed::InvalidQuery),
        Ok(Err(chain::SearchError::AllEnginesFailed(list))) => {
            Err(WebSearchFailed::AllEnginesFailed {
                failures: failures(list),
            })
        }
        Err(_) => Err(WebSearchFailed::AllEnginesFailed { failures: vec![] }),
    }
}

// ---------------------------------------------------------------------------
// Core's `web_search` and `web_fetch` tools over the app's browser.
// ---------------------------------------------------------------------------

/// `web_search` settings: the user's engine (the model may name another),
/// results per search, and the budget for loading one results page.
#[derive(Debug, Clone, uniffi::Record)]
pub struct WebSearchSettings {
    pub preferred: SearchEngine,
    pub max_results: u32,
    pub timeout_secs: u64,
}

/// `web_fetch` settings: the tiers, the content cap (the model may ask
/// for another) and the Jina Reader key.
#[derive(Debug, Clone, uniffi::Record)]
pub struct WebFetchSettings {
    pub mode: WebFetchMode,
    pub max_chars: Option<u64>,
    pub jina_api_key: Option<String>,
}

/// The web tools core runs in a turn (pass it to `start_turn`). A tool
/// whose settings are absent is not offered; leave both tools out of the
/// turn's `platform_tools`.
#[derive(uniffi::Object)]
pub struct WebTools {
    tools: core::tools::web::WebTools,
}

#[uniffi::export]
impl WebTools {
    /// `web_search` needs `search` and the `loader` for results pages;
    /// `web_fetch` needs `fetch`, and uses `renderer` (when given) for
    /// pages plain HTTP cannot read.
    #[uniffi::constructor]
    pub fn new(
        search: Option<WebSearchSettings>,
        loader: Option<Arc<dyn ResultsPageLoader>>,
        fetch: Option<WebFetchSettings>,
        renderer: Option<Arc<dyn PageRenderer>>,
    ) -> Arc<Self> {
        use core::tools::web::{WebFetchTool, WebSearchTool};
        let search = search.zip(loader).map(|(settings, loader)| {
            WebSearchTool::new(
                settings.preferred.into(),
                core::web_search_chain::SearchOptions {
                    max_results: (settings.max_results as usize).max(1),
                    timeout_secs: settings.timeout_secs.max(1),
                    ..Default::default()
                },
                Arc::new(ForeignLoader(loader)),
            )
        });
        let fetch = fetch.map(|settings| {
            WebFetchTool::new(
                fetch_options(settings.mode, settings.max_chars, settings.jina_api_key),
                renderer.map(|r| {
                    Arc::new(ForeignRenderer(r)) as Arc<dyn core::web_fetch_chain::PageRenderer>
                }),
            )
        });
        Arc::new(Self {
            tools: core::tools::web::WebTools { search, fetch },
        })
    }
}

impl WebTools {
    pub(crate) fn turn_tools(&self) -> core::tools::web::WebTools {
        self.tools.clone()
    }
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
                    content_format: "text/markdown".into(),
                    extraction_error: None,
                    needs_browser: false,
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

#[cfg(test)]
mod search_tests {
    use super::*;

    #[test]
    fn default_engine_follows_the_time_zone() {
        assert_eq!(
            default_search_engine("Asia/Shanghai".into()),
            SearchEngine::Bing
        );
        assert_eq!(
            default_search_engine("Asia/Kashgar".into()),
            SearchEngine::Bing
        );
        assert_eq!(
            default_search_engine("Europe/Berlin".into()),
            SearchEngine::DuckDuckGo
        );
        assert_eq!(
            default_search_engine(String::new()),
            SearchEngine::DuckDuckGo
        );
    }

    #[test]
    fn engine_from_settings_id() {
        assert_eq!(
            search_engine_from_id("YAHOO".into()),
            Some(SearchEngine::Yahoo)
        );
        assert_eq!(
            search_engine_from_id("bing".into()),
            Some(SearchEngine::Bing)
        );
        assert_eq!(search_engine_from_id("google".into()), None);
    }

    const DDG_PAGE: &str = r#"<div class="result results_links web-result"><div class="links_main">
        <h2 class="result__title"><a class="result__a" href="https://www.rust-lang.org/">Rust</a></h2>
        <a class="result__snippet">A language.</a></div></div>"#;

    /// DuckDuckGo answers from another thread; the other engines never
    /// answer (their completion is dropped).
    struct OnlyDuckDuckGo;

    impl ResultsPageLoader for OnlyDuckDuckGo {
        fn load(&self, url: String, _timeout: u64, completion: Arc<ResultsPageCompletion>) {
            if url.starts_with("https://html.duckduckgo.com/") {
                std::thread::spawn(move || {
                    assert!(completion.succeed(DDG_PAGE.into()));
                    assert!(!completion.fail("late".into()), "answered once");
                });
            }
        }
    }

    struct Failing;

    impl ResultsPageLoader for Failing {
        fn load(&self, _url: String, _timeout: u64, completion: Arc<ResultsPageCompletion>) {
            completion.fail("timed out".into());
        }
    }

    #[tokio::test]
    async fn engines_fall_back_through_the_app_loader() {
        let outcome = search_web(
            "rust".into(),
            SearchEngine::Bing,
            5,
            1,
            Arc::new(OnlyDuckDuckGo),
        )
        .await
        .unwrap();
        assert_eq!(outcome.engine, SearchEngine::DuckDuckGo);
        assert_eq!(outcome.results[0].url, "https://www.rust-lang.org/");
        assert_eq!(
            outcome.failures,
            [SearchEngineFailure {
                engine: SearchEngine::Bing,
                reason: "Bing is unreachable: the browser closed without a page".into(),
            }]
        );

        match search_web("rust".into(), SearchEngine::Yahoo, 5, 1, Arc::new(Failing)).await {
            Err(WebSearchFailed::AllEnginesFailed { failures }) => {
                let engines: Vec<_> = failures.iter().map(|f| f.engine).collect();
                assert_eq!(
                    engines,
                    [
                        SearchEngine::Yahoo,
                        SearchEngine::DuckDuckGo,
                        SearchEngine::Bing
                    ]
                );
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            search_web(" ".into(), SearchEngine::Bing, 5, 1, Arc::new(Failing)).await,
            Err(WebSearchFailed::InvalidQuery)
        ));
    }

    #[test]
    fn results_pages_and_parsing_are_per_engine() {
        assert_eq!(
            search_results_url(SearchEngine::Yahoo, "a b".into()),
            "https://search.yahoo.com/search?p=a%20b"
        );
        assert_eq!(
            parse_search_results(SearchEngine::DuckDuckGo, DDG_PAGE.into(), 5).len(),
            1
        );
        assert!(parse_search_results(SearchEngine::Bing, DDG_PAGE.into(), 5).is_empty());
    }
}
