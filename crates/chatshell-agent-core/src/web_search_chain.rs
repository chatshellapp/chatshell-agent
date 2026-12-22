//! Web search on every app: engine order, each engine's results page and
//! parser, the page tiers tried for one engine, and when to move on to the
//! next engine.
//!
//! The engines bot-block most plain HTTP clients, so the apps load results
//! pages in their browsers ([`ResultsPageLoader`]: a WebView on mobile;
//! Obscura, the system WebView and headless Chrome on desktop). Desktop
//! tries plain HTTP first ([`SearchOptions::http_first`]); an engine that
//! does not answer it in time is unreachable and its browser tiers are
//! skipped.

use std::time::Duration;

use futures::future::BoxFuture;

use crate::store::search_provider::SearchProvider;
use crate::web_search::{
    SearchResult, parse_bing_results, parse_duckduckgo_results, parse_yahoo_results,
};

/// A search engine the apps scrape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SearchEngine {
    DuckDuckGo,
    Yahoo,
    Bing,
}

impl SearchEngine {
    pub const ALL: [SearchEngine; 3] = [Self::DuckDuckGo, Self::Yahoo, Self::Bing];

    pub fn display_name(self) -> &'static str {
        match self {
            Self::DuckDuckGo => "DuckDuckGo",
            Self::Yahoo => "Yahoo",
            Self::Bing => "Bing",
        }
    }

    /// The engine named `name` ([`Self::display_name`], any case).
    pub fn from_display_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|e| e.display_name().eq_ignore_ascii_case(name.trim()))
    }

    /// The engine's home page (where its site icon comes from).
    pub fn home_url(self) -> &'static str {
        match self {
            Self::DuckDuckGo => "https://duckduckgo.com/",
            Self::Yahoo => "https://search.yahoo.com/",
            Self::Bing => "https://www.bing.com/",
        }
    }

    /// The results page for `query`.
    pub fn results_url(self, query: &str) -> String {
        let q = urlencoding::encode(query);
        match self {
            Self::DuckDuckGo => format!("https://html.duckduckgo.com/html/?q={q}"),
            Self::Yahoo => format!("https://search.yahoo.com/search?p={q}"),
            // `mkt`/`cc` make Bing return unrelated results; `setlang=en`
            // keeps the page language stable (the desktop request URL).
            Self::Bing => format!("https://www.bing.com/search?q={q}&adlt=moderate&setlang=en"),
        }
    }

    /// At most `max` results from a results page, absolute http(s) links only.
    pub fn parse(self, html: &str, max: usize) -> Vec<SearchResult> {
        let results = match self {
            Self::DuckDuckGo => parse_duckduckgo_results(html, max),
            Self::Yahoo => parse_yahoo_results(html, max),
            Self::Bing => parse_bing_results(html, max),
        };
        results
            .into_iter()
            .filter(|r| {
                url::Url::parse(&r.url).is_ok_and(|u| matches!(u.scheme(), "http" | "https"))
            })
            .collect()
    }

    /// `preferred` first, then the others.
    pub fn fallback_order(preferred: SearchEngine) -> Vec<SearchEngine> {
        std::iter::once(preferred)
            .chain(Self::ALL.into_iter().filter(|e| *e != preferred))
            .collect()
    }
}

impl From<SearchProvider> for SearchEngine {
    fn from(provider: SearchProvider) -> Self {
        match provider {
            SearchProvider::DuckDuckGo => Self::DuckDuckGo,
            SearchProvider::Yahoo => Self::Yahoo,
            SearchProvider::Bing => Self::Bing,
        }
    }
}

impl From<SearchEngine> for SearchProvider {
    fn from(engine: SearchEngine) -> Self {
        match engine {
            SearchEngine::DuckDuckGo => Self::DuckDuckGo,
            SearchEngine::Yahoo => Self::Yahoo,
            SearchEngine::Bing => Self::Bing,
        }
    }
}

/// Loads a results page in the app's browser. Resolves with the page's
/// HTML, or the reason it could not load (unreachable, timed out).
pub trait ResultsPageLoader: Send + Sync {
    fn load(&self, url: String, timeout_secs: u64) -> BoxFuture<'static, Result<String, String>>;
}

/// An engine that did not answer the query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineFailure {
    pub engine: SearchEngine,
    pub reason: String,
}

/// The engine that answered (or the last one that came back empty when
/// all did) and the engines tried before it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchOutcome {
    pub engine: SearchEngine,
    pub results: Vec<SearchResult>,
    pub failures: Vec<EngineFailure>,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SearchError {
    #[error("The search query is empty")]
    InvalidQuery,
    /// Every engine failed (none merely came back empty).
    #[error("All search engines failed")]
    AllEnginesFailed(Vec<EngineFailure>),
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub max_results: usize,
    pub timeout_secs: u64,
    /// Try a plain HTTP request for the results page before the browser
    /// tiers (desktop). An engine that sends no response within
    /// [`SERP_HTTP_TIMEOUT`] is reported unreachable without a browser.
    pub http_first: bool,
}

impl Default for SearchOptions {
    fn default() -> Self {
        Self {
            max_results: 10,
            timeout_secs: 30,
            http_first: false,
        }
    }
}

/// Realistic UA for plain-HTTP results pages; engines hard-block the
/// default reqwest UA. Matches the UA desktop's headless Chrome sets.
pub const SERP_USER_AGENT: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) \
    AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";

/// Budget for the plain-HTTP results page; the shared client's connect
/// timeout is the same.
pub const SERP_HTTP_TIMEOUT: Duration = Duration::from_secs(10);

/// What the plain-HTTP results request came to.
#[derive(Debug, PartialEq, Eq)]
enum HttpPage {
    /// A response body arrived; parsing it may still yield nothing.
    Fetched(String),
    /// The engine answered something unusable (non-2xx, a tiny challenge
    /// shell) or the transfer broke: the browser tiers may get through.
    Unusable,
    /// No response within the budget: the engine is not reachable from
    /// this machine, and the browsers run on the same network.
    Unreachable,
}

async fn http_results_page(url: &str, timeout: Duration) -> HttpPage {
    let started = std::time::Instant::now();
    let send = |budget: Duration| {
        crate::web_fetch::http_client()
            .get(url)
            .header("User-Agent", SERP_USER_AGENT)
            .header("Accept-Language", "en-US,en;q=0.9")
            .timeout(budget)
            .send()
    };
    let mut attempt = send(timeout).await;
    // A pooled connection the engine already closed fails the request
    // before any response (Yahoo drops idle HTTP/2 connections: "broken
    // pipe"); one retry on a fresh connection is far cheaper than a browser.
    if let Err(error) = &attempt
        && error.is_request()
        && !error.is_timeout()
    {
        tracing::info!("web search: HTTP request failed ({error}), retrying once: {url}");
        attempt = match timeout.checked_sub(started.elapsed()) {
            Some(remaining) if !remaining.is_zero() => send(remaining).await,
            _ => attempt,
        };
    }
    let response = match attempt {
        Ok(response) => response,
        Err(error) if error.is_timeout() => {
            tracing::info!("web search: no response within {timeout:?}: {url}");
            return HttpPage::Unreachable;
        }
        Err(error) => {
            tracing::info!("web search: HTTP request failed ({error}): {url}");
            return HttpPage::Unusable;
        }
    };
    let status = response.status();
    if !status.is_success() {
        tracing::info!("web search: HTTP {status}, trying the browser tiers: {url}");
        return HttpPage::Unusable;
    }
    match response.text().await {
        // Challenge interstitials and empty shells are tiny.
        Ok(body) if body.len() >= 500 => HttpPage::Fetched(body),
        Ok(body) => {
            tracing::info!(
                "web search: {}-byte HTTP body (challenge shell?), trying the browser tiers: {url}",
                body.len()
            );
            HttpPage::Unusable
        }
        Err(error) => {
            tracing::info!("web search: HTTP body failed ({error}): {url}");
            HttpPage::Unusable
        }
    }
}

/// Search `engine` alone, through one browser.
pub async fn search_engine(
    engine: SearchEngine,
    query: &str,
    options: &SearchOptions,
    loader: &dyn ResultsPageLoader,
) -> Result<Vec<SearchResult>, String> {
    search_engine_tiers(engine, query, options, &[loader], SERP_HTTP_TIMEOUT).await
}

/// Search `engine` alone through several page tiers, without falling back
/// to another engine.
pub async fn search_engine_with_tiers(
    engine: SearchEngine,
    query: &str,
    options: &SearchOptions,
    loaders: &[&dyn ResultsPageLoader],
) -> Result<Vec<SearchResult>, String> {
    search_engine_tiers(engine, query, options, loaders, SERP_HTTP_TIMEOUT).await
}

/// Search `engine` alone: plain HTTP first when `options.http_first`, then
/// each loader in order until a page has results. A page that loaded but
/// held none is an empty answer; only when no page loaded is it an error.
async fn search_engine_tiers(
    engine: SearchEngine,
    query: &str,
    options: &SearchOptions,
    loaders: &[&dyn ResultsPageLoader],
    http_timeout: Duration,
) -> Result<Vec<SearchResult>, String> {
    let name = engine.display_name();
    let url = engine.results_url(query);
    let mut loaded_empty = false;
    if options.http_first {
        match http_results_page(&url, http_timeout).await {
            HttpPage::Fetched(html) => {
                let results = engine.parse(&html, options.max_results);
                if !results.is_empty() {
                    return Ok(results);
                }
                tracing::warn!("web search: {name} over HTTP held no results");
                loaded_empty = true;
            }
            HttpPage::Unreachable => {
                return Err(format!(
                    "{name} is unreachable: no response within {}s",
                    http_timeout.as_secs()
                ));
            }
            HttpPage::Unusable => {}
        }
    }
    let mut last_error = None;
    for loader in loaders {
        match loader.load(url.clone(), options.timeout_secs).await {
            Ok(html) => {
                let results = engine.parse(&html, options.max_results);
                if !results.is_empty() {
                    return Ok(results);
                }
                tracing::warn!("web search: a {name} results page held no results");
                loaded_empty = true;
            }
            Err(reason) => {
                tracing::warn!("web search: {name} page failed to load: {reason}");
                last_error = Some(reason);
            }
        }
    }
    if loaded_empty {
        return Ok(Vec::new());
    }
    let reason = last_error.unwrap_or_else(|| "no browser to load it".to_string());
    Err(format!("{name} is unreachable: {reason}"))
}

/// Search with engine fallback: an engine that fails or returns nothing is
/// followed by the next one, so an empty result list means every engine
/// came back empty.
pub async fn search_with_fallback(
    query: &str,
    preferred: SearchEngine,
    options: &SearchOptions,
    loader: &dyn ResultsPageLoader,
) -> Result<SearchOutcome, SearchError> {
    search_with_tiers(query, preferred, options, &[loader]).await
}

/// [`search_with_fallback`] with several page tiers per engine (desktop:
/// Obscura, the system WebView, headless Chrome), tried in order.
pub async fn search_with_tiers(
    query: &str,
    preferred: SearchEngine,
    options: &SearchOptions,
    loaders: &[&dyn ResultsPageLoader],
) -> Result<SearchOutcome, SearchError> {
    search_with_tiers_within(query, preferred, options, loaders, SERP_HTTP_TIMEOUT).await
}

async fn search_with_tiers_within(
    query: &str,
    preferred: SearchEngine,
    options: &SearchOptions,
    loaders: &[&dyn ResultsPageLoader],
    http_timeout: Duration,
) -> Result<SearchOutcome, SearchError> {
    let query = query.trim();
    if query.is_empty() {
        return Err(SearchError::InvalidQuery);
    }
    let mut failures = Vec::new();
    let mut last_empty = None;
    for engine in SearchEngine::fallback_order(preferred) {
        match search_engine_tiers(engine, query, options, loaders, http_timeout).await {
            Ok(results) if !results.is_empty() => {
                return Ok(SearchOutcome {
                    engine,
                    results,
                    failures,
                });
            }
            Ok(_) => {
                failures.push(EngineFailure {
                    engine,
                    reason: "no results".into(),
                });
                last_empty = Some(engine);
            }
            Err(reason) => failures.push(EngineFailure { engine, reason }),
        }
    }
    match last_empty {
        Some(engine) => Ok(SearchOutcome {
            engine,
            results: Vec::new(),
            failures,
        }),
        None => Err(SearchError::AllEnginesFailed(failures)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;

    const DDG_PAGE: &str = r#"<div class="result results_links web-result"><div class="links_main">
        <h2 class="result__title"><a class="result__a" href="https://www.rust-lang.org/">Rust</a></h2>
        <a class="result__snippet">A language empowering everyone.</a></div></div>"#;

    const YAHOO_PAGE: &str = r#"<div class="algo-sr"><h3><a href="https://www.rust-lang.org/">Rust</a></h3>
        <p>A language empowering everyone.</p></div>"#;

    /// Answers each engine's page from `pages` (by engine), failing others.
    struct Pages {
        pages: HashMap<SearchEngine, Result<&'static str, &'static str>>,
        loaded: Mutex<Vec<String>>,
    }

    impl ResultsPageLoader for Pages {
        fn load(&self, url: String, _t: u64) -> BoxFuture<'static, Result<String, String>> {
            self.loaded.lock().unwrap().push(url.clone());
            let engine = SearchEngine::ALL
                .into_iter()
                .find(|e| url.starts_with(&e.results_url("")[..20]))
                .unwrap();
            let page = self
                .pages
                .get(&engine)
                .copied()
                .unwrap_or(Err("timed out"))
                .map(str::to_string)
                .map_err(str::to_string);
            Box::pin(async move { page })
        }
    }

    fn pages(entries: &[(SearchEngine, Result<&'static str, &'static str>)]) -> Pages {
        Pages {
            pages: entries.iter().copied().collect(),
            loaded: Mutex::new(Vec::new()),
        }
    }

    #[tokio::test]
    async fn the_preferred_engine_answers_first() {
        let loader = pages(&[(SearchEngine::DuckDuckGo, Ok(DDG_PAGE))]);
        let outcome = search_with_fallback(
            "rust lang",
            SearchEngine::DuckDuckGo,
            &SearchOptions::default(),
            &loader,
        )
        .await
        .unwrap();
        assert_eq!(outcome.engine, SearchEngine::DuckDuckGo);
        assert_eq!(outcome.results[0].url, "https://www.rust-lang.org/");
        assert!(outcome.failures.is_empty());
        assert_eq!(
            loader.loaded.lock().unwrap().as_slice(),
            ["https://html.duckduckgo.com/html/?q=rust%20lang"]
        );
    }

    #[tokio::test]
    async fn failing_and_empty_engines_fall_through_in_order() {
        let loader = pages(&[
            (SearchEngine::Bing, Err("blocked")),
            (SearchEngine::Yahoo, Ok("<html></html>")),
            (SearchEngine::DuckDuckGo, Ok(DDG_PAGE)),
        ]);
        let outcome = search_with_fallback(
            "rust",
            SearchEngine::Bing,
            &SearchOptions::default(),
            &loader,
        )
        .await
        .unwrap();
        assert_eq!(outcome.engine, SearchEngine::DuckDuckGo);
        let tried: Vec<_> = outcome.failures.iter().map(|f| f.engine).collect();
        assert_eq!(tried, [SearchEngine::Bing]);
        assert!(
            outcome.failures[0]
                .reason
                .contains("Bing is unreachable: blocked")
        );

        let outcome = search_with_fallback(
            "rust",
            SearchEngine::Yahoo,
            &SearchOptions::default(),
            &loader,
        )
        .await
        .unwrap();
        assert_eq!(outcome.engine, SearchEngine::DuckDuckGo);
        let tried: Vec<_> = outcome.failures.iter().map(|f| f.engine).collect();
        assert_eq!(tried, [SearchEngine::Yahoo]);
        assert_eq!(outcome.failures[0].reason, "no results");
    }

    #[tokio::test]
    async fn all_empty_is_an_empty_answer_and_all_failing_an_error() {
        let empty = pages(&[
            (SearchEngine::DuckDuckGo, Ok("")),
            (SearchEngine::Yahoo, Err("down")),
            (SearchEngine::Bing, Err("down")),
        ]);
        let outcome =
            search_with_fallback("q", SearchEngine::Bing, &SearchOptions::default(), &empty)
                .await
                .unwrap();
        assert_eq!(outcome.engine, SearchEngine::DuckDuckGo);
        assert!(outcome.results.is_empty());

        let failing = pages(&[]);
        match search_with_fallback(
            "q",
            SearchEngine::Yahoo,
            &SearchOptions::default(),
            &failing,
        )
        .await
        {
            Err(SearchError::AllEnginesFailed(failures)) => assert_eq!(failures.len(), 3),
            other => panic!("{other:?}"),
        }
    }

    #[tokio::test]
    async fn a_blank_query_runs_no_engine() {
        let loader = pages(&[]);
        assert_eq!(
            search_with_fallback("  ", SearchEngine::Bing, &SearchOptions::default(), &loader)
                .await,
            Err(SearchError::InvalidQuery)
        );
        assert!(loader.loaded.lock().unwrap().is_empty());
    }

    /// Serves `body` (with `status`) to every request; `None` accepts and
    /// never answers.
    async fn serp_server(reply: Option<(&'static str, String)>) -> String {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let reply = reply.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let _ = socket.read(&mut buf).await;
                    let Some((status, body)) = reply else {
                        tokio::time::sleep(Duration::from_secs(30)).await;
                        return;
                    };
                    let response = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                });
            }
        });
        base
    }

    fn padded(page: &str) -> String {
        format!("{page}<!--{}-->", "x".repeat(600))
    }

    #[tokio::test]
    async fn the_http_tier_needs_500_bytes_and_a_reachable_engine() {
        // Exactly 500 bytes is a page; one byte less is a challenge shell.
        let exact = serp_server(Some(("200 OK", "x".repeat(500)))).await;
        assert_eq!(
            http_results_page(&exact, Duration::from_secs(5)).await,
            HttpPage::Fetched("x".repeat(500))
        );
        let short = serp_server(Some(("200 OK", "x".repeat(499)))).await;
        assert_eq!(
            http_results_page(&short, Duration::from_secs(5)).await,
            HttpPage::Unusable
        );
        // A refused connection is not a timeout: the browsers may still get
        // through, so it is unusable rather than unreachable.
        let closed = {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            format!("http://{}", listener.local_addr().unwrap())
        };
        assert_eq!(
            http_results_page(&closed, Duration::from_secs(5)).await,
            HttpPage::Unusable
        );
    }

    #[tokio::test]
    async fn the_http_tier_answers_before_any_browser() {
        let base = serp_server(Some(("200 OK", padded(DDG_PAGE)))).await;
        assert_eq!(
            http_results_page(&base, Duration::from_secs(5)).await,
            HttpPage::Fetched(padded(DDG_PAGE))
        );
        let tiny = serp_server(Some(("200 OK", "<html></html>".into()))).await;
        assert_eq!(
            http_results_page(&tiny, Duration::from_secs(5)).await,
            HttpPage::Unusable
        );
        let refused = serp_server(Some(("403 Forbidden", padded("blocked")))).await;
        assert_eq!(
            http_results_page(&refused, Duration::from_secs(5)).await,
            HttpPage::Unusable
        );
        let silent = serp_server(None).await;
        assert_eq!(
            http_results_page(&silent, Duration::from_millis(200)).await,
            HttpPage::Unreachable
        );
    }

    #[tokio::test]
    async fn page_tiers_run_in_order_until_one_has_results() {
        let failing = pages(&[]);
        let empty = pages(&[(SearchEngine::Yahoo, Ok("<html></html>"))]);
        let answering = pages(&[(SearchEngine::Yahoo, Ok(YAHOO_PAGE))]);
        let never = pages(&[(SearchEngine::Yahoo, Ok(YAHOO_PAGE))]);
        let outcome = search_with_tiers(
            "rust",
            SearchEngine::Yahoo,
            &SearchOptions::default(),
            &[&failing, &empty, &answering, &never],
        )
        .await
        .unwrap();
        assert_eq!(outcome.engine, SearchEngine::Yahoo);
        assert_eq!(outcome.results.len(), 1);
        assert!(never.loaded.lock().unwrap().is_empty());

        // A page that loaded empty beats a later tier's failure.
        let results = search_engine_tiers(
            SearchEngine::Yahoo,
            "rust",
            &SearchOptions::default(),
            &[&empty, &failing],
            SERP_HTTP_TIMEOUT,
        )
        .await
        .unwrap();
        assert!(results.is_empty());

        let error = search_engine_tiers(
            SearchEngine::Yahoo,
            "rust",
            &SearchOptions::default(),
            &[],
            SERP_HTTP_TIMEOUT,
        )
        .await
        .unwrap_err();
        assert_eq!(error, "Yahoo is unreachable: no browser to load it");
    }

    #[test]
    fn providers_and_engines_convert_both_ways() {
        for engine in SearchEngine::ALL {
            assert_eq!(SearchEngine::from(SearchProvider::from(engine)), engine);
        }
    }
}
