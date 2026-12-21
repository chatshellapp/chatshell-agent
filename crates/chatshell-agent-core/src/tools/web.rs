//! The `web_search` and `web_fetch` tools every app runs, over
//! [`crate::web_search_chain`] and [`crate::web_fetch_chain`]. The app
//! supplies only its browsers: results-page loaders for search and page
//! renderers for fetch, in the order to try them (desktop: Obscura, the
//! system WebView, headless Chrome; mobile: the WebView).

use std::collections::VecDeque;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use rig::tool::{Tool, ToolContext, ToolErrorKind, ToolExecutionError};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::SearchResult;
use crate::web_fetch::FetchedWebResource;
use crate::web_fetch_chain::{FetchMode, FetchOptions, PageRenderer, fetch_resource};
use crate::web_search_chain::{
    ResultsPageLoader, SearchEngine, SearchError, SearchOptions, SearchOutcome, search_with_tiers,
};

/// Results per search when the app does not set a number.
pub const DEFAULT_SEARCH_RESULTS: usize = 5;
/// The most results one call may ask for.
const MAX_SEARCH_RESULTS: usize = 20;
/// Characters per fetch when neither the model nor the app sets a limit.
pub const DEFAULT_FETCH_CHARS: usize = 50_000;
/// The most characters one fetch may ask for.
const MAX_FETCH_CHARS: usize = 100_000;
/// The most characters of one page kept for reading in parts.
const MAX_PAGE_CHARS: usize = 1_000_000;
/// How long a fetched page is reused, so reading it in parts fetches once.
const PAGE_CACHE_TTL: Duration = Duration::from_secs(15 * 60);
/// How many fetched pages are kept.
const PAGE_CACHE_ENTRIES: usize = 16;

/// The web tools one turn offers; `None` leaves a tool out.
#[derive(Clone, Default)]
pub struct WebTools {
    pub search: Option<WebSearchTool>,
    pub fetch: Option<WebFetchTool>,
}

impl std::fmt::Debug for WebTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WebTools")
            .field("search", &self.search.is_some())
            .field("fetch", &self.fetch.is_some())
            .finish()
    }
}

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct WebToolError(String);

fn invalid_args(message: &str) -> WebToolError {
    WebToolError(message.to_string())
}

fn to_execution_error(error: WebToolError) -> ToolExecutionError {
    ToolExecutionError::new(ToolErrorKind::Other, error.0.clone()).with_model_feedback(error.0)
}

fn positive_arg(args: &Value, key: &str) -> Option<usize> {
    args.get(key)
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite() && *n >= 1.0)
        .map(|n| n as usize)
}

// ---------------------------------------------------------------------------
// web_search
// ---------------------------------------------------------------------------

/// `web_search`: the user's engine first, then the others. The model may
/// still pass `provider` (not advertised: engine choice is a setting).
#[derive(Clone)]
pub struct WebSearchTool {
    preferred: SearchEngine,
    options: SearchOptions,
    loaders: Vec<Arc<dyn ResultsPageLoader>>,
}

impl WebSearchTool {
    /// One page loader (the mobile apps' WebView).
    pub fn new(
        preferred: SearchEngine,
        options: SearchOptions,
        loader: Arc<dyn ResultsPageLoader>,
    ) -> Self {
        Self::with_tiers(preferred, options, vec![loader])
    }

    /// Several page loaders, tried in order for each engine.
    pub fn with_tiers(
        preferred: SearchEngine,
        options: SearchOptions,
        loaders: Vec<Arc<dyn ResultsPageLoader>>,
    ) -> Self {
        Self {
            preferred,
            options,
            loaders,
        }
    }

    pub fn preferred(&self) -> SearchEngine {
        self.preferred
    }
}

fn engine_named(name: &str) -> Option<SearchEngine> {
    match name.trim().to_ascii_lowercase().as_str() {
        "duckduckgo" => Some(SearchEngine::DuckDuckGo),
        "yahoo" => Some(SearchEngine::Yahoo),
        "bing" => Some(SearchEngine::Bing),
        _ => None,
    }
}

impl Tool for WebSearchTool {
    const NAME: &'static str = "web_search";

    type Error = WebToolError;
    type Args = Value;
    type Output = String;

    fn description(&self) -> String {
        crate::tool_definitions::web_search_definition().description
    }

    fn parameters(&self) -> Value {
        serde_json::from_str(&crate::tool_definitions::web_search_definition().parameters_json)
            .unwrap_or_default()
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        to_execution_error(error)
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        let query = args
            .get("query")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid_args("missing required argument 'query'"))?;
        let preferred = args
            .get("provider")
            .and_then(Value::as_str)
            .and_then(engine_named)
            .unwrap_or(self.preferred);
        let mut options = self.options.clone();
        options.max_results = positive_arg(&args, "max_results")
            .unwrap_or(self.options.max_results)
            .min(MAX_SEARCH_RESULTS);
        tracing::info!(
            "🔧 [tool-call] web_search: query=\"{query}\" max_results={} via {}",
            options.max_results,
            preferred.display_name()
        );
        let loaders: Vec<&dyn ResultsPageLoader> =
            self.loaders.iter().map(|l| l.as_ref()).collect();
        let outcome = search_with_tiers(query, preferred, &options, &loaders)
            .await
            .map_err(|error| match error {
                SearchError::InvalidQuery => invalid_args("the search query is empty"),
                SearchError::AllEnginesFailed(failures) => WebToolError(format!(
                    "All search engines failed: {}",
                    failures
                        .iter()
                        .map(|f| format!("{} ({})", f.engine.display_name(), f.reason))
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
            })?;
        tracing::info!(
            "🔧 [tool-result] web_search: returned {} results from {}",
            outcome.results.len(),
            outcome.engine.display_name()
        );
        Ok(format_search_outcome(query, &outcome))
    }
}

/// A `web_search` result as stored with the tool call: the JSON the model
/// reads is also what the apps' result views parse.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchOutput {
    pub query: String,
    /// The engine that served the results.
    pub engine: String,
    /// Which engines failed before it, when any did.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    pub results: Vec<SearchOutputResult>,
}

/// One result in a [`SearchOutput`], with the id the model cites it by.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchOutputResult {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub id: String,
    pub title: String,
    pub url: String,
    pub snippet: String,
}

impl From<SearchOutputResult> for SearchResult {
    fn from(result: SearchOutputResult) -> Self {
        Self {
            title: result.title,
            url: result.url,
            snippet: result.snippet,
        }
    }
}

impl SearchOutput {
    pub fn new(query: &str, outcome: &SearchOutcome) -> Self {
        let engine = outcome.engine.display_name();
        let note = (!outcome.failures.is_empty()).then(|| {
            let attempted: Vec<String> = outcome
                .failures
                .iter()
                .map(|f| format!("{} ({})", f.engine.display_name(), f.reason))
                .collect();
            format!(
                "Earlier engines returned nothing: {}. These results came from {engine}.",
                attempted.join(", ")
            )
        });
        Self {
            query: query.to_string(),
            engine: engine.to_string(),
            note,
            results: outcome
                .results
                .iter()
                .map(|r| SearchOutputResult {
                    id: crate::citations::new_citation_id(),
                    title: r.title.clone(),
                    url: r.url.clone(),
                    snippet: r.snippet.clone(),
                })
                .collect(),
        }
    }
}

/// The search results as the model (and the apps' result views) read them.
pub fn format_search_outcome(query: &str, outcome: &SearchOutcome) -> String {
    serde_json::to_string_pretty(&SearchOutput::new(query, outcome))
        .unwrap_or_else(|error| format!("{{\"error\": \"{error}\"}}"))
}

/// The results in a stored `web_search` output, for the apps' result
/// views. Reads the JSON [`format_search_outcome`] writes, and the two text
/// formats older conversations saved: the markdown list ("### N. title",
/// "**URL:** ...") and the plain list ("N. title", the URL, then the
/// snippet, entries separated by a blank line).
pub fn parse_search_output(output: &str) -> Vec<SearchResult> {
    if let Ok(parsed) = serde_json::from_str::<SearchOutput>(output) {
        return parsed.results.into_iter().map(Into::into).collect();
    }
    let markdown = output.starts_with("## Search Results for:")
        || output.lines().any(|line| line.starts_with("### "));
    if markdown {
        parse_markdown_results(output)
    } else {
        parse_plain_results(output)
    }
}

/// "N. " at the start of a title; anchored, so "Dr. Who" and "Node.js"
/// keep their dots.
fn strip_number_marker(title: &str) -> &str {
    let digits = title.len() - title.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    if digits == 0 {
        return title;
    }
    match title[digits..].strip_prefix('.') {
        Some(rest) if rest.starts_with(char::is_whitespace) => rest.trim_start(),
        _ => title,
    }
}

fn parse_markdown_results(output: &str) -> Vec<SearchResult> {
    let mut results = Vec::new();
    let mut current: Option<(SearchResult, Vec<&str>)> = None;
    let mut finish = |entry: Option<(SearchResult, Vec<&str>)>| {
        if let Some((mut result, snippet)) = entry {
            result.snippet = snippet.join(" ");
            results.push(result);
        }
    };
    for line in output.lines() {
        if let Some(title) = line.strip_prefix("### ") {
            finish(current.take());
            let result = SearchResult {
                title: strip_number_marker(title.trim()).to_string(),
                url: String::new(),
                snippet: String::new(),
            };
            current = Some((result, Vec::new()));
            continue;
        }
        let Some((result, snippet)) = current.as_mut() else {
            continue;
        };
        let line = line.trim();
        if let Some(url) = line.strip_prefix("**URL:**") {
            result.url = url.trim().to_string();
        } else if !line.is_empty() && line != "---" {
            snippet.push(line);
        }
    }
    finish(current);
    results
}

fn parse_plain_results(output: &str) -> Vec<SearchResult> {
    output
        .split("\n\n")
        .filter_map(|block| {
            let lines: Vec<&str> = block
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            // A single line is a message ("No results found ..."), not a result.
            if lines.len() < 2 {
                return None;
            }
            Some(SearchResult {
                title: strip_number_marker(lines[0]).to_string(),
                url: lines[1].to_string(),
                snippet: lines[2..].join(" "),
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// web_fetch
// ---------------------------------------------------------------------------

/// The retrieval mode the model picks per call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WebFetchMode {
    /// The app's configured chain: HTTP, then its browsers (or Jina).
    #[default]
    Auto,
    /// Plain HTTP with extraction, no browser.
    HttpOnly,
    /// The HTTP body without readability extraction.
    Raw,
}

impl WebFetchMode {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "auto" => Some(Self::Auto),
            "http_only" => Some(Self::HttpOnly),
            "raw" => Some(Self::Raw),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::HttpOnly => "http_only",
            Self::Raw => "raw",
        }
    }
}

/// `web_fetch`: the app's configured chain, or plain HTTP / the raw body
/// when the model asks. Direct image URLs are steered to `read`.
#[derive(Clone)]
pub struct WebFetchTool {
    options: FetchOptions,
    renderers: Vec<Arc<dyn PageRenderer>>,
}

impl WebFetchTool {
    /// At most one renderer (the mobile apps' WebView).
    pub fn new(options: FetchOptions, renderer: Option<Arc<dyn PageRenderer>>) -> Self {
        Self::with_renderers(options, renderer.into_iter().collect())
    }

    /// Several renderers, tried in order.
    pub fn with_renderers(options: FetchOptions, renderers: Vec<Arc<dyn PageRenderer>>) -> Self {
        Self { options, renderers }
    }

    pub fn options(&self) -> &FetchOptions {
        &self.options
    }

    /// Fetch `url` in `mode` and return the text the model reads: at most
    /// `max_chars` characters from `start_index` on. The whole page is
    /// fetched once and reused for [`PAGE_CACHE_TTL`], so reading a long
    /// page in parts does not fetch it again.
    pub async fn fetch(
        &self,
        url: &str,
        max_chars: Option<usize>,
        start_index: usize,
        mode: WebFetchMode,
    ) -> Result<String, WebToolError> {
        let max_chars = max_chars
            .or(self.options.max_chars)
            .unwrap_or(DEFAULT_FETCH_CHARS)
            .min(MAX_FETCH_CHARS);
        tracing::info!(
            "🔧 [tool-call] web_fetch: url=\"{url}\" max_chars={max_chars} start_index={start_index} mode={}",
            mode.as_str()
        );
        let resource = match PAGE_CACHE.get(url, mode) {
            Some(resource) => resource,
            None => {
                let resource = Arc::new(self.fetch_page(url, mode).await);
                if let Some(error) = &resource.extraction_error {
                    tracing::warn!("🔧 [tool-error] web_fetch failed: {error}");
                    return Err(WebToolError(format!("Failed to fetch {url}: {error}")));
                }
                // A partial page may come back whole on a later try.
                if !resource.metadata.partial {
                    PAGE_CACHE.put(url, mode, resource.clone());
                }
                resource
            }
        };
        let page = PageWindow::of(&resource.content, start_index, max_chars).ok_or_else(|| {
            WebToolError(format!(
                "start_index {start_index} is past the end of the page ({} characters)",
                resource.content.chars().count()
            ))
        })?;
        tracing::info!(
            "🔧 [tool-result] web_fetch: characters {}..{} of {} from \"{}\" (tier={:?}, partial={})",
            page.start,
            page.end,
            page.total,
            resource.title.as_deref().unwrap_or("(no title)"),
            resource.metadata.tier,
            resource.metadata.partial
        );
        Ok(format_fetch_output(&resource, mode, &page))
    }

    async fn fetch_page(&self, url: &str, mode: WebFetchMode) -> FetchedWebResource {
        let limit = Some(MAX_PAGE_CHARS);
        match mode {
            WebFetchMode::Auto => {
                let options = FetchOptions {
                    max_chars: limit,
                    ..self.options.clone()
                };
                let renderers: Vec<&dyn PageRenderer> =
                    self.renderers.iter().map(|r| r.as_ref()).collect();
                fetch_resource(url, &options, &renderers).await
            }
            // The model asked for plain HTTP: the app's mode (Jina, a
            // browser) does not apply to this call.
            WebFetchMode::HttpOnly => {
                let options = FetchOptions {
                    mode: FetchMode::HttpOnly,
                    max_chars: limit,
                    jina_api_key: None,
                };
                fetch_resource(url, &options, &[]).await
            }
            WebFetchMode::Raw => crate::web_fetch::fetch_raw_http(url, limit).await,
        }
    }
}

/// Recently fetched pages, newest last.
struct PageCache(Mutex<VecDeque<CachedPage>>);

struct CachedPage {
    url: String,
    mode: WebFetchMode,
    fetched_at: Instant,
    resource: Arc<FetchedWebResource>,
}

static PAGE_CACHE: LazyLock<PageCache> = LazyLock::new(|| PageCache(Mutex::new(VecDeque::new())));

impl PageCache {
    fn get(&self, url: &str, mode: WebFetchMode) -> Option<Arc<FetchedWebResource>> {
        let mut pages = self.0.lock().ok()?;
        pages.retain(|page| page.fetched_at.elapsed() < PAGE_CACHE_TTL);
        pages
            .iter()
            .find(|page| page.url == url && page.mode == mode)
            .map(|page| page.resource.clone())
    }

    fn put(&self, url: &str, mode: WebFetchMode, resource: Arc<FetchedWebResource>) {
        let Ok(mut pages) = self.0.lock() else {
            return;
        };
        pages.retain(|page| !(page.url == url && page.mode == mode));
        if pages.len() >= PAGE_CACHE_ENTRIES {
            pages.pop_front();
        }
        pages.push_back(CachedPage {
            url: url.to_string(),
            mode,
            fetched_at: Instant::now(),
            resource,
        });
    }
}

/// The part of a page one call returns, in characters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageWindow {
    pub start: usize,
    pub end: usize,
    pub total: usize,
    pub text: String,
}

impl PageWindow {
    /// At most `len` characters of `content` from `start`; `None` when
    /// `start` is past the end of a non-empty page.
    pub fn of(content: &str, start: usize, len: usize) -> Option<Self> {
        let total = content.chars().count();
        if start > 0 && start >= total {
            return None;
        }
        let text: String = content.chars().skip(start).take(len).collect();
        let end = start + text.chars().count();
        Some(Self {
            start,
            end,
            total,
            text,
        })
    }

    /// Where the next part starts, when the page goes on.
    pub fn next_start(&self) -> Option<usize> {
        (self.end < self.total).then_some(self.end)
    }
}

impl Tool for WebFetchTool {
    const NAME: &'static str = "web_fetch";

    type Error = WebToolError;
    type Args = Value;
    type Output = String;

    fn description(&self) -> String {
        crate::tool_definitions::web_fetch_definition().description
    }

    fn parameters(&self) -> Value {
        serde_json::from_str(&crate::tool_definitions::web_fetch_definition().parameters_json)
            .unwrap_or_default()
    }

    fn map_error(&self, error: Self::Error) -> ToolExecutionError {
        to_execution_error(error)
    }

    async fn call(
        &self,
        _context: &mut ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        let url = args
            .get("url")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|url| !url.is_empty())
            .ok_or_else(|| invalid_args("missing required argument 'url'"))?;
        let mode = match args.get("mode").and_then(Value::as_str) {
            None => WebFetchMode::Auto,
            Some(mode) => WebFetchMode::parse(mode).ok_or_else(|| {
                WebToolError(format!(
                    "unknown mode '{mode}': use \"auto\", \"http_only\" or \"raw\""
                ))
            })?,
        };
        let start_index = match args.get("start_index") {
            None | Some(Value::Null) => 0,
            Some(value) => value
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| invalid_args("start_index must be a non-negative integer"))?,
        };
        self.fetch(url, positive_arg(&args, "max_chars"), start_index, mode)
            .await
    }
}

/// A fetched page as the model reads it: title, a fetch report (which tier
/// produced it, whether a browser took over, whether it is partial, which
/// part of the page this is), then the content.
pub fn format_fetch_output(
    resource: &FetchedWebResource,
    mode: WebFetchMode,
    page: &PageWindow,
) -> String {
    let mut output = String::new();
    if let Some(title) = &resource.title {
        output.push_str(&format!("# {title}\n\n"));
    }
    // The fetch report lets the model retry in another mode instead of
    // trusting a page that silently came back incomplete.
    output.push_str(&format!("**URL:** {}\n", resource.url));
    output.push_str(&format!(
        "{}{}\n",
        crate::citations::FETCH_CITATION_LABEL,
        crate::citations::new_citation_id()
    ));
    output.push_str(&format!("**Content Type:** {}\n", resource.mime_type));
    output.push_str(&format!(
        "**Content Format:** {}\n",
        resource.content_format
    ));
    output.push_str(&format!(
        "**Fetch:** mode={}, tier={}, escalated={}, partial={}\n",
        mode.as_str(),
        resource.metadata.tier.as_deref().unwrap_or("unknown"),
        resource.metadata.escalated,
        resource.metadata.partial
    ));
    if resource.metadata.partial {
        output.push_str(
            "**Warning:** The browser fallback failed; this is the plain-HTTP result and \
             may be incomplete. Retry with mode=\"auto\" later, or use `read` on the URL \
             for the raw source.\n",
        );
    }
    if page.start > 0 || page.next_start().is_some() {
        output.push_str(&format!(
            "**Range:** characters {}-{} of {}\n",
            page.start, page.end, page.total
        ));
    }
    if let Some(next) = page.next_start() {
        output.push_str(&format!(
            "**More:** the page continues; call web_fetch again with start_index={next} \
             to keep reading.\n"
        ));
    }
    if resource.metadata.truncated {
        output.push_str(&format!(
            "**Note:** The page was cut at {MAX_PAGE_CHARS} characters.\n"
        ));
    }
    output.push_str("\n---\n\n");
    output.push_str(&page.text);
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::web_search_chain::EngineFailure;
    use futures::future::BoxFuture;
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const DDG_PAGE: &str = r#"<div class="result results_links web-result"><div class="links_main">
        <h2 class="result__title"><a class="result__a" href="https://www.rust-lang.org/">Rust</a></h2>
        <a class="result__snippet">A language.</a></div></div>"#;

    #[derive(Default)]
    struct Pages {
        loaded: Mutex<Vec<String>>,
    }

    impl ResultsPageLoader for Pages {
        fn load(&self, url: String, _t: u64) -> BoxFuture<'static, Result<String, String>> {
            self.loaded.lock().unwrap().push(url.clone());
            let page = if url.contains("duckduckgo") {
                Ok(DDG_PAGE.to_string())
            } else {
                Err("blocked".to_string())
            };
            Box::pin(async move { page })
        }
    }

    struct Rendered;

    impl PageRenderer for Rendered {
        fn render(
            &self,
            url: String,
            max_chars: Option<usize>,
        ) -> BoxFuture<'static, FetchedWebResource> {
            Box::pin(async move {
                let mut page = FetchedWebResource::error(&url, String::new(), String::new(), None)
                    .with_tier("webview");
                page.extraction_error = None;
                page.title = Some("Rendered".into());
                page.content = "x".repeat(max_chars.unwrap_or(10).min(10));
                page
            })
        }
    }

    async fn serve_one_response(content_type: &str, body: Vec<u8>) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let content_type = content_type.to_string();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 2048];
            let _ = socket.read(&mut request).await;
            let headers = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                content_type,
                body.len()
            );
            socket.write_all(headers.as_bytes()).await.unwrap();
            socket.write_all(&body).await.unwrap();
        });
        format!("http://{address}/page")
    }

    fn closed_url() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/page", listener.local_addr().unwrap());
        drop(listener);
        url
    }

    fn search_tool(loader: Arc<Pages>) -> WebSearchTool {
        WebSearchTool::new(SearchEngine::Bing, SearchOptions::default(), loader)
    }

    #[tokio::test]
    async fn search_honors_the_model_engine_and_formats_results() {
        let loader = Arc::new(Pages::default());
        let tool = search_tool(loader.clone());
        let mut context = ToolContext::default();
        let output = tool
            .call(
                &mut context,
                serde_json::json!({"query": "rust", "provider": "duckduckgo"}),
            )
            .await
            .unwrap();
        let mut parsed = serde_json::from_str::<Value>(&output).unwrap();
        // Each result carries a fresh citation id.
        let id = parsed["results"][0]["id"].take();
        assert!(id.as_str().is_some_and(|id| id.len() == 6), "{output}");
        parsed["results"][0].as_object_mut().unwrap().remove("id");
        assert_eq!(
            parsed,
            serde_json::json!({
                "query": "rust",
                "engine": "DuckDuckGo",
                "results": [
                    {"title": "Rust", "url": "https://www.rust-lang.org/", "snippet": "A language."}
                ]
            })
        );
        assert_eq!(loader.loaded.lock().unwrap().len(), 1, "no fallback needed");

        // The user's engine (Bing) fails; DuckDuckGo follows, and says so.
        let output = tool
            .call(&mut context, serde_json::json!({"query": "rust"}))
            .await
            .unwrap();
        assert!(loader.loaded.lock().unwrap()[1].contains("bing.com"));
        assert!(
            output.contains("\"note\": \"Earlier engines returned nothing: Bing ("),
            "{output}"
        );

        let error = tool
            .call(&mut context, serde_json::json!({"q": "rust"}))
            .await
            .unwrap_err();
        assert_eq!(error.0, "missing required argument 'query'");
    }

    /// A DuckDuckGo page with `count` results.
    struct ManyResults(usize);

    impl ResultsPageLoader for ManyResults {
        fn load(&self, url: String, _t: u64) -> BoxFuture<'static, Result<String, String>> {
            let page = (0..self.0)
                .map(|i| {
                    format!(
                        r#"<div class="result results_links web-result"><div class="links_main">
                        <h2 class="result__title"><a class="result__a" href="https://example.com/{i}">Result {i}</a></h2>
                        <a class="result__snippet">Snippet {i}.</a></div></div>"#
                    )
                })
                .collect::<String>();
            let page = if url.contains("duckduckgo") {
                Ok(page)
            } else {
                Err("blocked".to_string())
            };
            Box::pin(async move { page })
        }
    }

    #[tokio::test]
    async fn search_result_count_defaults_to_the_app_and_is_capped() {
        let tool = WebSearchTool::new(
            SearchEngine::DuckDuckGo,
            SearchOptions {
                max_results: DEFAULT_SEARCH_RESULTS,
                ..SearchOptions::default()
            },
            Arc::new(ManyResults(30)),
        );
        let mut context = ToolContext::default();
        let mut count = async |args: Value| {
            let output = tool.call(&mut context, args).await.unwrap();
            serde_json::from_str::<Value>(&output).unwrap()["results"]
                .as_array()
                .unwrap()
                .len()
        };

        assert_eq!(count(serde_json::json!({"query": "q"})).await, 5);
        assert_eq!(
            count(serde_json::json!({"query": "q", "max_results": 8})).await,
            8
        );
        // Beyond the cap, and nonsense values that fall back to the default.
        assert_eq!(
            count(serde_json::json!({"query": "q", "max_results": 100})).await,
            MAX_SEARCH_RESULTS
        );
        assert_eq!(
            count(serde_json::json!({"query": "q", "max_results": 0})).await,
            5
        );
        assert_eq!(
            count(serde_json::json!({"query": "q", "max_results": -3})).await,
            5
        );
        assert_eq!(
            count(serde_json::json!({"query": "q", "max_results": "7"})).await,
            5
        );
    }

    #[tokio::test]
    async fn fetch_window_defaults_to_50k_characters_and_is_capped_at_100k() {
        let body = "a".repeat(MAX_FETCH_CHARS + 20_000).into_bytes();
        let url = serve_one_response("text/plain", body).await;
        let tool = WebFetchTool::new(FetchOptions::default(), None);
        let mut context = ToolContext::default();
        let total = MAX_FETCH_CHARS + 20_000;

        let default = tool
            .call(&mut context, serde_json::json!({"url": url, "mode": "raw"}))
            .await
            .unwrap();
        assert!(
            default.contains(&format!(
                "**Range:** characters 0-{DEFAULT_FETCH_CHARS} of {total}"
            )),
            "{}",
            &default[..300]
        );

        // The second call reads the cached page.
        let capped = tool
            .call(
                &mut context,
                serde_json::json!({"url": url, "mode": "raw", "max_chars": 1_000_000}),
            )
            .await
            .unwrap();
        assert!(
            capped.contains(&format!(
                "**Range:** characters 0-{MAX_FETCH_CHARS} of {total}"
            )),
            "{}",
            &capped[..300]
        );
    }

    #[test]
    fn search_definition_documents_fallback_without_engine_choice() {
        let tool = search_tool(Arc::new(Pages::default()));
        let params = tool.parameters();
        let properties = params["properties"].as_object().unwrap();
        assert!(properties.contains_key("query"));
        assert!(properties.contains_key("max_results"));
        assert!(
            !properties.contains_key("provider"),
            "engine choice is a setting"
        );
        let description = tool.description();
        assert!(
            description.contains("fall back automatically"),
            "{description}"
        );
        assert!(description.contains("web_fetch"), "{description}");
    }

    #[test]
    fn search_output_round_trips_through_the_parser() {
        let outcome = SearchOutcome {
            engine: SearchEngine::Yahoo,
            results: vec![
                SearchResult {
                    title: "Node.js guide".into(),
                    url: "https://example.com/node".into(),
                    snippet: "Multi-line\nsnippet".into(),
                },
                SearchResult {
                    title: "Dr. Who".into(),
                    url: "https://example.com/who".into(),
                    snippet: String::new(),
                },
            ],
            failures: vec![EngineFailure {
                engine: SearchEngine::Bing,
                reason: "no results".into(),
            }],
        };
        let parsed = parse_search_output(&format_search_outcome("q", &outcome));
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].title, "Node.js guide");
        assert_eq!(parsed[0].url, "https://example.com/node");
        // Stored as JSON, the snippet comes back exactly.
        assert_eq!(parsed[0].snippet, "Multi-line\nsnippet");
        assert_eq!(parsed[1].title, "Dr. Who");
        assert_eq!(parsed[1].snippet, "");

        let empty = SearchOutcome {
            engine: SearchEngine::Bing,
            results: vec![],
            failures: vec![],
        };
        assert!(parse_search_output(&format_search_outcome("q", &empty)).is_empty());
    }

    #[test]
    fn parser_reads_the_markdown_older_conversations_saved() {
        let output = "## Search Results for: \"rust\"\n\n**Provider:** Bing\n**Results Found:** 2\n\n\
                      ### 1. Node.js guide\n**URL:** https://example.com/node\n\nMulti-line\nsnippet\n\n---\n\n\
                      ### 2. Dr. Who\n**URL:** https://example.com/who\n\n\n\n---\n\n";
        let parsed = parse_search_output(output);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].title, "Node.js guide");
        assert_eq!(parsed[0].url, "https://example.com/node");
        assert_eq!(parsed[0].snippet, "Multi-line snippet");
        assert_eq!(parsed[1].title, "Dr. Who");
        assert_eq!(parsed[1].snippet, "");
        let empty = "## Search Results for: \"x\"\n\n**Provider:** Bing\n**Results Found:** 0\n\n\
                     No results found for this query.\n";
        assert!(parse_search_output(empty).is_empty());
    }

    #[test]
    fn parser_reads_the_plain_list_older_conversations_saved() {
        let output = "1. Rust Lang\n   https://www.rust-lang.org/\n   Systems programming language\n\n\
                      12. Node.js guide\n    https://example.com/node\n    Inner dot survives\n\n\
                      Dr. Who — 2026\n   https://example.com/b\n   No leading digits\n\n\
                      2026. x\n   https://example.com/c\n   Digits then a dot";
        let parsed = parse_search_output(output);
        let titles: Vec<&str> = parsed.iter().map(|r| r.title.as_str()).collect();
        assert_eq!(
            titles,
            ["Rust Lang", "Node.js guide", "Dr. Who — 2026", "x"]
        );
        assert_eq!(parsed[0].url, "https://www.rust-lang.org/");
        assert_eq!(parsed[0].snippet, "Systems programming language");
        assert!(parse_search_output("No results found for 'x'.").is_empty());
        assert_eq!(strip_number_marker("⭐ Guide. Site"), "⭐ Guide. Site");
        assert_eq!(strip_number_marker("3.5 stars"), "3.5 stars");
    }

    #[tokio::test]
    async fn fetch_goes_to_the_renderer_and_reports_the_tier() {
        let url = closed_url();
        let tool = WebFetchTool::new(FetchOptions::default(), Some(Arc::new(Rendered)));
        let mut context = ToolContext::default();
        let output = tool
            .call(
                &mut context,
                serde_json::json!({"url": url, "max_chars": 3}),
            )
            .await
            .unwrap();
        assert!(output.starts_with("# Rendered\n\n"), "{output}");
        // The page carries a citation id the model can cite.
        let source = &crate::citations::citation_sources("web_fetch", &output)[0];
        assert_eq!(
            (source.title.as_str(), source.url.as_str()),
            ("Rendered", url.as_str())
        );
        assert!(
            output.contains("**Fetch:** mode=auto, tier=webview, escalated=false, partial=false"),
            "{output}"
        );
        assert!(output.ends_with("\n---\n\nxxx"), "{output}");

        // Another URL: the page above is cached.
        let without_browser = WebFetchTool::new(FetchOptions::default(), None);
        let error = without_browser
            .call(&mut context, serde_json::json!({"url": closed_url()}))
            .await
            .unwrap_err();
        assert!(error.0.starts_with("Failed to fetch"), "{}", error.0);

        let error = tool
            .call(
                &mut context,
                serde_json::json!({"url": url, "mode": "browser"}),
            )
            .await
            .unwrap_err();
        assert!(error.0.starts_with("unknown mode 'browser'"), "{}", error.0);
    }

    #[tokio::test]
    async fn raw_mode_returns_the_unextracted_body() {
        let html = b"<html><body><p>raw &amp; unfiltered</p></body></html>".to_vec();
        let url = serve_one_response("text/html; charset=utf-8", html).await;
        let tool = WebFetchTool::new(FetchOptions::default(), Some(Arc::new(Rendered)));
        let output = tool.fetch(&url, None, 0, WebFetchMode::Raw).await.unwrap();
        assert!(
            output.contains("**Fetch:** mode=raw, tier=http"),
            "{output}"
        );
        assert!(output.contains("<p>raw &amp; unfiltered</p>"), "{output}");
    }

    #[tokio::test]
    async fn http_only_mode_skips_the_browser() {
        let html = b"<html><body><article><p>extracted</p></article></body></html>".to_vec();
        let url = serve_one_response("text/html", html).await;
        // RendererOnly would never touch HTTP; http_only overrides it.
        let options = FetchOptions {
            mode: FetchMode::RendererOnly,
            ..FetchOptions::default()
        };
        let tool = WebFetchTool::new(options, Some(Arc::new(Rendered)));
        let output = tool
            .fetch(&url, None, 0, WebFetchMode::HttpOnly)
            .await
            .unwrap();
        assert!(
            output.contains("**Fetch:** mode=http_only, tier=http, escalated=false, partial=false"),
            "{output}"
        );
        assert!(output.contains("extracted"), "{output}");
    }

    #[tokio::test]
    async fn long_pages_are_read_in_parts_from_one_fetch() {
        // The server answers once: the second part must come from the cache.
        let url = serve_one_response("text/plain", b"abcdefghijklmnopqrstuvwxyz".to_vec()).await;
        let tool = WebFetchTool::new(FetchOptions::default(), None);
        let mut context = ToolContext::default();

        let first = tool
            .call(
                &mut context,
                serde_json::json!({"url": url, "mode": "raw", "max_chars": 10}),
            )
            .await
            .unwrap();
        assert!(
            first.contains("**Range:** characters 0-10 of 26"),
            "{first}"
        );
        assert!(first.contains("start_index=10"), "{first}");
        assert!(first.ends_with("\n---\n\nabcdefghij"), "{first}");

        let last = tool
            .call(
                &mut context,
                serde_json::json!({"url": url, "mode": "raw", "max_chars": 20, "start_index": 20}),
            )
            .await
            .unwrap();
        assert!(last.contains("**Range:** characters 20-26 of 26"), "{last}");
        assert!(!last.contains("**More:**"), "{last}");
        assert!(last.ends_with("uvwxyz"), "{last}");

        let error = tool
            .call(
                &mut context,
                serde_json::json!({"url": url, "mode": "raw", "start_index": 26}),
            )
            .await
            .unwrap_err();
        assert!(
            error.0.contains("past the end of the page (26 characters)"),
            "{}",
            error.0
        );
        let error = tool
            .call(
                &mut context,
                serde_json::json!({"url": url, "start_index": -1}),
            )
            .await
            .unwrap_err();
        assert_eq!(error.0, "start_index must be a non-negative integer");
    }

    #[test]
    fn page_windows_count_characters_not_bytes() {
        let window = PageWindow::of("héllo wörld", 1, 4).unwrap();
        assert_eq!(window.text, "éllo");
        assert_eq!((window.start, window.end, window.total), (1, 5, 11));
        assert_eq!(window.next_start(), Some(5));
        assert_eq!(PageWindow::of("", 0, 10).unwrap().next_start(), None);
        assert!(PageWindow::of("abc", 3, 1).is_none());
    }

    #[tokio::test]
    async fn direct_images_are_steered_to_read() {
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        png.extend_from_slice(b"payload");
        let url = serve_one_response("image/png", png).await;
        let tool = WebFetchTool::new(FetchOptions::default(), None);
        let output = tool.fetch(&url, None, 0, WebFetchMode::Auto).await.unwrap();
        assert!(output.contains("read tool"), "{output}");
    }

    #[test]
    fn fetch_definition_offers_the_three_modes() {
        let tool = WebFetchTool::new(FetchOptions::default(), None);
        let params = tool.parameters();
        assert_eq!(
            params["properties"]["mode"]["enum"],
            serde_json::json!(["auto", "http_only", "raw"])
        );
        assert!(tool.description().contains("read tool"));
        assert!(tool.description().contains("start_index"));
        assert_eq!(params["properties"]["start_index"]["type"], "integer");
    }
}
