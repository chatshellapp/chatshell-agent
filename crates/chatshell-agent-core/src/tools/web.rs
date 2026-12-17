//! The mobile apps' `web_search` and `web_fetch` tools, run by core over
//! [`crate::web_search_chain`] and [`crate::web_fetch_chain`]. The app
//! supplies only its browser: a results-page loader for search and a page
//! renderer for fetch.

use std::sync::Arc;

use rig::tool::{Tool, ToolContext, ToolErrorKind, ToolExecutionError};
use serde_json::Value;

use crate::web_fetch_chain::{FetchOptions, PageRenderer, fetch_page};
use crate::web_search_chain::{
    ResultsPageLoader, SearchEngine, SearchError, SearchOptions, search_with_fallback,
};

/// The most results one call may ask for.
const MAX_SEARCH_RESULTS: usize = 20;
/// The most characters one fetch may ask for.
const MAX_FETCH_CHARS: usize = 100_000;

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

/// `web_search`: the user's engine first (or the one the model names),
/// then the others.
#[derive(Clone)]
pub struct WebSearchTool {
    preferred: SearchEngine,
    options: SearchOptions,
    loader: Arc<dyn ResultsPageLoader>,
}

impl WebSearchTool {
    pub fn new(
        preferred: SearchEngine,
        options: SearchOptions,
        loader: Arc<dyn ResultsPageLoader>,
    ) -> Self {
        Self {
            preferred,
            options,
            loader,
        }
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
        if let Some(max) = positive_arg(&args, "max_results") {
            options.max_results = max.min(MAX_SEARCH_RESULTS);
        }
        tracing::info!("🔧 [tool-call] web_search via {}", preferred.display_name());
        let outcome = search_with_fallback(query, preferred, &options, self.loader.as_ref())
            .await
            .map_err(|error| match error {
                SearchError::InvalidQuery => invalid_args("the search query is empty"),
                SearchError::AllEnginesFailed(failures) => WebToolError(format!(
                    "every search engine failed: {}",
                    failures
                        .iter()
                        .map(|f| format!("{} ({})", f.engine.display_name(), f.reason))
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
            })?;
        Ok(format_search_results(query, &outcome.results))
    }
}

/// The result list the apps' tool-call views parse.
pub fn format_search_results(query: &str, results: &[crate::SearchResult]) -> String {
    if results.is_empty() {
        return format!("No results found for '{query}'.");
    }
    results
        .iter()
        .enumerate()
        .map(|(i, r)| format!("{}. {}\n   {}\n   {}", i + 1, r.title, r.url, r.snippet))
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// `web_fetch`: HTTP, then the app's renderer, then Jina with a key.
#[derive(Clone)]
pub struct WebFetchTool {
    options: FetchOptions,
    renderer: Option<Arc<dyn PageRenderer>>,
}

impl WebFetchTool {
    pub fn new(options: FetchOptions, renderer: Option<Arc<dyn PageRenderer>>) -> Self {
        Self { options, renderer }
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
        let mut options = self.options.clone();
        if let Some(max) = positive_arg(&args, "max_chars") {
            options.max_chars = Some(max.min(MAX_FETCH_CHARS));
        }
        tracing::info!("🔧 [tool-call] web_fetch");
        let page = fetch_page(url, &options, self.renderer.as_deref()).await;
        if page.content.trim().is_empty()
            && let Some(error) = &page.extraction_error
        {
            return Err(WebToolError(format!("could not fetch {url}: {error}")));
        }
        Ok(format_fetched_page(&page))
    }
}

/// A fetched page as the model reads it.
pub fn format_fetched_page(page: &crate::FetchedResource) -> String {
    let mut parts = Vec::new();
    if let Some(title) = &page.title {
        parts.push(format!("Title: {title}"));
    }
    if let Some(description) = &page.description {
        parts.push(format!("Description: {description}"));
    }
    if let Some(error) = &page.extraction_error {
        parts.push(format!("Error: {error}"));
    }
    if !page.content.trim().is_empty() {
        parts.push(format!("Content:\n{}", page.content));
    }
    if parts.is_empty() {
        "No content extracted.".to_string()
    } else {
        parts.join("\n")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::future::BoxFuture;
    use std::sync::Mutex;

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
        ) -> BoxFuture<'static, crate::web_fetch::FetchedWebResource> {
            Box::pin(async move {
                let mut page = crate::web_fetch::FetchedWebResource::error(
                    &url,
                    String::new(),
                    String::new(),
                    None,
                );
                page.extraction_error = None;
                page.title = Some("Rendered".into());
                page.content = "x".repeat(max_chars.unwrap_or(10).min(10));
                page
            })
        }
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
        assert_eq!(
            output,
            "1. Rust\n   https://www.rust-lang.org/\n   A language."
        );
        assert_eq!(loader.loaded.lock().unwrap().len(), 1, "no fallback needed");

        // The user's engine (Bing) fails; DuckDuckGo follows.
        tool.call(&mut context, serde_json::json!({"query": "rust"}))
            .await
            .unwrap();
        assert!(loader.loaded.lock().unwrap()[1].contains("bing.com"));

        let error = tool
            .call(&mut context, serde_json::json!({"q": "rust"}))
            .await
            .unwrap_err();
        assert_eq!(error.0, "missing required argument 'query'");
    }

    #[tokio::test]
    async fn fetch_goes_to_the_renderer_and_honors_max_chars() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/page", listener.local_addr().unwrap());
        drop(listener);
        let tool = WebFetchTool::new(FetchOptions::default(), Some(Arc::new(Rendered)));
        let mut context = ToolContext::default();
        let output = tool
            .call(
                &mut context,
                serde_json::json!({"url": url, "max_chars": 3}),
            )
            .await
            .unwrap();
        assert_eq!(output, "Title: Rendered\nContent:\nxxx");

        let without_browser = WebFetchTool::new(FetchOptions::default(), None);
        let error = without_browser
            .call(&mut context, serde_json::json!({"url": url}))
            .await
            .unwrap_err();
        assert!(error.0.starts_with("could not fetch"), "{}", error.0);
    }
}
