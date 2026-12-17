//! Web fetch (HTTP, Jina Reader) and web search result parsing.

use super::*;
use chatshell_agent_core as core;

// ---------------------------------------------------------------------------
// Web fetch - HTTP + Jina Reader. Same RUNTIME + oneshot pattern as MCP.
// ---------------------------------------------------------------------------

/// Fetch a web resource via HTTP and extract its main content. For HTML,
/// uses Readability + htmd (HTML-to-markdown). For JSON/XML, formats as a
/// code block. `max_chars` truncates the output (None = no limit).
/// `needs_browser` marks a client-rendered page to fetch again in the
/// platform WebView.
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
            content_format: String::new(),
            extraction_error: Some("Runtime dropped".to_string()),
            needs_browser: false,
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
            content_format: String::new(),
            extraction_error: Some("Runtime dropped".to_string()),
            needs_browser: false,
        },
    }
}

/// Process HTML rendered by the platform WebView the way desktop's browser
/// tiers do: favicon, Readability article extraction, HTML-to-markdown.
/// `max_chars` truncates the output (None = no limit).
#[uniffi::export]
pub fn process_browser_html(url: String, html: String, max_chars: Option<u64>) -> FetchedResource {
    core::web_fetch::process_browser_html(&url, &html, max_chars.map(|n| n as usize)).into()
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
