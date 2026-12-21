//! Web fetch shared by every platform: body decoding, content processing
//! (Readability + htmd for HTML, code blocks for JSON and XML), JS-shell
//! detection for escalating to a browser tier, and the HTTP and Jina
//! Reader fetchers the mobile apps use.
//!
//! The browser tiers stay platform-specific (desktop: headless Chrome,
//! Obscura, system WebView; mobile: the platform WebView); their rendered
//! HTML goes through [`process::process_browser_html`] like desktop's. The
//! mobile chain that decides between the tiers is [`crate::web_fetch_chain`].

pub mod extract;
/// Obscura is a desktop subprocess; the mobile apps cannot spawn it.
#[cfg(not(any(target_os = "ios", target_os = "android")))]
pub mod obscura;
pub mod process;
pub mod site_icon;
pub mod spa_detect;
pub mod types;

#[cfg(test)]
mod http_tests;

use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use url::Url;

pub use types::{FetchedWebResource, WebFetchMetadata};

/// A fetched web resource with extracted content.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchedResource {
    pub url: String,
    pub title: Option<String>,
    pub description: Option<String>,
    pub content: String,
    pub mime_type: String,
    /// MIME type of the content as returned (`text/markdown` for processed
    /// HTML, JSON and XML).
    pub content_format: String,
    pub extraction_error: Option<String>,
    /// The page looks client-rendered (or its text reads like a JS gate or
    /// a navigation shell): a browser tier should fetch it again, keeping
    /// this result if that fails.
    pub needs_browser: bool,
}

impl FetchedResource {
    pub fn error(url: &str, mime_type: &str, error: &str) -> Self {
        Self {
            url: url.to_string(),
            title: None,
            description: None,
            content: String::new(),
            mime_type: mime_type.to_string(),
            content_format: mime_type.to_string(),
            extraction_error: Some(error.to_string()),
            needs_browser: false,
        }
    }
}

impl From<FetchedWebResource> for FetchedResource {
    fn from(r: FetchedWebResource) -> Self {
        Self {
            url: r.url,
            title: r.title,
            description: r.description,
            content: r.content,
            mime_type: r.mime_type,
            content_format: r.content_format,
            extraction_error: r.extraction_error,
            needs_browser: false,
        }
    }
}

impl From<FetchedResource> for FetchedWebResource {
    /// A result from a host tier that reports no metadata (the mobile
    /// apps' WebView), stamped now.
    fn from(r: FetchedResource) -> Self {
        Self {
            url: r.url,
            title: r.title,
            description: r.description,
            mime_type: r.mime_type,
            content_format: r.content_format,
            content: r.content,
            extraction_error: r.extraction_error,
            metadata: WebFetchMetadata::now(),
        }
    }
}

/// HTML rendered by a platform browser tier, processed like desktop's
/// browser tiers (favicon, Readability, htmd).
pub fn process_browser_html(url: &str, html: &str, max_chars: Option<usize>) -> FetchedResource {
    process::process_browser_html(url, html, max_chars).into()
}

/// Shared HTTP client with connection pooling.
static HTTP_CLIENT: LazyLock<Client> = LazyLock::new(|| {
    Client::builder()
        .timeout(Duration::from_secs(30))
        .connect_timeout(Duration::from_secs(10))
        .user_agent("Mozilla/5.0 (compatible; ChatShell/1.0)")
        .build()
        .expect("Failed to create HTTP client")
});

/// The pooled client every fetch tier and the hosts' plain HTTP calls share.
pub fn http_client() -> &'static Client {
    &HTTP_CLIENT
}

const JINA_READER_BASE_URL: &str = "https://r.jina.ai/";

/// Fetch a web resource via HTTP and extract its main content
/// ([`process::process_body`]). Returns an error result if the fetch fails;
/// `needs_browser` asks the caller to escalate to a browser tier.
pub async fn fetch_http(url: &str, max_chars: Option<usize>) -> FetchedResource {
    let probe = probe_http(url, max_chars).await;
    FetchedResource {
        needs_browser: probe.verdict == HttpVerdict::JsShell,
        ..probe.resource.into()
    }
}

/// What plain HTTP made of a page, for the fetch chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HttpVerdict {
    /// Final: usable content, or an error no browser would fix (an invalid
    /// URL, an unreadable body, a binary type).
    Done,
    /// The request failed or the server refused (network error, non-2xx):
    /// a browser may still get the page.
    Failed,
    /// A 200 HTML page whose content is built client-side (JS shell, a
    /// JS-gate notice, navigation only): a browser should render it; the
    /// extracted text is kept as a partial fallback.
    JsShell,
}

/// The HTTP tier's result with the verdict the fetch chain escalates on.
#[derive(Debug, Clone)]
pub struct HttpProbe {
    pub resource: FetchedWebResource,
    pub verdict: HttpVerdict,
}

fn http_error(url: &str, mime_type: &str, error: String) -> FetchedWebResource {
    FetchedWebResource::error(url, mime_type.to_string(), error, None)
}

/// A successful response's content type (lowercase, with parameters) and
/// its bare MIME type.
fn content_type_of(response: &reqwest::Response) -> (String, String) {
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_lowercase();
    let mime_type = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    (content_type, mime_type)
}

/// GET `url`: the response when it is a 2xx, else the error resource and
/// whether a browser could still try (network errors and non-2xx can).
async fn get_ok(
    url: &str,
    accept: &str,
) -> Result<reqwest::Response, Box<(FetchedWebResource, HttpVerdict)>> {
    if Url::parse(url).is_err() {
        return Err(Box::new((
            http_error(url, "", format!("Invalid URL: {url}")),
            HttpVerdict::Done,
        )));
    }
    let response = HTTP_CLIENT
        .get(url)
        .header("Accept", accept)
        .send()
        .await
        .map_err(|e| {
            Box::new((
                http_error(url, "", format!("HTTP request failed: {e}")),
                HttpVerdict::Failed,
            ))
        })?;
    if !response.status().is_success() {
        return Err(Box::new((
            http_error(url, "", format!("HTTP error: {}", response.status())),
            HttpVerdict::Failed,
        )));
    }
    Ok(response)
}

/// The HTTP tier: fetch `url` and process the body by its type. Direct
/// images are not downloaded; the resource steers the model to the `read`
/// tool instead.
pub async fn probe_http(url: &str, max_chars: Option<usize>) -> HttpProbe {
    tracing::info!("Fetching via HTTP: {}", url);
    let response = match get_ok(url, "text/markdown, text/html, */*").await {
        Ok(response) => response,
        Err(failure) => {
            let (resource, verdict) = *failure;
            return HttpProbe { resource, verdict };
        }
    };
    let (content_type, mime_type) = content_type_of(&response);
    let done = |resource| HttpProbe {
        resource,
        verdict: HttpVerdict::Done,
    };
    if mime_type.starts_with("image/") {
        return done(FetchedWebResource::image(url, mime_type));
    }
    let raw = match response.bytes().await {
        Ok(raw) => raw,
        Err(e) => {
            return done(http_error(
                url,
                &mime_type,
                format!("Failed to read response body: {e}"),
            ));
        }
    };
    let body = decode_body_bytes(&raw, &content_type);
    let processed = process::process_body(url, &body, &mime_type, max_chars);
    HttpProbe {
        verdict: if processed.needs_browser {
            HttpVerdict::JsShell
        } else {
            HttpVerdict::Done
        },
        resource: processed.resource,
    }
}

/// Plain HTTP with no extraction and no browser: the decoded body capped by
/// `max_chars`. The `web_fetch` tool's `raw` mode, for when Readability
/// picks the wrong container or a rendered page differs from what the
/// server sent.
pub async fn fetch_raw_http(url: &str, max_chars: Option<usize>) -> FetchedWebResource {
    tracing::info!("Fetching raw HTTP: {}", url);
    let response = match get_ok(url, "*/*").await {
        Ok(response) => response,
        Err(failure) => return failure.0,
    };
    let (content_type, mime_type) = content_type_of(&response);
    // Direct images still belong to the read tool's in-memory path.
    if mime_type.starts_with("image/") {
        return FetchedWebResource::image(url, mime_type);
    }
    let raw = match response.bytes().await {
        Ok(raw) => raw,
        Err(e) => {
            return http_error(
                url,
                &mime_type,
                format!("Failed to read response body: {e}"),
            );
        }
    };
    let body = decode_body_bytes(&raw, &content_type);
    let original_length = body.chars().count();
    let (content, truncated) = match max_chars {
        Some(limit) => extract::truncate_by_chars(&body, limit),
        None => (body, false),
    };
    let content_format = if mime_type.is_empty() {
        "text/plain".to_string()
    } else {
        mime_type.clone()
    };
    FetchedWebResource {
        url: url.to_string(),
        title: None,
        description: None,
        mime_type,
        content_format,
        content,
        extraction_error: None,
        metadata: WebFetchMetadata {
            original_length: Some(original_length),
            truncated,
            tier: Some("http".to_string()),
            ..WebFetchMetadata::now()
        },
    }
}

/// Fetch a web resource using the Jina Reader API. Returns markdown content.
pub async fn fetch_jina(url: &str, api_key: Option<&str>) -> FetchedResource {
    tracing::info!("Fetching via Jina Reader: {}", url);
    let jina_url = format!("{JINA_READER_BASE_URL}{url}");
    let mut request = HTTP_CLIENT.get(&jina_url).header("Accept", "text/markdown");
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        request = request.header("Authorization", format!("Bearer {key}"));
    }
    let response = match request.send().await {
        Ok(r) => r,
        Err(e) => {
            return FetchedResource::error(url, "", &format!("Jina request failed: {e}"));
        }
    };
    if !response.status().is_success() {
        return FetchedResource::error(
            url,
            "",
            &format!("Jina Reader returned status: {}", response.status()),
        );
    }
    let content = match response.text().await {
        Ok(c) => c,
        Err(e) => {
            return FetchedResource::error(url, "", &format!("Failed to read Jina response: {e}"));
        }
    };
    let title = extract_title_from_markdown(&content);
    FetchedResource {
        url: url.to_string(),
        title,
        description: None,
        content,
        mime_type: "text/markdown".to_string(),
        content_format: "text/markdown".to_string(),
        extraction_error: None,
        needs_browser: false,
    }
}

/// [`fetch_jina`] as the fetch chain's Jina tier: tagged `jina`, with the
/// site's favicon.
pub async fn fetch_jina_resource(url: &str, api_key: Option<&str>) -> FetchedWebResource {
    let resource = fetch_jina(url, api_key).await;
    if let Some(error) = resource.extraction_error {
        return FetchedWebResource::error(url, String::new(), error, None);
    }
    FetchedWebResource {
        url: resource.url,
        title: resource.title,
        description: resource.description,
        // The page itself; the content is Jina's markdown rendering of it.
        mime_type: "text/html".to_string(),
        content_format: "text/markdown".to_string(),
        content: resource.content,
        extraction_error: None,
        metadata: WebFetchMetadata {
            favicon_url: extract::extract_favicon_url(url, None),
            tier: Some("jina".to_string()),
            ..WebFetchMetadata::now()
        },
    }
}

pub fn extract_title_from_markdown(content: &str) -> Option<String> {
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(title) = trimmed.strip_prefix("# ") {
            let title = title.trim();
            if !title.is_empty() {
                return Some(title.to_string());
            }
        }
    }
    None
}

static META_CHARSET_REGEX: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?i)<meta[^>]+charset\s*=\s*["']?\s*([a-zA-Z0-9._-]+)"#).unwrap()
});

/// Number of leading bytes sniffed for a `<meta charset>` declaration.
const CHARSET_SNIFF_LEN: usize = 4096;

/// Decode a raw response body to text, honoring the declared charset.
///
/// Priority: HTTP `Content-Type: ...; charset=` -> BOM -> HTML
/// `<meta charset>` in the leading bytes -> UTF-8 fallback. Prevents mojibake
/// for pages that only declare their charset inside the HTML (common for
/// GBK/GB2312 sites). BOM handling is delegated to `Encoding::decode`, which
/// sniffs and honors it per the WHATWG encoding standard.
pub fn decode_body_bytes(raw: &[u8], content_type: &str) -> String {
    let header_charset = content_type
        .split(';')
        .map(str::trim)
        .find_map(|param| param.strip_prefix("charset="))
        .map(str::trim);

    let sniff_head = &raw[..raw.len().min(CHARSET_SNIFF_LEN)];
    let encoding = header_charset
        .and_then(|label| encoding_rs::Encoding::for_label(label.as_bytes()))
        .or_else(|| encoding_rs::Encoding::for_bom(sniff_head).map(|(enc, _)| enc))
        .or_else(|| {
            META_CHARSET_REGEX
                .captures(&String::from_utf8_lossy(sniff_head))?
                .get(1)
                .and_then(|m| encoding_rs::Encoding::for_label(m.as_str().as_bytes()))
        })
        .unwrap_or(encoding_rs::UTF_8);

    let (text, _, _) = encoding.decode(raw);
    text.into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_title_from_markdown_heading() {
        assert_eq!(
            extract_title_from_markdown("# Hello World\n\nContent"),
            Some("Hello World".to_string())
        );
    }

    #[test]
    fn extract_title_from_markdown_no_heading() {
        assert_eq!(extract_title_from_markdown("Just text"), None);
    }

    #[test]
    fn fetched_resource_error() {
        let r = FetchedResource::error("https://example.com", "text/html", "Failed");
        assert_eq!(r.url, "https://example.com");
        assert_eq!(r.extraction_error, Some("Failed".to_string()));
        assert!(r.content.is_empty());
    }

    #[test]
    fn decode_cjk_via_content_type_header() {
        for (encoding, label, sample) in [
            (encoding_rs::GBK, "gbk", "中文内容测试"),
            (
                encoding_rs::SHIFT_JIS,
                "shift_jis",
                "こんにちは世界のテスト",
            ),
            (encoding_rs::EUC_KR, "euc-kr", "안녕하세요 세계 테스트"),
        ] {
            let (bytes, _, _) = encoding.encode(sample);
            let decoded = decode_body_bytes(&bytes, &format!("text/html; charset={label}"));
            assert_eq!(decoded, sample);
        }
    }

    #[test]
    fn decode_cjk_via_meta_charset_sniff() {
        for (encoding, label, sample) in [
            (encoding_rs::GBK, "gbk", "中文内容测试"),
            (encoding_rs::SHIFT_JIS, "shift_jis", "こんにちは世界"),
            (encoding_rs::EUC_KR, "euc-kr", "안녕하세요 세계"),
        ] {
            let (bytes, _, _) = encoding.encode(sample);
            let html_head =
                format!(r#"<html><head><meta charset="{label}"><title>x</title></head>"#);
            let mut raw = html_head.into_bytes();
            raw.extend_from_slice(&bytes);
            // No charset in the HTTP header: must be sniffed from the HTML meta tag.
            let decoded = decode_body_bytes(&raw, "text/html");
            assert!(decoded.contains(sample), "decoded: {decoded}");
        }
    }

    #[test]
    fn decode_utf8_default_when_no_charset_declared() {
        let raw = "plain utf8 text".as_bytes();
        let decoded = decode_body_bytes(raw, "application/json");
        assert_eq!(decoded, "plain utf8 text");
    }

    #[test]
    fn decode_honors_bom_over_header() {
        let mut raw = vec![0xEF, 0xBB, 0xBF];
        raw.extend_from_slice("bom text".as_bytes());
        let decoded = decode_body_bytes(&raw, "text/plain");
        assert_eq!(decoded, "bom text");
    }
}
