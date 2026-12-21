//! Site icons (favicons) and page titles for web tool calls, on every app.
//!
//! `web_fetch` and `web_search` calls show the icon of the site they read
//! or searched (and a fetch shows the page's title), the way MCP tool calls
//! show their server's icon: the app fetches the icon once, without
//! credentials, keeps it as a `data:` URL and caches it on disk per origin,
//! so the UI renders it with no network access of its own and the icon
//! survives a restart.
//!
//! The icon is the one the site's home page declares (`<link rel="icon">`
//! and friends), else `/favicon.ico`. Fetching and validation (schemes,
//! image types, size cap) reuse the MCP server-icon resolver. Failures are
//! remembered for the run only, so a site that later gains an icon, or a
//! fetch that failed offline, is retried after a restart.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{LazyLock, OnceLock, RwLock};
use std::time::Duration;

use base64::Engine;
use serde_json::Value;
use url::Url;

use crate::web_search_chain::SearchEngine;

/// Largest home page read while looking for its icon declaration.
const MAX_HOME_PAGE_BYTES: usize = 512 * 1024;

/// How long the home page fetch may take.
const HOME_PAGE_TIMEOUT: Duration = Duration::from_secs(10);

/// Resolved icons by origin (`None`: no usable icon this run).
static ICONS: LazyLock<RwLock<HashMap<String, Option<String>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Where resolved icons are cached, one file per origin.
static CACHE_DIR: OnceLock<PathBuf> = OnceLock::new();

/// Use `dir` for the on-disk icon cache (set once at startup; without it
/// icons are kept in memory only).
pub fn set_cache_dir(dir: PathBuf) {
    if let Err(e) = std::fs::create_dir_all(&dir) {
        tracing::warn!("⚠️ Could not create site icon cache {}: {e}", dir.display());
    }
    let _ = CACHE_DIR.set(dir);
}

/// The site a web tool call shows the icon of: the fetched page for
/// `web_fetch`, the engine that served the results for `web_search` (the
/// `preferred` engine while the search runs; a fallback engine that
/// answered instead is named by the output). `None` for other tools, and
/// while it is not known yet (input still streaming, or an output from
/// before the engine was recorded).
pub fn web_tool_site_url(
    tool_name: &str,
    input_json: Option<&str>,
    output: Option<&str>,
    preferred: Option<SearchEngine>,
) -> Option<String> {
    let tool_name = crate::process_model::parse_tool_name(tool_name).tool_name;
    match tool_name.as_str() {
        "web_fetch" => {
            let input: Value = serde_json::from_str(input_json?).ok()?;
            let url = input.get("url")?.as_str()?.trim();
            origin_of(url).map(|_| url.to_string())
        }
        "web_search" => {
            let Some(output) = output.filter(|o| !o.trim().is_empty()) else {
                return preferred.map(|engine| engine.home_url().to_string());
            };
            let output: Value = serde_json::from_str(&unwrap_output(output)).ok()?;
            let engine = SearchEngine::from_display_name(output.get("engine")?.as_str()?)?;
            Some(engine.home_url().to_string())
        }
        _ => None,
    }
}

/// The page title a `web_fetch` output starts with (`# <title>`), if any.
pub fn fetch_output_title(output: &str) -> Option<String> {
    let output = unwrap_output(output);
    let first = output.lines().find(|l| !l.trim().is_empty())?;
    let title = first.strip_prefix("# ")?.trim();
    (!title.is_empty()).then(|| title.to_string())
}

/// Tool outputs may be stored JSON-encoded (a quoted string); unwrap that.
fn unwrap_output(output: &str) -> String {
    match serde_json::from_str::<Value>(output) {
        Ok(Value::String(inner)) => inner,
        _ => output.to_string(),
    }
}

/// The origin icons are keyed by, for `http(s)` URLs with a host only.
fn origin_of(page_url: &str) -> Option<Url> {
    let url = Url::parse(page_url.trim()).ok()?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return None;
    }
    Url::parse(&url.origin().ascii_serialization()).ok()
}

fn cache_path(origin: &str) -> Option<PathBuf> {
    let name = blake3::hash(origin.as_bytes()).to_hex();
    CACHE_DIR.get().map(|dir| dir.join(name.as_str()))
}

fn read_cached(origin: &str) -> Option<String> {
    let text = std::fs::read_to_string(cache_path(origin)?).ok()?;
    let text = text.trim();
    text.starts_with("data:image/").then(|| text.to_string())
}

fn remember(origin: &str, icon: Option<String>) {
    if let Some(data_url) = &icon
        && let Some(path) = cache_path(origin)
        && let Err(e) = std::fs::write(&path, data_url)
    {
        tracing::warn!("⚠️ Could not cache site icon {}: {e}", path.display());
    }
    ICONS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(origin.to_string(), icon);
}

/// The icon URL the home page declares, resolved against where it ended
/// up after redirects.
async fn declared_icon(home: &Url) -> Option<String> {
    let mut response = super::http_client()
        .get(home.as_str())
        .timeout(HOME_PAGE_TIMEOUT)
        .send()
        .await
        .ok()?
        .error_for_status()
        .ok()?;
    let is_html = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .is_none_or(|v| v.to_ascii_lowercase().contains("html"));
    if !is_html {
        return None;
    }
    let base = response.url().to_string();
    let mut body = Vec::new();
    while let Ok(Some(chunk)) = response.chunk().await {
        body.extend_from_slice(&chunk);
        // The declaration sits in <head>; a truncated page still has it.
        if body.len() >= MAX_HOME_PAGE_BYTES {
            break;
        }
    }
    let html = String::from_utf8_lossy(&body);
    super::extract::extract_favicon_url(&base, Some(&html))
}

/// The icon of the site `page_url` belongs to, as a `data:` URL, or
/// `None` when the site has no usable icon (or is not an `http(s)` URL).
pub async fn resolve(page_url: &str) -> Option<String> {
    let home = origin_of(page_url)?;
    let origin = home.origin().ascii_serialization();
    if let Some(known) = ICONS.read().unwrap_or_else(|e| e.into_inner()).get(&origin) {
        return known.clone();
    }
    if let Some(cached) = read_cached(&origin).map(|icon| normalize_icon(&icon)) {
        ICONS
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(origin.clone(), Some(cached.clone()));
        return Some(cached);
    }

    let mut candidates = Vec::new();
    if let Some(declared) = declared_icon(&home).await {
        candidates.push(declared);
    }
    if let Ok(fallback) = home.join("/favicon.ico") {
        let fallback = fallback.to_string();
        if !candidates.contains(&fallback) {
            candidates.push(fallback);
        }
    }

    for src in candidates {
        let icon = rmcp::model::Icon::new(src.clone());
        match crate::mcp::resolve_icon(super::http_client(), &icon).await {
            Ok(data_url) => {
                let data_url = normalize_icon(&data_url);
                remember(&origin, Some(data_url.clone()));
                return Some(data_url);
            }
            Err(e) => tracing::debug!("Site icon {src} unusable: {e}"),
        }
    }
    remember(&origin, None);
    None
}

/// `icon` with an ICO whose largest image is an embedded PNG replaced by
/// that PNG. Every renderer decodes a plain PNG, but not every one decodes
/// PNG frames inside an ICO (Android's `BitmapFactory` rejects them, so
/// e.g. DuckDuckGo's favicon would never show there). Anything else is
/// returned unchanged.
fn normalize_icon(icon: &str) -> String {
    largest_png_in_ico(icon)
        .map(|png| {
            format!(
                "data:image/png;base64,{}",
                base64::engine::general_purpose::STANDARD.encode(png)
            )
        })
        .unwrap_or_else(|| icon.to_string())
}

/// The largest image of the ICO `data:` URL `icon`, when that image is a PNG.
fn largest_png_in_ico(icon: &str) -> Option<Vec<u8>> {
    let (meta, payload) = icon.strip_prefix("data:")?.split_once(',')?;
    let mime = meta.split(';').next()?.to_ascii_lowercase();
    if !matches!(mime.as_str(), "image/x-icon" | "image/vnd.microsoft.icon") {
        return None;
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .ok()?;
    let u16_at = |at: usize| Some(u16::from_le_bytes(bytes.get(at..at + 2)?.try_into().ok()?));
    let u32_at = |at: usize| Some(u32::from_le_bytes(bytes.get(at..at + 4)?.try_into().ok()?));
    // ICONDIR: reserved 0, type 1 (icon), image count.
    if u16_at(0)? != 0 || u16_at(2)? != 1 {
        return None;
    }
    let (_, offset, size) = (0..usize::from(u16_at(4)?))
        .filter_map(|i| {
            let entry = 6 + 16 * i;
            // A stored width of 0 means 256.
            let width = match *bytes.get(entry)? {
                0 => 256,
                w => u32::from(w),
            };
            Some((
                width,
                u32_at(entry + 12)? as usize,
                u32_at(entry + 8)? as usize,
            ))
        })
        .max_by_key(|(width, _, _)| *width)?;
    let image = bytes.get(offset..offset.checked_add(size)?)?;
    image
        .starts_with(b"\x89PNG\r\n\x1a\n")
        .then(|| image.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An ICO `data:` URL holding `frames` (width, image bytes).
    fn ico(frames: &[(u8, &[u8])]) -> String {
        let mut out = vec![0, 0, 1, 0];
        out.extend_from_slice(&(frames.len() as u16).to_le_bytes());
        let mut offset = 6 + 16 * frames.len();
        for (width, image) in frames {
            out.extend_from_slice(&[*width, *width, 0, 0, 1, 0, 32, 0]);
            out.extend_from_slice(&(image.len() as u32).to_le_bytes());
            out.extend_from_slice(&(offset as u32).to_le_bytes());
            offset += image.len();
        }
        for (_, image) in frames {
            out.extend_from_slice(image);
        }
        format!(
            "data:image/x-icon;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(out)
        )
    }

    #[test]
    fn an_ico_of_png_frames_becomes_its_largest_png() {
        let small: &[u8] = b"\x89PNG\r\n\x1a\nsmall";
        let large: &[u8] = b"\x89PNG\r\n\x1a\nlarge";
        let icon = normalize_icon(&ico(&[(16, small), (32, large)]));
        let expected = base64::engine::general_purpose::STANDARD.encode(large);
        assert_eq!(icon, format!("data:image/png;base64,{expected}"));
    }

    #[test]
    fn other_icons_are_kept_as_they_are() {
        let bmp = ico(&[(16, b"\x28\0\0\0bitmap")]);
        assert_eq!(normalize_icon(&bmp), bmp);
        let png = "data:image/png;base64,iVBORw0KGgo=";
        assert_eq!(normalize_icon(png), png);
        let broken = "data:image/x-icon;base64,AAAB";
        assert_eq!(normalize_icon(broken), broken);
    }

    #[test]
    fn origin_keeps_scheme_host_and_port_only() {
        let origin = origin_of("https://Example.com:8443/a/b?q=1#x").unwrap();
        assert_eq!(origin.as_str(), "https://example.com:8443/");
        let origin = origin_of("http://example.com/page").unwrap();
        assert_eq!(origin.origin().ascii_serialization(), "http://example.com");
    }

    #[test]
    fn origin_rejects_non_web_urls() {
        assert!(origin_of("file:///etc/passwd").is_none());
        assert!(origin_of("data:text/html,hi").is_none());
        assert!(origin_of("not a url").is_none());
    }

    #[test]
    fn fetch_site_is_the_fetched_page() {
        let input = r#"{"url":"https://docs.rs/serde/latest/serde/"}"#;
        assert_eq!(
            web_tool_site_url("web_fetch", Some(input), None, None).as_deref(),
            Some("https://docs.rs/serde/latest/serde/")
        );
        assert_eq!(
            web_tool_site_url("web_fetch", Some(r#"{"url":"#), None, None),
            None
        );
        assert_eq!(
            web_tool_site_url("web_fetch", Some(r#"{"url":"file:///x"}"#), None, None),
            None
        );
    }

    #[test]
    fn search_site_is_the_engine_that_answered() {
        let output = r#"{"query":"rust","engine":"Bing","results":[]}"#;
        assert_eq!(
            web_tool_site_url("web_search", None, Some(output), None).as_deref(),
            Some("https://www.bing.com/")
        );
        // Stored JSON-encoded.
        let encoded = serde_json::to_string(output).unwrap();
        assert_eq!(
            web_tool_site_url("web_search", None, Some(&encoded), None).as_deref(),
            Some("https://www.bing.com/")
        );
        // Older markdown outputs name no engine.
        assert_eq!(
            web_tool_site_url("web_search", None, Some("### 1. Rust"), None),
            None
        );
        assert_eq!(web_tool_site_url("bash", Some("{}"), Some(""), None), None);
        // Still searching: the preferred engine; once done, the one that answered.
        assert_eq!(
            web_tool_site_url("web_search", None, None, Some(SearchEngine::Yahoo)).as_deref(),
            Some("https://search.yahoo.com/")
        );
        assert_eq!(
            web_tool_site_url("web_search", None, Some(output), Some(SearchEngine::Yahoo))
                .as_deref(),
            Some("https://www.bing.com/")
        );
    }

    #[test]
    fn fetch_title_is_the_leading_heading() {
        assert_eq!(
            fetch_output_title("# Serde docs\n\n**URL:** https://x\n").as_deref(),
            Some("Serde docs")
        );
        let encoded = serde_json::to_string("\n# Quoted\n\nbody").unwrap();
        assert_eq!(fetch_output_title(&encoded).as_deref(), Some("Quoted"));
        assert_eq!(fetch_output_title("**URL:** https://x\n# Not first"), None);
        assert_eq!(fetch_output_title(""), None);
    }

    #[tokio::test]
    async fn resolves_the_declared_icon_and_caches_it() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                let mut buf = [0u8; 2048];
                let n = socket.read(&mut buf).await.unwrap_or(0);
                let request = String::from_utf8_lossy(&buf[..n]).to_string();
                let (content_type, body): (&str, Vec<u8>) = if request.starts_with("GET /icon.png")
                {
                    ("image/png", b"\x89PNG\r\n\x1a\nrest".to_vec())
                } else if request.starts_with("GET / ") {
                    (
                        "text/html",
                        b"<html><head><link rel=\"icon\" href=\"/icon.png\"></head></html>"
                            .to_vec(),
                    )
                } else {
                    ("text/plain", Vec::new())
                };
                let status = if body.is_empty() {
                    "404 Not Found"
                } else {
                    "200 OK"
                };
                let head = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = socket.write_all(head.as_bytes()).await;
                let _ = socket.write_all(&body).await;
            }
        });

        let page = format!("http://127.0.0.1:{port}/some/article");
        let icon = resolve(&page).await.expect("icon");
        assert!(icon.starts_with("data:image/png;base64,"), "{icon}");
        // Served from memory the second time.
        assert_eq!(resolve(&page).await, Some(icon));
    }
}
