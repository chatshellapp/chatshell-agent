//! Server icons (`serverInfo.icons`, MCP 2025-11-25).
//!
//! A server may list icons in its `initialize` result. The app picks one,
//! fetches it without credentials and keeps it as a `data:` URL, so the UI
//! renders it with no network access of its own and the icon survives a
//! restart (cached on disk when a cache directory is set).
//!
//! Only `https:`, `http:` and `data:image/...` sources are accepted, the
//! body must be an image of a supported type, and its size is capped.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use base64::Engine;
use rmcp::model::{Icon, IconTheme};
use serde::{Deserialize, Serialize};

/// Largest icon accepted, encoded or fetched.
pub const MAX_ICON_BYTES: usize = 256 * 1024;

/// How long one icon fetch may take.
const ICON_FETCH_TIMEOUT: Duration = Duration::from_secs(10);

/// Image types the UI can render (the spec's required PNG/JPEG plus the
/// recommended SVG/WebP; GIF and ICO are common enough to keep).
const SUPPORTED_MIME_TYPES: &[&str] = &[
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/svg+xml",
    "image/webp",
    "image/gif",
    "image/x-icon",
    "image/vnd.microsoft.icon",
];

/// A server's resolved icon.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct McpServerIcon {
    /// The server's tool id (database id).
    pub server_id: String,
    /// The `src` the icon was resolved from (skips refetching when the
    /// server keeps advertising the same icon).
    pub src: String,
    /// `data:<mime>;base64,<...>`, ready for an `<img src>`.
    pub data_url: String,
}

/// Called when a server's icon was resolved or changed.
pub type McpServerIconHook = Arc<dyn Fn(McpServerIcon) + Send + Sync>;

/// Picks the icon to show: a theme-neutral one first (then light, then
/// dark), SVG before raster, and among rasters the smallest one at least
/// 32 px wide (else the largest). Unsafe schemes are skipped.
pub fn choose_icon(icons: &[Icon]) -> Option<&Icon> {
    choose_icon_with(icons, false)
}

/// [`choose_icon`], with rasters before SVG when `prefer_raster` (apps
/// that must rasterize SVG themselves, and render it less faithfully than
/// a browser).
pub fn choose_icon_with(icons: &[Icon], prefer_raster: bool) -> Option<&Icon> {
    icons
        .iter()
        .filter(|icon| source_allowed(&icon.src))
        .max_by_key(|icon| icon_rank(icon, prefer_raster))
}

fn icon_rank(icon: &Icon, prefer_raster: bool) -> (u8, u8, i64) {
    let theme = match icon.theme {
        None => 2,
        Some(IconTheme::Light) => 1,
        Some(_) => 0,
    };
    let mime = icon
        .mime_type
        .as_deref()
        .map(normalize_mime)
        .or_else(|| mime_from_src(&icon.src));
    let scalable = mime.as_deref() == Some("image/svg+xml")
        || icon
            .sizes
            .as_ref()
            .is_some_and(|s| s.iter().any(|v| v.eq_ignore_ascii_case("any")));
    let size = icon
        .sizes
        .as_ref()
        .and_then(|sizes| sizes.iter().filter_map(|s| parse_width(s)).max())
        .unwrap_or(0);
    // At least 32 px: smaller is better; below that: larger is better.
    let size_score = if size >= 32 { i64::MAX - size } else { size };
    (theme, u8::from(scalable != prefer_raster), size_score)
}

fn parse_width(size: &str) -> Option<i64> {
    let (w, _) = size.split_once(['x', 'X'])?;
    w.trim().parse().ok()
}

fn normalize_mime(mime: &str) -> String {
    mime.split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase()
}

fn mime_from_src(src: &str) -> Option<String> {
    if let Some(rest) = src.strip_prefix("data:") {
        return Some(normalize_mime(rest.split(',').next().unwrap_or("")));
    }
    let path = src
        .split(['?', '#'])
        .next()
        .unwrap_or(src)
        .to_ascii_lowercase();
    let ext = path.rsplit_once('.')?.1;
    let mime = match ext {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "svg" => "image/svg+xml",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "ico" => "image/x-icon",
        _ => return None,
    };
    Some(mime.to_string())
}

fn source_allowed(src: &str) -> bool {
    let lower = src.trim_start().to_ascii_lowercase();
    lower.starts_with("https://")
        || lower.starts_with("http://")
        || lower.starts_with("data:image/")
}

fn mime_supported(mime: &str) -> bool {
    SUPPORTED_MIME_TYPES.contains(&mime)
}

/// Sniffs the type of a fetched body whose header was missing or generic.
fn sniff_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some("image/png");
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some("image/jpeg");
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    if bytes.starts_with(&[0, 0, 1, 0]) {
        return Some("image/x-icon");
    }
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(512)]).to_ascii_lowercase();
    if head.contains("<svg") {
        return Some("image/svg+xml");
    }
    None
}

/// Turns an icon into a `data:` URL: `data:image/...` sources are checked
/// and kept, `http(s)` ones fetched (no credentials, bounded size).
pub async fn resolve_icon(http: &reqwest::Client, icon: &Icon) -> Result<String> {
    let src = icon.src.trim();
    if !source_allowed(src) {
        bail!("unsupported icon source scheme");
    }
    if src.len() >= 5 && src[..5].eq_ignore_ascii_case("data:") {
        return check_data_url(src);
    }

    let response = http
        .get(src)
        .timeout(ICON_FETCH_TIMEOUT)
        .send()
        .await?
        .error_for_status()?;
    if response
        .content_length()
        .is_some_and(|len| len > MAX_ICON_BYTES as u64)
    {
        bail!("icon larger than {MAX_ICON_BYTES} bytes");
    }
    let header_mime = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .map(normalize_mime);
    let mut body = Vec::new();
    let mut response = response;
    while let Some(chunk) = response.chunk().await? {
        if body.len() + chunk.len() > MAX_ICON_BYTES {
            bail!("icon larger than {MAX_ICON_BYTES} bytes");
        }
        body.extend_from_slice(&chunk);
    }
    if body.is_empty() {
        bail!("empty icon body");
    }
    let mime = header_mime
        .filter(|m| mime_supported(m))
        .or_else(|| sniff_mime(&body).map(str::to_string))
        .or_else(|| {
            icon.mime_type
                .as_deref()
                .map(normalize_mime)
                .filter(|m| mime_supported(m))
        })
        .ok_or_else(|| anyhow!("icon is not a supported image type"))?;
    Ok(format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(&body)
    ))
}

fn check_data_url(src: &str) -> Result<String> {
    if src.len() > MAX_ICON_BYTES * 4 / 3 + 128 {
        bail!("icon larger than {MAX_ICON_BYTES} bytes");
    }
    let (header, payload) = src
        .split_once(',')
        .ok_or_else(|| anyhow!("malformed data URL"))?;
    let header = header[5..].to_ascii_lowercase();
    let mime = normalize_mime(&header);
    if !mime_supported(&mime) {
        bail!("icon is not a supported image type");
    }
    if header.ends_with(";base64") {
        base64::engine::general_purpose::STANDARD
            .decode(payload.trim())
            .map_err(|e| anyhow!("invalid base64 icon: {e}"))?;
        Ok(format!("data:{mime};base64,{}", payload.trim()))
    } else {
        // Percent-encoded (typically SVG): re-encode as base64 so the UI
        // always gets one form.
        let decoded = percent_decode(payload);
        Ok(format!(
            "data:{mime};base64,{}",
            base64::engine::general_purpose::STANDARD.encode(decoded)
        ))
    }
}

fn percent_decode(input: &str) -> Vec<u8> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push(hi << 4 | lo);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    out
}

fn hex_val(b: u8) -> Option<u8> {
    (b as char).to_digit(16).map(|v| v as u8)
}

/// Resolved icons by server id, mirrored to `<dir>/<server id>.json` when
/// a cache directory is set.
#[derive(Default)]
pub(crate) struct IconCache {
    icons: std::sync::RwLock<HashMap<String, McpServerIcon>>,
    dir: std::sync::RwLock<Option<PathBuf>>,
}

impl IconCache {
    /// Use `dir` for the on-disk copy and load what is already there.
    pub(crate) fn set_dir(&self, dir: PathBuf) {
        if let Err(e) = std::fs::create_dir_all(&dir) {
            tracing::warn!("⚠️ Could not create MCP icon cache {}: {e}", dir.display());
        }
        let loaded = load_dir(&dir);
        {
            let mut icons = self.icons.write().unwrap_or_else(|e| e.into_inner());
            for icon in loaded {
                icons.entry(icon.server_id.clone()).or_insert(icon);
            }
        }
        *self.dir.write().unwrap_or_else(|e| e.into_inner()) = Some(dir);
    }

    pub(crate) fn get(&self, server_id: &str) -> Option<McpServerIcon> {
        self.icons
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(server_id)
            .cloned()
    }

    pub(crate) fn all(&self) -> Vec<McpServerIcon> {
        self.icons
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect()
    }

    pub(crate) fn insert(&self, icon: McpServerIcon) {
        if let Some(path) = self.path_for(&icon.server_id) {
            match serde_json::to_vec(&icon) {
                Ok(bytes) => {
                    if let Err(e) = std::fs::write(&path, bytes) {
                        tracing::warn!("⚠️ Could not cache MCP icon {}: {e}", path.display());
                    }
                }
                Err(e) => tracing::warn!("⚠️ Could not encode MCP icon: {e}"),
            }
        }
        self.icons
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(icon.server_id.clone(), icon);
    }

    pub(crate) fn remove(&self, server_id: &str) {
        if let Some(path) = self.path_for(server_id) {
            let _ = std::fs::remove_file(path);
        }
        self.icons
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(server_id);
    }

    fn path_for(&self, server_id: &str) -> Option<PathBuf> {
        // Server ids are UUIDs; anything else is not used as a file name.
        if server_id.is_empty()
            || !server_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return None;
        }
        let dir = self.dir.read().unwrap_or_else(|e| e.into_inner()).clone()?;
        Some(dir.join(format!("{server_id}.json")))
    }
}

fn load_dir(dir: &Path) -> Vec<McpServerIcon> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                return None;
            }
            let bytes = std::fs::read(&path).ok()?;
            let icon: McpServerIcon = serde_json::from_slice(&bytes).ok()?;
            (path.file_stem().and_then(|s| s.to_str()) == Some(icon.server_id.as_str())
                && icon.data_url.starts_with("data:image/"))
            .then_some(icon)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn icon(src: &str, mime: Option<&str>, sizes: &[&str], theme: Option<IconTheme>) -> Icon {
        let mut icon = Icon::new(src);
        icon.mime_type = mime.map(str::to_string);
        icon.sizes = (!sizes.is_empty()).then(|| sizes.iter().map(|s| s.to_string()).collect());
        icon.theme = theme;
        icon
    }

    #[test]
    fn choose_icon_skips_unsafe_schemes() {
        let icons = vec![
            icon("javascript:alert(1)", None, &[], None),
            icon("file:///etc/passwd", None, &[], None),
        ];
        assert!(choose_icon(&icons).is_none());
    }

    #[test]
    fn choose_icon_prefers_neutral_theme_then_svg() {
        let icons = vec![
            icon("https://a/dark.svg", None, &[], Some(IconTheme::Dark)),
            icon("https://a/plain.png", Some("image/png"), &["48x48"], None),
            icon("https://a/plain.svg", None, &[], None),
        ];
        assert_eq!(choose_icon(&icons).unwrap().src, "https://a/plain.svg");
    }

    #[test]
    fn choose_icon_with_prefer_raster_takes_the_png() {
        let icons = vec![
            icon("https://a/i.svg", Some("image/svg+xml"), &["any"], None),
            icon("https://a/i.png", Some("image/png"), &["512x512"], None),
        ];
        assert_eq!(choose_icon(&icons).unwrap().src, "https://a/i.svg");
        assert_eq!(
            choose_icon_with(&icons, true).unwrap().src,
            "https://a/i.png"
        );
        // An SVG is still taken when it is all there is.
        assert_eq!(
            choose_icon_with(&icons[..1], true).unwrap().src,
            "https://a/i.svg"
        );
    }

    #[test]
    fn choose_icon_prefers_smallest_raster_of_at_least_32px() {
        let icons = vec![
            icon("https://a/16.png", None, &["16x16"], None),
            icon("https://a/256.png", None, &["256x256"], None),
            icon("https://a/48.png", None, &["48x48"], None),
        ];
        assert_eq!(choose_icon(&icons).unwrap().src, "https://a/48.png");
    }

    #[tokio::test]
    async fn resolve_keeps_base64_data_url() {
        let src = "data:image/png;base64,iVBORw0KGgo=";
        let out = resolve_icon(&reqwest::Client::new(), &Icon::new(src))
            .await
            .unwrap();
        assert_eq!(out, src);
    }

    #[tokio::test]
    async fn resolve_reencodes_percent_encoded_svg() {
        let src = "data:image/svg+xml,%3Csvg%3E%3C/svg%3E";
        let out = resolve_icon(&reqwest::Client::new(), &Icon::new(src))
            .await
            .unwrap();
        let b64 = out.strip_prefix("data:image/svg+xml;base64,").unwrap();
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(b64)
            .unwrap();
        assert_eq!(decoded, b"<svg></svg>");
    }

    #[tokio::test]
    async fn resolve_rejects_non_image_data_url() {
        let src = "data:text/html;base64,PHNjcmlwdD4=";
        assert!(
            resolve_icon(&reqwest::Client::new(), &Icon::new(src))
                .await
                .is_err()
        );
    }

    #[test]
    fn sniff_detects_common_types() {
        assert_eq!(sniff_mime(b"\x89PNG\r\n\x1a\nrest"), Some("image/png"));
        assert_eq!(sniff_mime(b"<?xml?><svg xmlns=''/>"), Some("image/svg+xml"));
        assert_eq!(sniff_mime(b"<html></html>"), None);
    }

    #[test]
    fn cache_round_trips_through_disk() {
        let dir = tempfile::tempdir().unwrap();
        let cache = IconCache::default();
        cache.set_dir(dir.path().to_path_buf());
        let icon = McpServerIcon {
            server_id: "0190-abc".into(),
            src: "https://a/i.png".into(),
            data_url: "data:image/png;base64,AA==".into(),
        };
        cache.insert(icon.clone());

        let reloaded = IconCache::default();
        reloaded.set_dir(dir.path().to_path_buf());
        assert_eq!(reloaded.get("0190-abc"), Some(icon));

        reloaded.remove("0190-abc");
        let again = IconCache::default();
        again.set_dir(dir.path().to_path_buf());
        assert!(again.get("0190-abc").is_none());
    }
}
