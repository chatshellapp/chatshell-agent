//! Site icons for web tool calls on the phones: core resolves the icon of
//! the site a `web_fetch` read or a `web_search` searched, and caches it
//! per origin as a `data:` URL; SVG ones are rasterized to PNG here, as
//! for MCP server icons.

use chatshell_agent_core as core;
use core::web_fetch::site_icon;

use crate::RUNTIME;
use crate::web::SearchEngine;

/// Where resolved site icons are cached (set once at startup).
#[uniffi::export]
pub fn set_site_icon_cache_dir(dir: String) {
    site_icon::set_cache_dir(dir.into());
}

/// The icon of the site `url` belongs to, as a raster `data:` URL the
/// platform decoders accept; `None` when the site has none.
#[uniffi::export]
pub async fn resolve_site_icon(url: String) -> Option<String> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    RUNTIME.spawn(async move {
        let _ = tx.send(site_icon::resolve(&url).await);
    });
    let data_url = rx.await.ok().flatten()?;
    crate::mcp_icon::platform_data_url(&data_url)
}

/// The site a web tool call shows the icon of: the fetched page for
/// `web_fetch`, the engine that answered for `web_search` (`preferred`
/// while the search runs). `None` for other tools or while not known.
#[uniffi::export]
pub fn web_tool_site_url(
    raw_name: String,
    input_json: Option<String>,
    output: Option<String>,
    preferred: Option<SearchEngine>,
) -> Option<String> {
    site_icon::web_tool_site_url(
        &raw_name,
        input_json.as_deref(),
        output.as_deref(),
        preferred.map(Into::into),
    )
}

/// The page title a `web_fetch` output starts with, if any.
#[uniffi::export]
pub fn fetch_output_title(output: String) -> Option<String> {
    site_icon::fetch_output_title(&output)
}
