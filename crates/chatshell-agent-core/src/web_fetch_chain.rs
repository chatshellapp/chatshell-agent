//! The web fetch chain every app runs: which tier fetches a page, and when
//! a result is good enough.
//!
//! `Auto` tries plain HTTP first ([`probe_http`]). A page HTTP could not
//! get (network error, non-2xx) or that is a JavaScript shell goes to the
//! app's [`PageRenderer`]s in the order the app lists them (desktop:
//! Obscura, the system WebView, headless Chrome; mobile: the WebView), then
//! to Jina Reader when a key is given. A JS shell that a browser renders is
//! marked `escalated`; when every later tier fails its HTTP text is kept,
//! marked `partial`: incomplete content beats an error. Rendering stays in
//! the apps; only the decisions are here.

use std::sync::Arc;

use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream::BoxStream;

use crate::web_fetch::{
    FetchedResource, FetchedWebResource, HttpVerdict, fetch_jina_resource, probe_http,
};

/// Which tiers a fetch may use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FetchMode {
    /// HTTP, then the renderers, then Jina (with a key).
    #[default]
    Auto,
    HttpOnly,
    /// The renderers alone, in order.
    RendererOnly,
    JinaOnly,
}

#[derive(Debug, Clone, Default)]
pub struct FetchOptions {
    pub mode: FetchMode,
    /// Truncate extracted content to this many characters.
    pub max_chars: Option<usize>,
    /// Jina Reader key; without one `Auto` skips Jina.
    pub jina_api_key: Option<String>,
}

/// Renders a page in a browser the app owns and extracts it. Must resolve,
/// with an `extraction_error` at worst; a renderer tags its own tier.
pub trait PageRenderer: Send + Sync {
    fn render(
        &self,
        url: String,
        max_chars: Option<usize>,
    ) -> BoxFuture<'static, FetchedWebResource>;
}

/// How many pages [`fetch_pages`] fetches at once: the mobile renderers
/// share one WebView, so a wider fan-out only queues loads.
pub const MAX_CONCURRENT_FETCHES: usize = 4;

fn has_content(resource: &FetchedWebResource) -> bool {
    resource.extraction_error.is_none() && !resource.content.trim().is_empty()
}

fn no_renderer(url: &str) -> FetchedWebResource {
    FetchedWebResource::error(
        url,
        String::new(),
        "No browser is available to render this page".to_string(),
        None,
    )
}

/// The renderers in order: the first page with content, else the last
/// failure.
async fn render(
    url: &str,
    max_chars: Option<usize>,
    renderers: &[&dyn PageRenderer],
) -> FetchedWebResource {
    let mut last = None;
    for renderer in renderers {
        let page = renderer.render(url.to_string(), max_chars).await;
        if has_content(&page) {
            return page;
        }
        tracing::warn!(
            "web fetch: browser tier {:?} failed for {url}: {}",
            page.metadata.tier,
            page.extraction_error.as_deref().unwrap_or("no content")
        );
        last = Some(page);
    }
    last.unwrap_or_else(|| no_renderer(url))
}

/// Fetch one page through the tiers `options.mode` allows.
pub async fn fetch_resource(
    url: &str,
    options: &FetchOptions,
    renderers: &[&dyn PageRenderer],
) -> FetchedWebResource {
    let jina = || fetch_jina_resource(url, options.jina_api_key.as_deref());
    match options.mode {
        FetchMode::HttpOnly => probe_http(url, options.max_chars).await.resource,
        FetchMode::RendererOnly => render(url, options.max_chars, renderers).await,
        FetchMode::JinaOnly => jina().await,
        FetchMode::Auto => {
            let http = probe_http(url, options.max_chars).await;
            if http.verdict == HttpVerdict::Done {
                return http.resource;
            }
            let mut rendered = None;
            if !renderers.is_empty() {
                tracing::info!(
                    "web fetch: HTTP {:?} for {url}, rendering in the app's browser",
                    http.verdict
                );
                let page = render(url, options.max_chars, renderers).await;
                if has_content(&page) {
                    return match http.verdict {
                        HttpVerdict::JsShell => page.mark_escalated(),
                        _ => page,
                    };
                }
                rendered = Some(page);
            }
            if options.jina_api_key.is_some() {
                let page = jina().await;
                if has_content(&page) {
                    return page;
                }
            }
            match (http.verdict, rendered) {
                // A JS shell's text is partial content: better than an error.
                (HttpVerdict::JsShell, _) => http.resource.mark_partial(),
                // HTTP never reached the page: the browser's error says more.
                (_, Some(page)) => page,
                (_, None) => http.resource,
            }
        }
    }
}

/// [`fetch_resource`] with at most one renderer, in the mobile apps' shape.
pub async fn fetch_page(
    url: &str,
    options: &FetchOptions,
    renderer: Option<&dyn PageRenderer>,
) -> FetchedResource {
    let renderers: Vec<&dyn PageRenderer> = renderer.into_iter().collect();
    fetch_resource(url, options, &renderers).await.into()
}

/// Fetch several pages, at most [`MAX_CONCURRENT_FETCHES`] at a time; the
/// results keep the order of `urls`.
pub async fn fetch_pages(
    urls: Vec<String>,
    options: FetchOptions,
    renderer: Option<Arc<dyn PageRenderer>>,
) -> Vec<FetchedResource> {
    futures::stream::iter(urls)
        .map(|url| {
            let options = options.clone();
            let renderer = renderer.clone();
            async move { fetch_page(&url, &options, renderer.as_deref()).await }
        })
        .buffered(MAX_CONCURRENT_FETCHES)
        .collect()
        .await
}

/// Fetch several pages, `concurrency` at a time, yielding each as it
/// completes (for hosts that show results as they arrive).
pub fn fetch_resources_unordered(
    urls: Vec<String>,
    options: FetchOptions,
    renderers: Vec<Arc<dyn PageRenderer>>,
    concurrency: usize,
) -> BoxStream<'static, FetchedWebResource> {
    let renderers = Arc::new(renderers);
    futures::stream::iter(urls)
        .map(move |url| {
            let options = options.clone();
            let renderers = renderers.clone();
            async move {
                let list: Vec<&dyn PageRenderer> = renderers.iter().map(|r| r.as_ref()).collect();
                fetch_resource(&url, &options, &list).await
            }
        })
        .buffer_unordered(concurrency.max(1))
        .boxed()
}

/// A [`PageRenderer`] over a host's "load this page's HTML" call: the HTML
/// goes through [`crate::web_fetch::process::process_browser_html`] and the
/// result is tagged `tier`.
pub struct HtmlRenderer<F> {
    tier: &'static str,
    load: F,
}

impl<F> HtmlRenderer<F>
where
    F: Fn(String) -> BoxFuture<'static, Result<String, String>> + Send + Sync,
{
    pub fn new(tier: &'static str, load: F) -> Self {
        Self { tier, load }
    }
}

impl<F> PageRenderer for HtmlRenderer<F>
where
    F: Fn(String) -> BoxFuture<'static, Result<String, String>> + Send + Sync,
{
    fn render(
        &self,
        url: String,
        max_chars: Option<usize>,
    ) -> BoxFuture<'static, FetchedWebResource> {
        let tier = self.tier;
        let html = (self.load)(url.clone());
        Box::pin(async move {
            match html.await {
                Ok(html) => crate::web_fetch::process::process_browser_html(&url, &html, max_chars)
                    .with_tier(tier),
                Err(error) => FetchedWebResource::error(&url, String::new(), error, None),
            }
        })
    }
}

/// The Obscura tier, when the binary is installed.
#[cfg(not(any(target_os = "ios", target_os = "android")))]
pub fn obscura_renderer() -> Option<Arc<dyn PageRenderer>> {
    use crate::web_fetch::obscura;
    obscura::is_configured().then(|| {
        Arc::new(HtmlRenderer::new("obscura", |url: String| {
            Box::pin(async move { obscura::fetch_html(&url).await.map_err(|e| e.to_string()) })
                as BoxFuture<'static, Result<String, String>>
        })) as Arc<dyn PageRenderer>
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const ARTICLE: &str = "<html><head><title>Rust</title></head><body><article><h1>Rust</h1>\
        <p>Rust is a general-purpose programming language emphasizing performance, type safety \
        and concurrency. It enforces memory safety without a garbage collector, and its \
        ownership model prevents data races at compile time.</p><p>Rust was influenced by \
        ideas from functional programming, including immutability, higher-order functions and \
        algebraic data types. It is popular for systems programming and has been adopted by \
        many organizations for web services, command-line tools and embedded software.</p>\
        </article></body></html>";
    const SHELL: &str = "<html><head><title>App</title></head><body><p>Loading the app</p>\
        <div id=\"root\"></div><script src=\"/app.js\"></script></body></html>";

    /// Serves `/article`, `/shell` and 404 for anything else.
    async fn server() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let n = socket.read(&mut buf).await.unwrap_or(0);
                    let head = String::from_utf8_lossy(&buf[..n]).to_string();
                    let path = head.split_whitespace().nth(1).unwrap_or("").to_string();
                    let (status, body) = match path.as_str() {
                        "/article" => ("200 OK", ARTICLE),
                        "/shell" => ("200 OK", SHELL),
                        _ => ("404 Not Found", "missing"),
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

    /// Answers every page with `reply` and records what it rendered.
    struct Renderer {
        reply: Result<&'static str, &'static str>,
        rendered: Mutex<Vec<String>>,
    }

    impl PageRenderer for Renderer {
        fn render(
            &self,
            url: String,
            _max: Option<usize>,
        ) -> BoxFuture<'static, FetchedWebResource> {
            self.rendered.lock().unwrap().push(url.clone());
            let resource = match self.reply {
                Ok(content) => FetchedWebResource {
                    title: Some("Rendered".into()),
                    content: content.into(),
                    mime_type: "text/markdown".into(),
                    content_format: "text/markdown".into(),
                    extraction_error: None,
                    ..FetchedWebResource::error(&url, String::new(), String::new(), None)
                }
                .with_tier("browser"),
                Err(error) => FetchedWebResource::error(&url, String::new(), error.into(), None),
            };
            Box::pin(async move { resource })
        }
    }

    fn renderer(reply: Result<&'static str, &'static str>) -> Renderer {
        Renderer {
            reply,
            rendered: Mutex::new(Vec::new()),
        }
    }

    #[tokio::test]
    async fn a_good_http_page_never_reaches_the_browser() {
        let base = server().await;
        let browser = renderer(Ok("rendered"));
        let page = fetch_page(
            &format!("{base}/article"),
            &FetchOptions::default(),
            Some(&browser),
        )
        .await;
        assert!(page.content.contains("general-purpose"), "{page:?}");
        assert!(browser.rendered.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_refused_page_is_rendered_in_the_browser() {
        let base = server().await;
        let browser = renderer(Ok("rendered text"));
        let page = fetch_page(
            &format!("{base}/gone"),
            &FetchOptions::default(),
            Some(&browser),
        )
        .await;
        assert_eq!(page.content, "rendered text");
        assert_eq!(browser.rendered.lock().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn a_js_shell_is_rendered_and_its_http_text_kept_if_that_fails() {
        let base = server().await;
        let url = format!("{base}/shell");
        let rendered = renderer(Ok("the real app content"));
        let page = fetch_page(&url, &FetchOptions::default(), Some(&rendered)).await;
        assert_eq!(page.content, "the real app content");

        let failing = renderer(Err("timeout"));
        let page = fetch_page(&url, &FetchOptions::default(), Some(&failing)).await;
        assert_eq!(failing.rendered.lock().unwrap().len(), 1);
        assert!(page.extraction_error.is_none(), "{page:?}");
        assert!(
            page.content.contains("Loading the app"),
            "partial text kept: {page:?}"
        );
    }

    #[tokio::test]
    async fn when_every_tier_fails_the_browser_error_explains_an_unreachable_page() {
        let base = server().await;
        let failing = renderer(Err("WebView timeout"));
        let page = fetch_page(
            &format!("{base}/gone"),
            &FetchOptions::default(),
            Some(&failing),
        )
        .await;
        assert_eq!(page.extraction_error.as_deref(), Some("WebView timeout"));

        let page = fetch_page(&format!("{base}/gone"), &FetchOptions::default(), None).await;
        assert!(page.extraction_error.unwrap().contains("404"));
    }

    #[tokio::test]
    async fn single_tier_modes_use_only_that_tier() {
        let base = server().await;
        let browser = renderer(Ok("rendered"));
        let http_only = FetchOptions {
            mode: FetchMode::HttpOnly,
            ..FetchOptions::default()
        };
        let page = fetch_page(&format!("{base}/gone"), &http_only, Some(&browser)).await;
        assert!(page.extraction_error.is_some());
        assert!(browser.rendered.lock().unwrap().is_empty());

        let renderer_only = FetchOptions {
            mode: FetchMode::RendererOnly,
            ..FetchOptions::default()
        };
        let page = fetch_page(&format!("{base}/article"), &renderer_only, Some(&browser)).await;
        assert_eq!(page.content, "rendered");
        let page = fetch_page(&format!("{base}/article"), &renderer_only, None).await;
        assert!(page.extraction_error.is_some());
    }

    #[tokio::test]
    async fn several_pages_keep_their_order() {
        let base = server().await;
        let urls: Vec<String> = (0..6)
            .map(|i| format!("{base}/{}", if i % 2 == 0 { "article" } else { "gone" }))
            .collect();
        let browser: Arc<dyn PageRenderer> = Arc::new(renderer(Ok("rendered")));
        let pages = fetch_pages(urls.clone(), FetchOptions::default(), Some(browser)).await;
        assert_eq!(pages.len(), 6);
        for (i, page) in pages.iter().enumerate() {
            if i % 2 == 0 {
                assert!(page.content.contains("general-purpose"), "{i}: {page:?}");
            } else {
                assert_eq!(page.content, "rendered", "{i}");
            }
        }
    }

    #[tokio::test]
    async fn renderers_run_in_order_until_one_has_content() {
        let base = server().await;
        let first = renderer(Err("obscura failed"));
        let second = renderer(Ok("from the second tier"));
        let third = renderer(Ok("never asked"));
        let page = fetch_resource(
            &format!("{base}/gone"),
            &FetchOptions::default(),
            &[&first, &second, &third],
        )
        .await;
        assert_eq!(page.content, "from the second tier");
        assert_eq!(first.rendered.lock().unwrap().len(), 1);
        assert!(third.rendered.lock().unwrap().is_empty());
        // A refused page is not an escalation of usable HTTP content.
        assert!(!page.metadata.escalated);

        let failing = [renderer(Err("first")), renderer(Err("last tier error"))];
        let page = fetch_resource(
            &format!("{base}/gone"),
            &FetchOptions::default(),
            &[&failing[0], &failing[1]],
        )
        .await;
        assert_eq!(page.extraction_error.as_deref(), Some("last tier error"));
    }

    #[tokio::test]
    async fn a_rendered_js_shell_is_escalated_and_a_kept_one_partial() {
        let base = server().await;
        let url = format!("{base}/shell");
        let browser = renderer(Ok("the real app content"));
        let page = fetch_resource(&url, &FetchOptions::default(), &[&browser]).await;
        assert!(page.metadata.escalated);
        assert!(!page.metadata.partial);

        let failing = renderer(Err("timeout"));
        let page = fetch_resource(&url, &FetchOptions::default(), &[&failing]).await;
        assert!(page.metadata.partial);
        assert!(!page.metadata.escalated);
        assert_eq!(page.metadata.tier.as_deref(), Some("http"));

        let page = fetch_resource(&url, &FetchOptions::default(), &[]).await;
        assert!(
            page.metadata.partial,
            "no browser at all keeps the HTTP text"
        );
    }

    #[tokio::test]
    async fn a_good_http_page_is_tagged_http_and_unmarked() {
        let base = server().await;
        let browser = renderer(Ok("rendered"));
        let page = fetch_resource(
            &format!("{base}/article"),
            &FetchOptions::default(),
            &[&browser],
        )
        .await;
        assert_eq!(page.metadata.tier.as_deref(), Some("http"));
        assert!(!page.metadata.escalated && !page.metadata.partial);
    }

    #[tokio::test]
    async fn an_invalid_url_never_reaches_a_browser() {
        let browser = renderer(Ok("rendered"));
        let page = fetch_resource("not a url", &FetchOptions::default(), &[&browser]).await;
        assert_eq!(
            page.extraction_error.as_deref(),
            Some("Invalid URL: not a url")
        );
        assert!(browser.rendered.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn unordered_fetch_yields_every_page() {
        let base = server().await;
        let urls = vec![format!("{base}/article"), format!("{base}/gone")];
        let browser: Arc<dyn PageRenderer> = Arc::new(renderer(Ok("rendered")));
        let pages: Vec<_> =
            fetch_resources_unordered(urls, FetchOptions::default(), vec![browser], 8)
                .collect()
                .await;
        assert_eq!(pages.len(), 2);
        assert!(pages.iter().any(|p| p.content == "rendered"));
        assert!(pages.iter().any(|p| p.content.contains("general-purpose")));

        let none: Vec<_> = fetch_resources_unordered(vec![], FetchOptions::default(), vec![], 0)
            .collect()
            .await;
        assert!(none.is_empty());
    }

    #[tokio::test]
    async fn html_renderer_processes_html_and_tags_its_tier() {
        let ok = HtmlRenderer::new("webview", |_url: String| {
            Box::pin(async { Ok(ARTICLE.to_string()) })
                as BoxFuture<'static, Result<String, String>>
        });
        let page = ok.render("https://example.com/a".into(), None).await;
        assert_eq!(page.metadata.tier.as_deref(), Some("webview"));
        assert!(page.content.contains("general-purpose"));

        let failing = HtmlRenderer::new("webview", |_url: String| {
            Box::pin(async { Err("blocked".to_string()) })
                as BoxFuture<'static, Result<String, String>>
        });
        let page = failing.render("https://example.com/a".into(), None).await;
        assert_eq!(page.extraction_error.as_deref(), Some("blocked"));
    }
}
