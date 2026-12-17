//! The mobile apps' web fetch chain: which tier fetches a page, and when a
//! result is good enough.
//!
//! `Auto` tries plain HTTP first ([`probe_http`]). A page HTTP could not
//! get (network error, non-2xx) or that is a JavaScript shell goes to the
//! app's [`PageRenderer`] (a WebView), then to Jina Reader when the user
//! has a key. A JS shell's HTTP text is kept: if every later tier fails,
//! partial content beats an error. Rendering stays in the app; only the
//! decisions are here, so iOS and Android fetch the same way.

use std::sync::Arc;

use futures::StreamExt;
use futures::future::BoxFuture;

use crate::web_fetch::{FetchedResource, HttpVerdict, fetch_jina, probe_http};

/// Which tiers a fetch may use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FetchMode {
    /// HTTP, then the renderer, then Jina (with a key).
    #[default]
    Auto,
    HttpOnly,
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

/// Renders a page in a browser the app owns (a WebView) and extracts it.
/// Must resolve, with an `extraction_error` at worst.
pub trait PageRenderer: Send + Sync {
    fn render(&self, url: String, max_chars: Option<usize>) -> BoxFuture<'static, FetchedResource>;
}

/// How many pages [`fetch_pages`] fetches at once: renderers usually share
/// one WebView, so a wider fan-out only queues loads.
pub const MAX_CONCURRENT_FETCHES: usize = 4;

fn has_content(resource: &FetchedResource) -> bool {
    resource.extraction_error.is_none() && !resource.content.trim().is_empty()
}

fn no_renderer(url: &str) -> FetchedResource {
    FetchedResource::error(url, "", "No browser is available to render this page")
}

/// Fetch one page through the tiers `options.mode` allows.
pub async fn fetch_page(
    url: &str,
    options: &FetchOptions,
    renderer: Option<&dyn PageRenderer>,
) -> FetchedResource {
    let render = |url: &str| -> BoxFuture<'static, FetchedResource> {
        match renderer {
            Some(renderer) => renderer.render(url.to_string(), options.max_chars),
            None => {
                let missing = no_renderer(url);
                Box::pin(async move { missing })
            }
        }
    };
    match options.mode {
        FetchMode::HttpOnly => probe_http(url, options.max_chars).await.resource,
        FetchMode::RendererOnly => render(url).await,
        FetchMode::JinaOnly => fetch_jina(url, options.jina_api_key.as_deref()).await,
        FetchMode::Auto => {
            let http = probe_http(url, options.max_chars).await;
            if http.verdict == HttpVerdict::Done && has_content(&http.resource) {
                return http.resource;
            }
            let mut rendered = None;
            if renderer.is_some() {
                tracing::info!(
                    "web fetch: HTTP {:?} for {url}, rendering in the app's browser",
                    http.verdict
                );
                let page = render(url).await;
                if has_content(&page) {
                    return page;
                }
                rendered = Some(page);
            }
            if options.jina_api_key.is_some() {
                let jina = fetch_jina(url, options.jina_api_key.as_deref()).await;
                if has_content(&jina) {
                    return jina;
                }
            }
            // A JS shell's text is partial content: better than an error.
            if !http.resource.content.trim().is_empty() {
                return http.resource;
            }
            // HTTP never reached the page: the browser's error says more.
            match rendered {
                Some(page) if http.verdict == HttpVerdict::Failed => page,
                _ => http.resource,
            }
        }
    }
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
        fn render(&self, url: String, _max: Option<usize>) -> BoxFuture<'static, FetchedResource> {
            self.rendered.lock().unwrap().push(url.clone());
            let resource = match self.reply {
                Ok(content) => FetchedResource {
                    url,
                    title: Some("Rendered".into()),
                    description: None,
                    content: content.into(),
                    mime_type: "text/markdown".into(),
                    content_format: "text/markdown".into(),
                    extraction_error: None,
                    needs_browser: false,
                },
                Err(error) => FetchedResource::error(&url, "", error),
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
}
