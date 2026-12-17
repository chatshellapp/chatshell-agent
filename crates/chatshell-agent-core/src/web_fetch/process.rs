//! Turning a fetched body into the content the model reads: Readability +
//! htmd for HTML, code blocks for JSON and XML, text as is.

use readability::extractor::extract;
use scraper::{Html, Selector};
use std::io::Cursor;
use std::sync::LazyLock;
use url::Url;

use regex::Regex;

use super::extract::{
    extract_favicon_url, extract_headings, extract_meta_description, extract_meta_keywords,
    normalize_html_images, truncate_by_chars,
};
use super::spa_detect::{has_low_quality_text, looks_like_js_shell};
use super::types::{FetchedWebResource, WebFetchMetadata};

/// Shared post-processing for HTML rendered by a browser tier (Obscura or
/// headless Chrome): favicon extraction plus Readability extraction.
pub fn process_browser_html(url: &str, html: &str, max_chars: Option<usize>) -> FetchedWebResource {
    let favicon_url = extract_favicon_url(url, Some(html));
    process_html_with_readability(url, html, "text/html".to_string(), max_chars, favicon_url)
}

/// Process HTML content using Mozilla's Readability algorithm and convert to markdown
pub fn process_html_with_readability(
    url: &str,
    html_content: &str,
    mime_type: String,
    max_chars: Option<usize>,
    favicon_url: Option<String>,
) -> FetchedWebResource {
    // Parse document for metadata extraction
    let document = Html::parse_document(html_content);
    let description = extract_meta_description(&document);
    let keywords = extract_meta_keywords(&document);
    let headings = extract_headings(&document);

    // Use Readability algorithm for main content extraction
    let parsed_url = match Url::parse(url) {
        Ok(u) => u,
        Err(e) => {
            return FetchedWebResource::error(
                url,
                mime_type,
                format!("Invalid URL: {}", e),
                favicon_url,
            );
        }
    };

    // Create a cursor from the HTML content for readability
    let mut cursor = Cursor::new(html_content.as_bytes());

    let (title, content_html) = match extract(&mut cursor, &parsed_url) {
        Ok(product) => (Some(product.title), product.content),
        Err(e) => {
            tracing::warn!("Readability extraction failed: {}, using fallback", e);
            // Fallback: use the entire body
            let title = Selector::parse("title")
                .ok()
                .and_then(|sel| document.select(&sel).next())
                .map(|el| el.text().collect::<String>().trim().to_string())
                .filter(|s| !s.is_empty());

            let body_html = Selector::parse("body")
                .ok()
                .and_then(|sel| document.select(&sel).next())
                .map(|el| el.html())
                .unwrap_or_else(|| html_content.to_string());

            (title, body_html)
        }
    };

    // Normalize img tags before markdown conversion to handle complex attributes
    let normalized_html = normalize_html_images(&content_html);

    // Convert extracted HTML to markdown
    let markdown = strip_data_uri_images(&htmd::convert(&normalized_html).unwrap_or_default());
    let original_length = markdown.chars().count();

    let (extracted_content, truncated) = match max_chars {
        Some(limit) => truncate_by_chars(&markdown, limit),
        None => (markdown, false),
    };

    // Clean up whitespace
    let cleaned_content = extracted_content
        .lines()
        .map(|line| line.trim_end())
        .collect::<Vec<_>>()
        .join("\n")
        .trim()
        .to_string();

    FetchedWebResource {
        url: url.to_string(),
        title,
        description,
        mime_type,
        content_format: "text/markdown".to_string(),
        content: cleaned_content,
        extraction_error: None,
        metadata: WebFetchMetadata {
            keywords,
            headings,
            original_length: Some(original_length),
            truncated,
            favicon_url,
            ..WebFetchMetadata::now()
        },
    }
}

/// Process plain text content
pub fn process_text_content(
    url: &str,
    text_content: &str,
    mime_type: String,
    max_chars: Option<usize>,
    favicon_url: Option<String>,
) -> FetchedWebResource {
    let original_length = text_content.chars().count();
    let (content, truncated) = match max_chars {
        Some(limit) => truncate_by_chars(text_content, limit),
        None => (text_content.to_string(), false),
    };

    FetchedWebResource {
        url: url.to_string(),
        title: None,
        description: None,
        mime_type: mime_type.clone(),
        content_format: mime_type,
        content,
        extraction_error: None,
        metadata: WebFetchMetadata {
            keywords: None,
            headings: vec![],
            original_length: Some(original_length),
            truncated,
            favicon_url,
            ..WebFetchMetadata::now()
        },
    }
}

/// Process JSON content (format as code block)
pub fn process_json_content(
    url: &str,
    json_content: &str,
    max_chars: Option<usize>,
    favicon_url: Option<String>,
) -> FetchedWebResource {
    // Pretty-print JSON if possible
    let formatted = serde_json::from_str::<serde_json::Value>(json_content)
        .ok()
        .and_then(|v| serde_json::to_string_pretty(&v).ok())
        .unwrap_or_else(|| json_content.to_string());

    let markdown_content = format!("```json\n{}\n```", formatted);
    let original_length = markdown_content.chars().count();

    let (content, truncated) = match max_chars {
        Some(limit) => truncate_by_chars(&markdown_content, limit),
        None => (markdown_content, false),
    };

    FetchedWebResource {
        url: url.to_string(),
        title: None,
        description: Some("JSON data".to_string()),
        mime_type: "application/json".to_string(),
        content_format: "text/markdown".to_string(),
        content,
        extraction_error: None,
        metadata: WebFetchMetadata {
            keywords: None,
            headings: vec![],
            original_length: Some(original_length),
            truncated,
            favicon_url,
            ..WebFetchMetadata::now()
        },
    }
}

/// Process XML content (format as code block)
pub fn process_xml_content(
    url: &str,
    xml_content: &str,
    mime_type: String,
    max_chars: Option<usize>,
) -> FetchedWebResource {
    let markdown_content = format!("```xml\n{}\n```", xml_content);
    let original_length = markdown_content.chars().count();

    let (content, truncated) = match max_chars {
        Some(limit) => truncate_by_chars(&markdown_content, limit),
        None => (markdown_content, false),
    };

    FetchedWebResource {
        url: url.to_string(),
        title: None,
        description: Some("XML data".to_string()),
        mime_type,
        content_format: "text/markdown".to_string(),
        content,
        extraction_error: None,
        metadata: WebFetchMetadata {
            keywords: None,
            headings: vec![],
            original_length: Some(original_length),
            truncated,
            favicon_url: None,
            ..WebFetchMetadata::now()
        },
    }
}

/// A decoded body processed by its MIME type, the way the HTTP tier does
/// it on every platform.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessedBody {
    pub resource: FetchedWebResource,
    /// The body was HTML that looks client-rendered, or its extracted text
    /// reads like a JS gate or a navigation shell: a browser tier should
    /// fetch the page again.
    pub needs_browser: bool,
}

impl ProcessedBody {
    fn plain(resource: FetchedWebResource) -> Self {
        Self {
            resource,
            needs_browser: false,
        }
    }
}

/// Process a decoded HTTP body by its MIME type (lowercase, no parameters):
/// HTML through Readability (also for unlabeled bodies that look like
/// HTML), Markdown and text as is, JSON and XML as code blocks; binary
/// types are an error. Results are tagged with the `http` tier.
pub fn process_body(
    url: &str,
    body: &str,
    mime_type: &str,
    max_chars: Option<usize>,
) -> ProcessedBody {
    let html = |mime: &str| {
        let favicon_url = extract_favicon_url(url, Some(body));
        let resource =
            process_html_with_readability(url, body, mime.to_string(), max_chars, favicon_url)
                .with_tier("http");
        let extracted_chars = resource.metadata.original_length.unwrap_or(0);
        let needs_browser = resource.extraction_error.is_none()
            && (looks_like_js_shell(body, extracted_chars)
                || has_low_quality_text(&resource.content));
        ProcessedBody {
            resource,
            needs_browser,
        }
    };
    let text = |mime: &str| {
        ProcessedBody::plain(
            process_text_content(url, body, mime.to_string(), max_chars, None).with_tier("http"),
        )
    };
    match mime_type {
        "text/html" | "application/xhtml+xml" => html(mime_type),
        "text/markdown" | "text/x-markdown" => text("text/markdown"),
        "text/plain" => text(mime_type),
        "application/json" => {
            ProcessedBody::plain(process_json_content(url, body, max_chars, None).with_tier("http"))
        }
        "application/xml" | "text/xml" => ProcessedBody::plain(
            process_xml_content(url, body, mime_type.to_string(), max_chars).with_tier("http"),
        ),
        mime if is_binary(mime) => ProcessedBody::plain(
            FetchedWebResource::error(
                url,
                mime.to_string(),
                format!("Unsupported content type: {mime}. Binary content cannot be processed."),
                None,
            )
            .with_tier("http"),
        ),
        // Many sites don't set content-type correctly.
        _ if looks_like_html(body) => html("text/html"),
        _ => text(mime_type),
    }
}

fn is_binary(mime: &str) -> bool {
    mime.starts_with("image/")
        || mime.starts_with("audio/")
        || mime.starts_with("video/")
        || mime == "application/pdf"
        || mime == "application/octet-stream"
}

fn looks_like_html(body: &str) -> bool {
    let trimmed = body.trim();
    ["<!DOCTYPE", "<!doctype", "<html", "<HTML"]
        .iter()
        .any(|p| trimmed.starts_with(p))
}

/// Markdown image whose destination is an inline `data:` URI (inline `<svg>`
/// icons, base64 `<img>`): such payloads are unreadable to the model and
/// routinely dwarf the article text; the alt text is kept when present.
static DATA_URI_IMAGE_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r#"(?i)!\[([^\]]*)\]\(\s*(?:<data:[^>]*>|data:[^)\s]*)(?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?\s*\)"#,
    )
    .unwrap()
});

/// Drop inline `data:` image payloads from reader-mode markdown.
pub fn strip_data_uri_images(markdown: &str) -> String {
    DATA_URI_IMAGE_RE
        .replace_all(markdown, |captures: &regex::Captures| {
            let alt = captures.get(1).map(|m| m.as_str()).unwrap_or("").trim();
            if alt.is_empty() {
                String::new()
            } else {
                format!("![{}]", alt)
            }
        })
        .into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn process_body_dispatches_by_mime_type() {
        let url = "https://example.com/a";
        let json = process_body(url, r#"{"a":1}"#, "application/json", None).resource;
        assert_eq!(json.content, "```json\n{\n  \"a\": 1\n}\n```");
        assert_eq!(json.metadata.tier.as_deref(), Some("http"));
        let xml = process_body(url, "<a/>", "text/xml", None).resource;
        assert_eq!(xml.content, "```xml\n<a/>\n```");
        let md = process_body(url, "# T", "text/x-markdown", None).resource;
        assert_eq!(
            (md.content.as_str(), md.mime_type.as_str()),
            ("# T", "text/markdown")
        );
        let pdf = process_body(url, "%PDF", "application/pdf", None);
        assert!(pdf.resource.extraction_error.is_some());
        assert_eq!(pdf.resource.metadata.tier.as_deref(), Some("http"));
        assert!(!pdf.needs_browser);
        let other = process_body(url, "plain words", "application/x-foo", None).resource;
        assert_eq!(other.content, "plain words");
    }

    #[test]
    fn process_body_flags_js_shells_for_a_browser() {
        let url = "https://example.com/app";
        let shell = r#"<html><head><title>App</title></head><body><div id="root"></div><script src="/app.js"></script></body></html>"#;
        assert!(process_body(url, shell, "text/html", None).needs_browser);
        // Unlabeled bodies that look like HTML go through the same path.
        assert!(process_body(url, shell, "", None).needs_browser);
        let article = format!(
            "<html><head><title>Post</title></head><body><article><h1>Post</h1>{}</article></body></html>",
            "<p>This is a long enough paragraph of real article text for readability to keep.</p>"
                .repeat(40)
        );
        let processed = process_body(url, &article, "text/html", None);
        assert!(!processed.needs_browser);
        assert!(processed.resource.content.contains("real article text"));
    }

    #[test]
    fn strips_data_uri_image_keeping_alt_text() {
        let md = "Before\n\n![logo](data:image/png;base64,iVBORw0KGgo=)\n\nAfter";
        assert_eq!(strip_data_uri_images(md), "Before\n\n![logo]\n\nAfter");
    }

    #[test]
    fn strips_data_uri_image_without_alt_entirely() {
        let md = "Before\n\n![](data:image/svg+xml;base64,PHN2Zy8+)\n\nAfter";
        assert_eq!(strip_data_uri_images(md), "Before\n\n\n\nAfter");
    }

    #[test]
    fn keeps_remote_image_links() {
        let md = "![chart](https://example.com/chart.png)";
        assert_eq!(strip_data_uri_images(md), md);
    }
}
