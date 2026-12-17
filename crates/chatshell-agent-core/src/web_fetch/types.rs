//! The fetched-resource shape desktop's fetch pipeline returns.

use chrono::Utc;
use serde::{Deserialize, Serialize};

/// Metadata for web fetch results
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WebFetchMetadata {
    pub keywords: Option<String>,
    pub headings: Vec<String>,
    pub fetched_at: String,
    pub original_length: Option<usize>,
    pub truncated: bool,
    pub favicon_url: Option<String>,
    /// Which fetch tier produced the content: `http`, `obscura`, `webview`,
    /// `chrome`, or `jina`. `None` for restored rows and errors.
    pub tier: Option<String>,
    /// The plain-HTTP result was escalated to a browser tier.
    pub escalated: bool,
    /// Escalation was attempted but every browser tier failed, so the
    /// plain-HTTP content was kept. The model must treat it as incomplete.
    pub partial: bool,
}

impl WebFetchMetadata {
    /// Metadata stamped now, with nothing extracted.
    pub fn now() -> Self {
        Self {
            fetched_at: Utc::now().to_rfc3339(),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FetchedWebResource {
    pub url: String,
    pub title: Option<String>,
    pub description: Option<String>,
    pub mime_type: String,
    pub content_format: String, // MIME type of converted content (e.g., "text/markdown")
    pub content: String,
    pub extraction_error: Option<String>,
    pub metadata: WebFetchMetadata,
}

impl FetchedWebResource {
    /// Tag which fetch tier produced this resource.
    pub fn with_tier(mut self, tier: &str) -> Self {
        self.metadata.tier = Some(tier.to_string());
        self
    }

    /// Mark that a browser tier was used after plain HTTP.
    pub fn mark_escalated(mut self) -> Self {
        self.metadata.escalated = true;
        self
    }

    /// Mark content as incomplete: escalation was attempted, every browser
    /// tier failed, and the plain-HTTP result was kept.
    pub fn mark_partial(mut self) -> Self {
        self.metadata.partial = true;
        self
    }

    /// Create an error response with default metadata
    pub fn error(url: &str, mime_type: String, error: String, favicon_url: Option<String>) -> Self {
        FetchedWebResource {
            url: url.to_string(),
            title: None,
            description: None,
            mime_type: mime_type.clone(),
            content_format: mime_type,
            content: String::new(),
            extraction_error: Some(error),
            metadata: WebFetchMetadata {
                favicon_url,
                ..WebFetchMetadata::now()
            },
        }
    }

    /// Create a direct-image response. Image bytes are not downloaded or
    /// stored by the fetch pipeline anymore; the content carries guidance
    /// steering the model to the `read` tool, which fetches image URLs
    /// through its own in-memory URL path.
    pub fn image(url: &str, mime_type: String) -> Self {
        FetchedWebResource {
            url: url.to_string(),
            title: None,
            description: None,
            content_format: mime_type.clone(),
            mime_type,
            content: "This URL is a direct image. Use the read tool on the URL to \
                      fetch and inspect it (inline pixels for vision-capable models, \
                      or with a \"question\" for a vision-model answer)."
                .to_string(),
            extraction_error: None,
            metadata: WebFetchMetadata::now(),
        }
    }
}
