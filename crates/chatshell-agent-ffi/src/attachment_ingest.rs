//! Attach-time ingest of a picked file: the core's
//! [`core::attachment_ingest`] for the mobile hosts. Hosts keep the
//! platform codecs (HEIC re-encoding, video frame decoding).

use chatshell_agent_core as core;
use core::attachment_ingest as ai;

use crate::documents::FittedImage;

/// What kind of file an attachment is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum AttachmentIngestKind {
    Image,
    Text,
    Data,
    Pdf,
    Office,
    Video,
}

impl From<ai::IngestKind> for AttachmentIngestKind {
    fn from(kind: ai::IngestKind) -> Self {
        match kind {
            ai::IngestKind::Image => Self::Image,
            ai::IngestKind::Text => Self::Text,
            ai::IngestKind::Data => Self::Data,
            ai::IngestKind::Pdf => Self::Pdf,
            ai::IngestKind::Office => Self::Office,
            ai::IngestKind::Video => Self::Video,
        }
    }
}

impl From<AttachmentIngestKind> for ai::IngestKind {
    fn from(kind: AttachmentIngestKind) -> Self {
        match kind {
            AttachmentIngestKind::Image => Self::Image,
            AttachmentIngestKind::Text => Self::Text,
            AttachmentIngestKind::Data => Self::Data,
            AttachmentIngestKind::Pdf => Self::Pdf,
            AttachmentIngestKind::Office => Self::Office,
            AttachmentIngestKind::Video => Self::Video,
        }
    }
}

/// The largest file of this kind that ingest accepts, in bytes.
#[uniffi::export]
pub fn attachment_size_limit(kind: AttachmentIngestKind) -> u64 {
    ai::size_limit(kind.into()) as u64
}

/// How a file name classifies.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AttachmentClass {
    pub kind: AttachmentIngestKind,
    pub mime_type: String,
    /// Byte limit of the kind.
    pub size_limit: u64,
    /// An image providers do not take (HEIC/HEIF): re-encode before ingest.
    pub needs_conversion: bool,
}

/// The kind, MIME type, and limit for a file name; `None` when unsupported.
#[uniffi::export]
pub fn classify_attachment(file_name: String) -> Option<AttachmentClass> {
    ai::classify(&file_name).map(|(kind, mime)| AttachmentClass {
        kind: kind.into(),
        mime_type: mime.to_string(),
        size_limit: ai::size_limit(kind) as u64,
        needs_conversion: ai::needs_image_conversion(&file_name),
    })
}

/// Lowercased extension (hidden files such as `.env` have none).
#[uniffi::export]
pub fn attachment_file_extension(file_name: String) -> String {
    ai::file_extension(&file_name)
}

/// Text of a text file: UTF-8, then BOM-marked UTF-16, then Latin-1.
#[uniffi::export]
pub fn decode_attachment_text(bytes: Vec<u8>) -> String {
    ai::decode_text(&bytes)
}

/// Ingest limits the hosts check before reading a file.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AttachmentIngestLimits {
    pub max_text_bytes: u64,
    pub max_binary_bytes: u64,
    pub max_video_bytes: u64,
    pub max_scanned_pages_inline: u32,
}

#[uniffi::export]
pub fn attachment_ingest_limits() -> AttachmentIngestLimits {
    AttachmentIngestLimits {
        max_text_bytes: ai::MAX_TEXT_BYTES as u64,
        max_binary_bytes: ai::MAX_BINARY_BYTES as u64,
        max_video_bytes: ai::MAX_VIDEO_BYTES as u64,
        max_scanned_pages_inline: ai::MAX_SCANNED_PAGES_INLINE as u32,
    }
}

/// What the host's video decoder found.
#[derive(Debug, Clone, uniffi::Record)]
pub struct VideoProbe {
    pub duration_secs: Option<f64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// A JPEG grid of evenly spaced frames.
    pub contact_sheet: Option<Vec<u8>>,
}

/// Why a file could not be attached. Hosts word the message.
#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum AttachmentIngestError {
    #[error("file of {size} bytes is over the {limit} byte limit")]
    TooLarge { size: u64, limit: u64 },
    #[error("unsupported file")]
    Unsupported,
    #[error("{reason}")]
    Unreadable { reason: String },
}

/// A file ready to stage for the next message.
#[derive(Debug, Clone, uniffi::Record)]
pub struct IngestedFile {
    pub mime_type: String,
    pub kind: AttachmentIngestKind,
    /// The bytes to store (the fitted image for images).
    pub bytes: Vec<u8>,
    /// What the model reads; empty for images and scanned PDFs.
    pub text: String,
    /// The image, a scanned PDF's first pages, or a video's contact sheet.
    pub images: Vec<FittedImage>,
    pub page_count: Option<u32>,
    pub is_scanned: bool,
}

fn fitted(image: core::image_fit::FittedImage) -> FittedImage {
    FittedImage {
        bytes: image.bytes,
        mime_type: image.mime_type,
        width: image.width,
        height: image.height,
        changed: image.changed,
    }
}

/// Ingest a picked file. `converted_image` is the host's re-encoding of
/// an image that needs conversion; `video` is the host's probe of a video.
#[uniffi::export]
pub fn ingest_attachment(
    bytes: Vec<u8>,
    file_name: String,
    converted_image: Option<Vec<u8>>,
    video: Option<VideoProbe>,
) -> Result<IngestedFile, AttachmentIngestError> {
    let video = video.map(|v| ai::VideoProbe {
        duration_secs: v.duration_secs,
        width: v.width,
        height: v.height,
        contact_sheet: v.contact_sheet,
    });
    let ingested = ai::ingest(bytes, &file_name, converted_image, video).map_err(|e| match e {
        ai::IngestRejection::TooLarge { size, limit } => {
            AttachmentIngestError::TooLarge { size, limit }
        }
        ai::IngestRejection::Unsupported => AttachmentIngestError::Unsupported,
        ai::IngestRejection::Unreadable { reason } => AttachmentIngestError::Unreadable { reason },
    })?;
    Ok(IngestedFile {
        mime_type: ingested.mime_type,
        kind: ingested.kind.into(),
        bytes: ingested.bytes,
        text: ingested.text,
        images: ingested.images.into_iter().map(fitted).collect(),
        page_count: ingested.page_count,
        is_scanned: ingested.is_scanned,
    })
}

/// A scanned PDF's page images for `first..=last` (1-based), fitted.
#[uniffi::export]
pub fn scanned_pdf_page_images(
    bytes: Vec<u8>,
    page_count: u32,
    first: u32,
    last: u32,
) -> Vec<FittedImage> {
    ai::scanned_page_images(&bytes, page_count as usize, first as usize, last as usize)
        .into_iter()
        .map(fitted)
        .collect()
}
