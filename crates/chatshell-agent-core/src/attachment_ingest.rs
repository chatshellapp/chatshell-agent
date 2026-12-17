//! Attach-time ingest of a picked file for the mobile hosts: classification,
//! size limits, text decoding, PDF text layer and scanned pages, Office
//! text, the video description, and image fitting. Hosts keep the platform
//! codecs (HEIC re-encoding, video frame decoding) and feed their output in.

use crate::attachment_projection::has_text_layer;
use crate::image_fit::{FittedImage, fit_image};
use crate::office;

/// Largest text or data file.
pub const MAX_TEXT_BYTES: usize = 10 * 1024 * 1024;
/// Largest image, PDF, or Office document.
pub const MAX_BINARY_BYTES: usize = 50 * 1024 * 1024;
/// Largest video.
pub const MAX_VIDEO_BYTES: usize = 100 * 1024 * 1024;
/// Scanned PDF pages sent as images on attach; the rest stay readable
/// through the `read` tool.
pub const MAX_SCANNED_PAGES_INLINE: usize = 5;

const TEXT_EXTENSIONS: &[&str] = &[
    "txt", "md", "markdown", "rst", "log", "json", "jsonl", "yaml", "yml", "toml", "xml", "html",
    "htm", "css", "js", "jsx", "ts", "tsx", "py", "rb", "go", "rs", "swift", "kt", "java", "c",
    "h", "cc", "cpp", "hpp", "m", "mm", "cs", "php", "sh", "zsh", "bash", "sql", "ini", "cfg",
    "conf", "env", "tex", "srt", "vtt", "svg", "r", "lua", "dart", "scala", "ex", "exs", "hs",
    "pl", "vue", "svelte",
];
const DATA_EXTENSIONS: &[&str] = &["csv", "tsv"];
const VIDEO_EXTENSIONS: &[&str] = &["mp4", "mov", "m4v", "webm", "mkv", "avi"];
const IMAGE_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "gif", "webp", "heic", "heif"];
/// Images a provider does not take: the host re-encodes them first.
const CONVERTED_IMAGE_EXTENSIONS: &[&str] = &["heic", "heif"];

/// What kind of file an attachment is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IngestKind {
    Image,
    /// Plain text, Markdown, code, JSON: inlined as text.
    Text,
    /// CSV/TSV: inlined only when small, else previewed in the manifest.
    Data,
    Pdf,
    /// docx/xlsx/pptx (and the legacy binaries, which fail with advice).
    Office,
    /// Metadata plus a contact sheet image; the bytes never reach the model.
    Video,
}

/// Lowercased extension of a file name. Hidden files such as `.env` and
/// names ending in a dot have none.
pub fn file_extension(file_name: &str) -> String {
    let base = file_name.rsplit(['/', '\\']).next().unwrap_or(file_name);
    match base.rfind('.') {
        Some(dot) if dot > 0 && dot + 1 < base.len() => base[dot + 1..].to_ascii_lowercase(),
        _ => String::new(),
    }
}

/// MIME type for an extension; `text/plain` when unknown.
pub fn mime_type(ext: &str) -> &'static str {
    match ext.to_ascii_lowercase().as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "heic" => "image/heic",
        "heif" => "image/heif",
        "pdf" => "application/pdf",
        "csv" => "text/csv",
        "tsv" => "text/tab-separated-values",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "docm" => "application/vnd.ms-word.document.macroEnabled.12",
        "xlsx" => "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "xlsm" => "application/vnd.ms-excel.sheet.macroEnabled.12",
        "pptx" => "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "pptm" => "application/vnd.ms-powerpoint.presentation.macroEnabled.12",
        "doc" => "application/msword",
        "xls" => "application/vnd.ms-excel",
        "ppt" => "application/vnd.ms-powerpoint",
        "mp4" => "video/mp4",
        "mov" => "video/quicktime",
        "m4v" => "video/x-m4v",
        "webm" => "video/webm",
        "mkv" => "video/x-matroska",
        "avi" => "video/x-msvideo",
        "md" | "markdown" => "text/markdown",
        "json" | "jsonl" => "application/json",
        "html" | "htm" => "text/html",
        "css" => "text/css",
        "js" | "jsx" => "text/javascript",
        "xml" => "application/xml",
        "svg" => "image/svg+xml",
        _ => "text/plain",
    }
}

/// The kind and MIME type for a file name, or `None` when unsupported.
pub fn classify(file_name: &str) -> Option<(IngestKind, &'static str)> {
    let ext = file_extension(file_name);
    let ext = ext.as_str();
    let kind = if IMAGE_EXTENSIONS.contains(&ext) {
        IngestKind::Image
    } else if ext == "pdf" {
        IngestKind::Pdf
    } else if DATA_EXTENSIONS.contains(&ext) {
        IngestKind::Data
    } else if office::is_office_extension(ext) || office::is_legacy_office_extension(ext) {
        IngestKind::Office
    } else if VIDEO_EXTENSIONS.contains(&ext) {
        IngestKind::Video
    } else if TEXT_EXTENSIONS.contains(&ext) || ext.is_empty() {
        IngestKind::Text
    } else {
        return None;
    };
    Some((kind, mime_type(ext)))
}

/// Byte limit of a kind.
pub fn size_limit(kind: IngestKind) -> usize {
    match kind {
        IngestKind::Text | IngestKind::Data => MAX_TEXT_BYTES,
        IngestKind::Video => MAX_VIDEO_BYTES,
        IngestKind::Image | IngestKind::Pdf | IngestKind::Office => MAX_BINARY_BYTES,
    }
}

/// Whether the host must re-encode this image before ingest (HEIC/HEIF).
pub fn needs_image_conversion(file_name: &str) -> bool {
    CONVERTED_IMAGE_EXTENSIONS.contains(&file_extension(file_name).as_str())
}

/// Text of a text file: UTF-8, then BOM-marked UTF-16, then Latin-1.
pub fn decode_text(bytes: &[u8]) -> String {
    if let Ok(text) = std::str::from_utf8(bytes) {
        return text.to_string();
    }
    if let Some((encoding, _)) = encoding_rs::Encoding::for_bom(bytes)
        && encoding != encoding_rs::UTF_8
    {
        let (text, _, malformed) = encoding.decode(bytes);
        if !malformed {
            return text.into_owned();
        }
    }
    bytes.iter().map(|&b| b as char).collect()
}

/// Text of a file with an unknown extension: strict UTF-8 without NUL
/// bytes, within the text limit.
pub fn sniff_text(bytes: &[u8]) -> Option<String> {
    if bytes.len() > MAX_TEXT_BYTES {
        return None;
    }
    let text = std::str::from_utf8(bytes).ok()?;
    (!text.contains('\0')).then(|| text.to_string())
}

/// Text of an Office document (Markdown, or a bounded TSV view for
/// workbooks). Legacy binaries fail with conversion advice.
pub fn office_text(
    bytes: &[u8],
    ext: &str,
    sheet: Option<&str>,
    range: Option<&str>,
) -> Result<String, String> {
    let ext = ext.trim_start_matches('.').to_ascii_lowercase();
    if office::is_legacy_office_extension(&ext) {
        return Err(office::legacy_message(&ext));
    }
    match ext.as_str() {
        "docx" | "docm" => office::read_docx(bytes).map_err(|e| e.to_string()),
        "pptx" | "pptm" => office::read_pptx(bytes).map_err(|e| e.to_string()),
        "xlsx" | "xlsm" => office::read_xlsx(bytes, sheet, range, false).map_err(|e| e.to_string()),
        other => Err(format!("Not an Office document: .{other}")),
    }
}

/// The scan images of `first..=last` (1-based, clamped to the document),
/// each the page's largest image fitted for providers. Pages without a
/// usable image are skipped.
pub fn scanned_page_images(
    bytes: &[u8],
    page_count: usize,
    first: usize,
    last: usize,
) -> Vec<FittedImage> {
    let max_page = page_count.max(1);
    (first.max(1)..=last.min(max_page))
        .filter_map(|page| {
            let images = crate::pdf_images::extract_page_images(bytes, page).ok()?;
            fit_image(&images.images.first()?.bytes).ok()
        })
        .collect()
}

/// What the host's video decoder found.
#[derive(Debug, Clone, Default)]
pub struct VideoProbe {
    pub duration_secs: Option<f64>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// A JPEG grid of evenly spaced frames.
    pub contact_sheet: Option<Vec<u8>>,
}

/// Why a file could not be attached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IngestRejection {
    TooLarge { size: u64, limit: u64 },
    Unsupported,
    Unreadable { reason: String },
}

/// A file ready to stage for the next message.
#[derive(Debug, Clone)]
pub struct Ingested {
    pub mime_type: String,
    pub kind: IngestKind,
    /// The bytes to store (the fitted image for images).
    pub bytes: Vec<u8>,
    /// What the model reads; empty for images and scanned PDFs.
    pub text: String,
    /// What the model sees: the image, a scanned PDF's first pages, or a
    /// video's contact sheet.
    pub images: Vec<FittedImage>,
    pub page_count: Option<u32>,
    /// A PDF without a text layer.
    pub is_scanned: bool,
}

impl Ingested {
    fn new(mime_type: &str, kind: IngestKind, bytes: Vec<u8>, text: String) -> Self {
        Self {
            mime_type: mime_type.to_string(),
            kind,
            bytes,
            text,
            images: Vec::new(),
            page_count: None,
            is_scanned: false,
        }
    }
}

/// Ingest a picked file. `converted_image` carries the host's re-encoding
/// of an image providers do not take ([`needs_image_conversion`]);
/// `video` carries the host's probe of a video.
pub fn ingest(
    bytes: Vec<u8>,
    file_name: &str,
    converted_image: Option<Vec<u8>>,
    video: Option<VideoProbe>,
) -> Result<Ingested, IngestRejection> {
    let Some((kind, mime)) = classify(file_name) else {
        return sniff_text(&bytes)
            .map(|text| Ingested::new("text/plain", IngestKind::Text, bytes, text))
            .ok_or(IngestRejection::Unsupported);
    };
    let limit = size_limit(kind);
    if bytes.len() > limit {
        return Err(IngestRejection::TooLarge {
            size: bytes.len() as u64,
            limit: limit as u64,
        });
    }
    let unreadable = |reason: String| IngestRejection::Unreadable { reason };
    match kind {
        IngestKind::Image => {
            let source = converted_image.as_deref().unwrap_or(&bytes);
            let fitted = fit_image(source).map_err(unreadable)?;
            let mut ingested =
                Ingested::new(&fitted.mime_type, kind, fitted.bytes.clone(), String::new());
            ingested.images.push(fitted);
            Ok(ingested)
        }
        IngestKind::Text | IngestKind::Data => {
            let text = decode_text(&bytes);
            Ok(Ingested::new(mime, kind, bytes, text))
        }
        IngestKind::Pdf => {
            let document = crate::pdf_text::extract_pdf_text_document(&bytes)
                .map_err(|e| unreadable(e.to_string()))?;
            let mut ingested = Ingested::new(mime, kind, Vec::new(), String::new());
            ingested.page_count = Some(document.page_count as u32);
            if has_text_layer(&document.text) {
                ingested.text = document.text;
            } else {
                // Scanned: the model reads the first page images instead.
                ingested.is_scanned = true;
                let last = document.page_count.clamp(1, MAX_SCANNED_PAGES_INLINE);
                ingested.images = scanned_page_images(&bytes, document.page_count, 1, last);
            }
            ingested.bytes = bytes;
            Ok(ingested)
        }
        IngestKind::Office => {
            let text =
                office_text(&bytes, &file_extension(file_name), None, None).map_err(unreadable)?;
            Ok(Ingested::new(mime, kind, bytes, text))
        }
        IngestKind::Video => {
            let probe = video.unwrap_or_default();
            let mut lines = vec![format!("Video: {file_name}")];
            if let Some(duration) = probe.duration_secs.filter(|d| d.is_finite() && *d > 0.0) {
                lines.push(format!("Duration: {duration:.1} s"));
            }
            if let (Some(w), Some(h)) = (probe.width, probe.height)
                && w > 0
                && h > 0
            {
                lines.push(format!("Resolution: {w}x{h}"));
            }
            let sheet = probe
                .contact_sheet
                .filter(|s| !s.is_empty())
                .and_then(|s| fit_image(&s).ok());
            let mut ingested = Ingested::new(mime, kind, bytes, String::new());
            match sheet {
                Some(sheet) => {
                    lines.push(
                        "A contact sheet of evenly spaced frames is attached as an image (left to \
                         right, top to bottom)."
                            .to_string(),
                    );
                    ingested.images.push(sheet);
                }
                None => lines.push("No frames could be decoded on this device.".to_string()),
            }
            ingested.text = lines.join("\n");
            Ok(ingested)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extensions_follow_path_extension_rules() {
        assert_eq!(file_extension("a/b/Report.PDF"), "pdf");
        assert_eq!(file_extension(".env"), "");
        assert_eq!(file_extension("trailing."), "");
        assert_eq!(file_extension("noext"), "");
        assert_eq!(file_extension("C:\\x\\y.tar.gz"), "gz");
    }

    #[test]
    fn classification_and_limits() {
        assert_eq!(
            classify("shot.HEIC"),
            Some((IngestKind::Image, "image/heic"))
        );
        assert_eq!(
            classify("doc.pdf"),
            Some((IngestKind::Pdf, "application/pdf"))
        );
        assert_eq!(
            classify("t.tsv"),
            Some((IngestKind::Data, "text/tab-separated-values"))
        );
        assert_eq!(
            classify("old.doc"),
            Some((IngestKind::Office, "application/msword"))
        );
        assert_eq!(
            classify("clip.mov"),
            Some((IngestKind::Video, "video/quicktime"))
        );
        assert_eq!(classify("README"), Some((IngestKind::Text, "text/plain")));
        assert_eq!(classify("main.rs"), Some((IngestKind::Text, "text/plain")));
        assert_eq!(classify("archive.zip"), None);
        assert_eq!(size_limit(IngestKind::Video), MAX_VIDEO_BYTES);
        assert!(needs_image_conversion("x.heif"));
        assert!(!needs_image_conversion("x.png"));
    }

    #[test]
    fn text_decoding_falls_back() {
        assert_eq!(decode_text("héllo".as_bytes()), "héllo");
        let utf16: Vec<u8> = [0xFF, 0xFE]
            .into_iter()
            .chain("hi".encode_utf16().flat_map(|u| u.to_le_bytes()))
            .collect();
        assert_eq!(decode_text(&utf16), "hi");
        assert_eq!(decode_text(&[0x63, 0x61, 0x66, 0xE9]), "café");
        assert_eq!(sniff_text(b"plain"), Some("plain".into()));
        assert_eq!(sniff_text(b"a\0b"), None);
    }

    #[test]
    fn ingest_rejects_and_reads_text() {
        assert_eq!(
            ingest(vec![0xFF, 0x00], "blob.zip", None, None).unwrap_err(),
            IngestRejection::Unsupported
        );
        let unknown = ingest(b"notes".to_vec(), "notes.weird", None, None).unwrap();
        assert_eq!(
            (unknown.kind, unknown.mime_type.as_str()),
            (IngestKind::Text, "text/plain")
        );
        let big = vec![b'a'; MAX_TEXT_BYTES + 1];
        assert!(matches!(
            ingest(big, "big.txt", None, None),
            Err(IngestRejection::TooLarge { .. })
        ));
        let csv = ingest(b"a,b\n1,2".to_vec(), "t.csv", None, None).unwrap();
        assert_eq!(
            (csv.kind, csv.text.as_str()),
            (IngestKind::Data, "a,b\n1,2")
        );
        assert!(matches!(
            ingest(b"x".to_vec(), "old.doc", None, None),
            Err(IngestRejection::Unreadable { .. })
        ));
    }

    #[test]
    fn video_description_reports_probe() {
        let probe = VideoProbe {
            duration_secs: Some(12.34),
            width: Some(1920),
            height: Some(1080),
            contact_sheet: None,
        };
        let video = ingest(b"x".to_vec(), "clip.mp4", None, Some(probe)).unwrap();
        assert_eq!(
            video.text,
            "Video: clip.mp4\nDuration: 12.3 s\nResolution: 1920x1080\nNo frames could be decoded on this device."
        );
        assert!(video.images.is_empty());
    }

    #[test]
    fn images_fit_and_unreadable_images_reject() {
        let mut png = Vec::new();
        image::DynamicImage::new_rgb8(40, 40)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let ingested = ingest(png, "a.png", None, None).unwrap();
        assert_eq!(ingested.kind, IngestKind::Image);
        assert_eq!(ingested.images.len(), 1);
        assert_eq!(ingested.bytes, ingested.images[0].bytes);
        assert!(matches!(
            ingest(b"nope".to_vec(), "a.png", None, None),
            Err(IngestRejection::Unreadable { .. })
        ));
    }
}
