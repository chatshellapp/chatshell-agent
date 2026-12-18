//! How a user turn's attachments reach the model.
//!
//! Small text inlines whole, an over-budget file inlines its head with a
//! pointer to the rest, and everything else is listed in an
//! `<attachments>` manifest the model opens with the `read` tool. Earlier
//! turns never re-inline content: they list their files. Every app builds
//! its prompts with these rules; storing files and resolving their
//! `attachment://` references stays with the app.

use crate::context_pruning::ellipsize;

/// Per-attachment inline budget (tokens). Larger attachments are listed in
/// the manifest and read with the read tool when the model needs them.
pub const INLINE_TOKENS: usize = 8_000;
/// Inline budget across one message's file attachments (tokens).
pub const INLINE_TOTAL_TOKENS: usize = 16_000;
/// Head of an over-budget text attachment inlined ahead of its pointer.
const PARTIAL_INLINE_TOKENS: usize = 4_000;
/// A partial head smaller than this is not worth the space: manifest only.
const MIN_PARTIAL_INLINE_TOKENS: usize = 1_000;
/// Data files up to this size inline whole; larger ones are manifest only.
const DATA_FILE_INLINE_TOKENS: usize = 1_000;
/// Characters of a listed attachment shown as a relevance preview.
pub const PREVIEW_CHARS: usize = 500;
/// Lines of a data file shown in its manifest preview (header + rows).
const DATA_FILE_PREVIEW_LINES: usize = 8;
/// Newest historical user messages that keep an attachment manifest.
pub const HISTORY_MANIFEST_MESSAGES: usize = 20;
/// Attachments listed per historical message.
pub const HISTORY_MANIFEST_ATTACHMENTS: usize = 8;
/// A text layer with fewer non-whitespace characters than this is treated
/// as absent: scanned PDFs often carry a page number or stray glyphs.
pub const MIN_TEXT_LAYER_CHARS: usize = 50;

/// Tabular data files: computed over (bash, scripts), not read into
/// context. Never inlined beyond [`DATA_FILE_INLINE_TOKENS`].
const DATA_FILE_EXTENSIONS: &[&str] = &["csv", "tsv"];

/// Manifest note of a video listed without its frames.
pub const VIDEO_NOTE: &str =
    "video: read it to see its metadata and a contact sheet of frames (time selects one frame)";
/// Manifest note of a video whose contact sheet is already attached.
pub const VIDEO_SHOWN_NOTE: &str =
    "video: the contact sheet above shows its frames; read it to see the metadata again";

/// Whether extracted text is a usable text layer.
pub fn has_text_layer(text: &str) -> bool {
    text.chars()
        .filter(|c| !c.is_whitespace())
        .take(MIN_TEXT_LAYER_CHARS)
        .count()
        >= MIN_TEXT_LAYER_CHARS
}

/// Whether `name` is a tabular data file (CSV, TSV).
pub fn is_data_file(name: &str) -> bool {
    std::path::Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| DATA_FILE_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
}

/// Budget estimate for attachment text. CJK characters are roughly one
/// token each; other text is ~4 chars/token.
pub fn estimate_tokens(text: &str) -> usize {
    let mut cjk = 0usize;
    let mut other = 0usize;
    for ch in text.chars() {
        if matches!(
            ch,
            '\u{4E00}'..='\u{9FFF}'
                | '\u{3400}'..='\u{4DBF}'
                | '\u{F900}'..='\u{FAFF}'
                | '\u{3040}'..='\u{30FF}'
                | '\u{AC00}'..='\u{D7AF}'
        ) {
            cjk += 1;
        } else {
            other += 1;
        }
    }
    cjk + other.div_ceil(4)
}

/// An XML attribute value.
pub fn xml_attr(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// One file attachment of the turn being sent, as the plan sees it.
#[derive(Debug, Clone, Copy)]
pub struct PlanFile<'a> {
    pub name: &'a str,
    /// Extracted text.
    pub content: &'a str,
    /// A binary document without usable text (scanned PDF, Office file
    /// whose text could not be read): only the read tool can open it.
    pub opaque: bool,
}

/// How one current-turn attachment is projected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    /// The whole content inline.
    Inline,
    /// The first `lines` lines inline plus a continuation pointer and a
    /// manifest entry.
    Head { lines: usize, total_lines: usize },
    /// Manifest entry only.
    Manifest,
}

/// `(lines, tokens)` of the longest head of `text` that fits `budget`
/// tokens, or `None` when not even the first line fits.
fn head_lines_within(text: &str, budget: usize) -> Option<(usize, usize)> {
    let mut tokens = 0usize;
    let mut lines = 0usize;
    for line in text.lines() {
        let next = tokens.saturating_add(estimate_tokens(line) + 1);
        if next > budget {
            break;
        }
        tokens = next;
        lines += 1;
    }
    (lines > 0).then_some((lines, tokens))
}

/// The projection of each file, in order, sharing one inline budget.
/// Without the read tool everything inlines: a pointer would lead nowhere.
pub fn plan(files: &[PlanFile<'_>], read_available: bool) -> Vec<Projection> {
    if !read_available {
        return vec![Projection::Inline; files.len()];
    }

    let mut plan = Vec::with_capacity(files.len());
    let mut inline_tokens = 0usize;
    for file in files {
        // Binary documents without a text layer have nothing to inline.
        if file.opaque {
            plan.push(Projection::Manifest);
            continue;
        }
        let tokens = estimate_tokens(file.content);
        if is_data_file(file.name) && tokens > DATA_FILE_INLINE_TOKENS {
            // Don't read into context what code should compute over.
            plan.push(Projection::Manifest);
            continue;
        }
        let fits =
            tokens <= INLINE_TOKENS && inline_tokens.saturating_add(tokens) <= INLINE_TOTAL_TOKENS;
        if fits {
            inline_tokens = inline_tokens.saturating_add(tokens);
            plan.push(Projection::Inline);
            continue;
        }
        // Over budget: inline the head when enough room remains, so the
        // model sees the start without a tool round-trip.
        let room = INLINE_TOTAL_TOKENS
            .saturating_sub(inline_tokens)
            .min(PARTIAL_INLINE_TOKENS);
        let head = (room >= MIN_PARTIAL_INLINE_TOKENS)
            .then(|| head_lines_within(file.content, room))
            .flatten();
        match head {
            Some((lines, tokens)) => {
                inline_tokens = inline_tokens.saturating_add(tokens);
                plan.push(Projection::Head {
                    lines,
                    total_lines: file.content.lines().count(),
                });
            }
            None => plan.push(Projection::Manifest),
        }
    }
    plan
}

/// The continuation pointer appended to a partially inlined attachment.
pub fn continuation_note(
    reference: &str,
    is_pdf: bool,
    lines: usize,
    total_lines: usize,
) -> String {
    if is_pdf {
        format!(
            "[Truncated: showing the first {lines} of {total_lines} lines of the extracted \
             text. Read the rest with the read tool on \"{reference}\" (use \"pages\" to \
             select page ranges).]"
        )
    } else {
        format!(
            "[Truncated: showing lines 1-{lines} of {total_lines}. Continue with the read \
             tool: path \"{reference}\", offset={}.]",
            lines + 1
        )
    }
}

/// The inlined head of a [`Projection::Head`] attachment: its first
/// `lines` lines and the continuation pointer.
pub fn head_content(
    content: &str,
    reference: &str,
    is_pdf: bool,
    lines: usize,
    total_lines: usize,
) -> String {
    let head: Vec<&str> = content.lines().take(lines).collect();
    format!(
        "{}\n\n{}",
        head.join("\n"),
        continuation_note(reference, is_pdf, lines, total_lines)
    )
}

/// The relevance preview of a listed attachment: a data file's header and
/// first rows, else the start of its text on one line.
pub fn manifest_preview(name: &str, content: &str) -> String {
    if is_data_file(name) {
        let limit = PREVIEW_CHARS * 2;
        let mut out = String::new();
        for line in content.lines().take(DATA_FILE_PREVIEW_LINES) {
            if out.chars().count() + line.chars().count() > limit {
                break;
            }
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(line);
        }
        out
    } else {
        ellipsize(content, PREVIEW_CHARS)
    }
}

/// Manifest note of a scanned PDF; `attached_pages` page images already
/// travel with the message.
pub fn scanned_pdf_note(attached_pages: usize) -> String {
    if attached_pages == 0 {
        "no text layer (scanned): read it with pages (e.g. pages=\"1-3\") to see the page images"
            .to_string()
    } else {
        format!(
            "no text layer (scanned): the first {attached_pages} page images are attached; \
             read it with pages (e.g. pages=\"{}-{}\") for more",
            attached_pages + 1,
            attached_pages + 3
        )
    }
}

/// What a model gets in place of a binary document it cannot open because
/// the read tool is unavailable.
pub fn unreadable_document_note(name: &str, mime_type: &str) -> String {
    format!(
        "[Binary document \"{name}\" ({mime_type}) \u{2014} the read tool is not \
         available in this conversation, so its contents cannot \
         be shown. Enable the read tool to inspect it.]"
    )
}

/// One attachment listed in the manifest.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ManifestEntry {
    pub name: String,
    pub mime_type: String,
    pub size: u64,
    /// The `attachment://` reference the read tool opens.
    pub path: String,
    pub preview: Option<String>,
    /// How to read it, when the generic note is not enough.
    pub note: Option<String>,
    /// A copy bash can open (desktop data files, when bash is enabled).
    pub bash_path: Option<String>,
}

/// The `<attachments>` manifest, or an empty string without entries.
pub fn render_manifest(entries: &[ManifestEntry]) -> String {
    if entries.is_empty() {
        return String::new();
    }
    let bash = if entries.iter().any(|e| e.bash_path.is_some()) {
        " Other tools such as bash cannot open these paths; where an attachment has a \
         bash_path, that copy can be processed with bash (for example python or awk for \
         data files)."
    } else {
        " Other tools cannot open these paths."
    };
    let mut out = format!(
        "<attachments note=\"Attachments are stored by the app. Pass an attachment's path \
         (attachment://...) to the read tool to inspect it (offset/limit for text; pages for \
         PDF; sheet/range for spreadsheets; question for images).{bash}\">\n"
    );
    for entry in entries {
        out.push_str(&format!(
            "<attachment name=\"{}\" mime=\"{}\" size=\"{}\" path=\"{}\"",
            xml_attr(&entry.name),
            xml_attr(&entry.mime_type),
            entry.size,
            xml_attr(&entry.path),
        ));
        if let Some(note) = &entry.note {
            out.push_str(&format!(" note=\"{}\"", xml_attr(note)));
        }
        if let Some(bash_path) = &entry.bash_path {
            out.push_str(&format!(" bash_path=\"{}\"", xml_attr(bash_path)));
        }
        if let Some(preview) = &entry.preview {
            out.push_str(&format!(" preview=\"{}\"", xml_attr(preview)));
        }
        out.push_str(" />\n");
    }
    out.push_str("</attachments>");
    out
}

/// The manifest of an earlier turn's files (at most
/// [`HISTORY_MANIFEST_ATTACHMENTS`]), or `None` without files.
pub fn history_manifest(entries: &[ManifestEntry]) -> Option<String> {
    let listed: Vec<ManifestEntry> = entries
        .iter()
        .take(HISTORY_MANIFEST_ATTACHMENTS)
        .cloned()
        .collect();
    (!listed.is_empty()).then(|| render_manifest(&listed))
}

/// An inlined attachment as the model reads it.
pub fn document_block(name: &str, content: &str) -> String {
    format!(
        "<document>\n<filename>{name}</filename>\n<content>\n{content}\n</content>\n</document>"
    )
}

/// What a text-only model gets in place of a turn's image pixels: each
/// image's `(name, attachment reference)`.
pub fn image_annotation(images: &[(String, String)], tools_available: bool) -> String {
    if images.is_empty() {
        return String::new();
    }
    let note = if tools_available {
        "This model cannot view image pixels directly. Each attached image is preserved at its path; use the read tool on a path (optionally with the question argument to inspect it via the vision model)."
    } else {
        "This model cannot view image pixels directly. The attached images are preserved as files at the listed paths but cannot be inspected in this conversation."
    };
    let mut out = format!("<image_attachments note=\"{note}\">\n");
    for (name, path) in images {
        out.push_str(&format!(
            "<image name=\"{}\" path=\"{}\" />\n",
            xml_attr(name),
            xml_attr(path)
        ));
    }
    out.push_str("</image_attachments>");
    out
}

/// One attachment of the turn being sent, for [`project_files`] (the
/// projection of hosts that send documents as separate file parts).
#[derive(Debug, Clone, Copy)]
pub struct ProjectFile<'a> {
    pub name: &'a str,
    pub mime_type: &'a str,
    /// Extracted text (empty for containers without one).
    pub content: &'a str,
    /// Length of the original bytes, for binary documents.
    pub byte_len: Option<usize>,
    /// A binary document without a usable text layer.
    pub opaque: bool,
    /// `attachment://` reference of the stored copy, when it was stored.
    pub reference: Option<&'a str>,
    /// Attachments-relative storage path of the stored copy.
    pub storage_path: Option<&'a str>,
}

/// What [`project_files`] sends for one file as a document part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InlineFile {
    /// The file as attached (by index).
    Keep(usize),
    /// Text that replaces the file's content (a head preview, or a note
    /// that the document cannot be read).
    Text {
        index: usize,
        content: String,
        mime_type: String,
    },
}

/// A manifest entry with where the host stored the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProjectedEntry {
    pub entry: ManifestEntry,
    /// Attachments-relative storage path (not rendered).
    pub storage_path: String,
}

impl std::ops::Deref for ProjectedEntry {
    type Target = ManifestEntry;

    fn deref(&self) -> &ManifestEntry {
        &self.entry
    }
}

/// Split the turn's files into document parts and manifest entries.
/// Files go to the manifest when the plan says so and they were stored;
/// otherwise they inline (an unreadable binary as a note instead of
/// vanishing from the prompt).
pub fn project_files(
    files: &[ProjectFile<'_>],
    read_available: bool,
) -> (Vec<InlineFile>, Vec<ProjectedEntry>) {
    let plan_files: Vec<PlanFile<'_>> = files
        .iter()
        .map(|f| PlanFile {
            name: f.name,
            content: f.content,
            opaque: f.opaque,
        })
        .collect();
    let plans = plan(&plan_files, read_available);
    let mut inline = Vec::new();
    let mut manifest = Vec::new();
    for (index, file) in files.iter().enumerate() {
        let is_pdf = file.mime_type.eq_ignore_ascii_case("application/pdf");
        let is_video = file.mime_type.to_ascii_lowercase().starts_with("video/");
        if plans[index] != Projection::Inline
            && let Some(path) = file.reference
        {
            let preview = match plans[index] {
                Projection::Head { lines, total_lines } => {
                    inline.push(InlineFile::Text {
                        index,
                        content: head_content(file.content, path, is_pdf, lines, total_lines),
                        mime_type: file.mime_type.to_string(),
                    });
                    None
                }
                _ if file.opaque => None,
                _ => Some(manifest_preview(file.name, file.content)),
            };
            manifest.push(ProjectedEntry {
                entry: ManifestEntry {
                    name: file.name.to_string(),
                    mime_type: file.mime_type.to_string(),
                    size: file.byte_len.unwrap_or(file.content.len()) as u64,
                    path: path.to_string(),
                    preview,
                    bash_path: None,
                    note: if is_pdf && file.opaque {
                        Some(scanned_pdf_note(0))
                    } else if is_video {
                        Some(VIDEO_NOTE.to_string())
                    } else {
                        None
                    },
                },
                storage_path: file.storage_path.unwrap_or_default().to_string(),
            });
            continue;
        }
        if file.opaque {
            inline.push(InlineFile::Text {
                index,
                content: unreadable_document_note(file.name, file.mime_type),
                mime_type: "text/plain".to_string(),
            });
            continue;
        }
        inline.push(InlineFile::Keep(index));
    }
    (inline, manifest)
}

/// Where data-file attachments are copied so bash can compute over them:
/// the attachments store itself is a private read root.
#[derive(Debug, Clone, Copy)]
pub struct BashCopies<'a> {
    pub attachments_dir: &'a std::path::Path,
    pub target_dir: &'a std::path::Path,
}

impl BashCopies<'_> {
    /// Copy `storage_path` (named `name`) into the target directory, once
    /// (an existing copy of the same size is kept).
    pub fn copy(&self, storage_path: &str, name: &str) -> Option<String> {
        let source = self.attachments_dir.join(storage_path);
        let stem = std::path::Path::new(storage_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("file");
        let prefix: String = stem.chars().take(8).collect();
        let safe_name: String = name
            .chars()
            .map(|c| {
                if c == '/' || c == '\\' || c.is_control() {
                    '_'
                } else {
                    c
                }
            })
            .collect();
        let target = self.target_dir.join(format!("{prefix}-{safe_name}"));
        let current = std::fs::metadata(&target).ok().map(|m| m.len());
        let wanted = std::fs::metadata(&source).ok()?.len();
        if current != Some(wanted) {
            std::fs::create_dir_all(self.target_dir).ok()?;
            if let Err(e) = std::fs::copy(&source, &target) {
                tracing::warn!("Could not copy attachment {name} for bash: {e}");
                return None;
            }
        }
        Some(target.to_string_lossy().into_owned())
    }

    /// Give every data-file entry a copy bash can open.
    pub fn apply(&self, entries: &mut [ProjectedEntry]) {
        for entry in entries.iter_mut().filter(|e| is_data_file(&e.entry.name)) {
            entry.entry.bash_path = self.copy(&entry.storage_path, &entry.entry.name);
        }
    }
}

/// What kind of file a [`TurnFile`] is, as far as projection cares.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnFileKind {
    /// Text, extracted documents, data files.
    Text,
    /// A PDF with a text layer.
    Pdf,
    /// A PDF without a text layer; its first page images may travel with
    /// the message.
    ScannedPdf,
    /// An image: its pixels travel with the message, nothing is inlined.
    Image,
    /// A video: its metadata inlines, its contact sheet travels as an image.
    Video,
}

/// One attachment of the turn being sent, for [`project_turn`].
#[derive(Debug, Clone, Copy)]
pub struct TurnFile<'a> {
    pub name: &'a str,
    pub mime_type: &'a str,
    pub size: u64,
    /// `attachment://...` reference of the stored copy.
    pub reference: &'a str,
    /// Extracted text (video metadata for videos).
    pub content: &'a str,
    pub kind: TurnFileKind,
    /// Page images of a scanned PDF already attached to the message.
    pub attached_images: usize,
}

/// The text appended to the user message for the turn's attachments:
/// `<document>` blocks, then the `<attachments>` manifest. Images add
/// nothing; their pixels (or annotation) travel separately.
pub fn project_turn(files: &[TurnFile<'_>], read_available: bool) -> String {
    let projected: Vec<&TurnFile<'_>> = files
        .iter()
        .filter(|f| !matches!(f.kind, TurnFileKind::Image | TurnFileKind::Video))
        .collect();
    let plan_files: Vec<PlanFile<'_>> = projected
        .iter()
        .map(|f| PlanFile {
            name: f.name,
            content: f.content,
            opaque: f.kind == TurnFileKind::ScannedPdf,
        })
        .collect();
    let mut plans = plan(&plan_files, read_available).into_iter();

    let mut documents = Vec::new();
    let mut manifest = Vec::new();
    for file in files {
        let entry = || ManifestEntry {
            name: file.name.to_string(),
            mime_type: file.mime_type.to_string(),
            size: file.size,
            path: file.reference.to_string(),
            ..Default::default()
        };
        match file.kind {
            TurnFileKind::Image => continue,
            TurnFileKind::Video => {
                documents.push(document_block(file.name, file.content));
                manifest.push(ManifestEntry {
                    note: Some(VIDEO_SHOWN_NOTE.to_string()),
                    ..entry()
                });
                continue;
            }
            _ => {}
        }
        let is_pdf = matches!(file.kind, TurnFileKind::Pdf | TurnFileKind::ScannedPdf);
        match plans.next().unwrap_or(Projection::Manifest) {
            Projection::Inline if file.kind == TurnFileKind::ScannedPdf => {
                documents.push(unreadable_document_note(file.name, file.mime_type));
            }
            Projection::Inline => documents.push(document_block(file.name, file.content)),
            Projection::Head { lines, total_lines } => {
                documents.push(document_block(
                    file.name,
                    &head_content(file.content, file.reference, is_pdf, lines, total_lines),
                ));
                manifest.push(entry());
            }
            Projection::Manifest if file.kind == TurnFileKind::ScannedPdf => {
                manifest.push(ManifestEntry {
                    note: Some(scanned_pdf_note(file.attached_images)),
                    ..entry()
                });
            }
            Projection::Manifest => manifest.push(ManifestEntry {
                preview: Some(manifest_preview(file.name, file.content)),
                ..entry()
            }),
        }
    }

    let mut text = documents.join("\n\n");
    let rendered = render_manifest(&manifest);
    if !rendered.is_empty() {
        if !text.is_empty() {
            text.push_str("\n\n");
        }
        text.push_str(&rendered);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn project_files_manifests_stored_large_files_and_notes_unreadable_ones() {
        let big = "line\n".repeat(20_000);
        let files = [
            ProjectFile {
                name: "small.txt",
                mime_type: "text/plain",
                content: "hello",
                byte_len: None,
                opaque: false,
                reference: Some("attachment://a.txt"),
                storage_path: Some("files/a.txt"),
            },
            ProjectFile {
                name: "big.csv",
                mime_type: "text/csv",
                content: &big,
                byte_len: None,
                opaque: false,
                reference: Some("attachment://b.csv"),
                storage_path: Some("files/b.csv"),
            },
            ProjectFile {
                name: "scan.docx",
                mime_type: "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                content: "",
                byte_len: Some(10),
                opaque: true,
                reference: None,
                storage_path: None,
            },
        ];
        let (inline, manifest) = project_files(&files, true);
        assert_eq!(inline[0], InlineFile::Keep(0));
        assert!(
            matches!(&inline[inline.len() - 1], InlineFile::Text { index: 2, mime_type, .. } if mime_type == "text/plain")
        );
        assert_eq!(manifest.len(), 1);
        assert_eq!(manifest[0].path, "attachment://b.csv");
        assert_eq!(manifest[0].storage_path, "files/b.csv");

        // Without the read tool everything readable inlines.
        let (inline, manifest) = project_files(&files[..2], false);
        assert_eq!(inline, vec![InlineFile::Keep(0), InlineFile::Keep(1)]);
        assert!(manifest.is_empty());
    }

    fn file<'a>(name: &'a str, content: &'a str) -> PlanFile<'a> {
        PlanFile {
            name,
            content,
            opaque: false,
        }
    }

    #[test]
    fn estimates_cjk_per_character_and_latin_per_four() {
        assert_eq!(estimate_tokens("abcd"), 1);
        assert_eq!(estimate_tokens("abcde"), 2);
        assert_eq!(estimate_tokens("\u{4E2D}\u{6587}"), 2);
        assert_eq!(estimate_tokens(""), 0);
    }

    #[test]
    fn text_layers_need_fifty_visible_characters() {
        assert!(!has_text_layer("  12 \n"));
        assert!(has_text_layer(&"x ".repeat(50)));
        assert!(is_data_file("a.CSV") && is_data_file("b.tsv") && !is_data_file("c.txt"));
    }

    #[test]
    fn plan_inlines_small_files_and_heads_or_lists_the_rest() {
        let small = "hello";
        let big = "line of text that goes on\n".repeat(4_000); // ~28k tokens
        let opaque = PlanFile {
            name: "scan.pdf",
            content: "",
            opaque: true,
        };
        let plan = plan(&[file("a.txt", small), file("b.txt", &big), opaque], true);
        assert_eq!(plan[0], Projection::Inline);
        match plan[1] {
            Projection::Head { lines, total_lines } => {
                assert!(lines > 0 && lines < total_lines);
                assert_eq!(total_lines, 4_000);
            }
            other => panic!("expected a head, got {other:?}"),
        }
        assert_eq!(plan[2], Projection::Manifest);
    }

    #[test]
    fn plan_shares_one_budget_and_lists_big_data_files() {
        let medium = "word ".repeat(5_600); // 7k tokens, one line
        let plan_out = plan(
            &[
                file("1.txt", &medium),
                file("2.txt", &medium),
                file("3.txt", &medium),
            ],
            true,
        );
        // Two fit the 16k total; the third's single line cannot head.
        assert_eq!(
            plan_out,
            vec![Projection::Inline, Projection::Inline, Projection::Manifest]
        );
        let data = "a,b\n".repeat(2_000);
        assert_eq!(
            plan(&[file("d.csv", &data)], true),
            vec![Projection::Manifest]
        );
        assert_eq!(
            plan(&[file("d.csv", &data)], false),
            vec![Projection::Inline]
        );
    }

    #[test]
    fn head_content_points_at_the_rest() {
        let text = "one\ntwo\nthree";
        assert_eq!(
            head_content(text, "attachment://a.txt", false, 2, 3),
            "one\ntwo\n\n[Truncated: showing lines 1-2 of 3. Continue with the read tool: path \"attachment://a.txt\", offset=3.]"
        );
        assert!(continuation_note("attachment://b.pdf", true, 2, 9).contains("use \"pages\""));
    }

    #[test]
    fn previews_and_notes() {
        let csv = (0..20)
            .map(|i| format!("{i},x"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(manifest_preview("d.csv", &csv).lines().count(), 8);
        let long = "word ".repeat(200);
        let preview = manifest_preview("a.txt", &long);
        assert_eq!(preview.chars().count(), PREVIEW_CHARS);
        assert!(preview.ends_with('\u{2026}'));
        assert!(scanned_pdf_note(0).contains("pages=\"1-3\""));
        assert!(
            scanned_pdf_note(5).contains("first 5 page images")
                && scanned_pdf_note(5).contains("6-8")
        );
    }

    #[test]
    fn manifest_renders_escaped_entries() {
        assert!(render_manifest(&[]).is_empty());
        let entry = ManifestEntry {
            name: "a \"b\".txt".into(),
            mime_type: "text/plain".into(),
            size: 12,
            path: "attachment://a.txt".into(),
            preview: Some("x<y".into()),
            note: None,
            bash_path: None,
        };
        let out = render_manifest(std::slice::from_ref(&entry));
        assert!(out.contains("name=\"a &quot;b&quot;.txt\" mime=\"text/plain\" size=\"12\" path=\"attachment://a.txt\" preview=\"x&lt;y\" />"));
        assert!(out.contains("Other tools cannot open these paths."));
        let with_bash = render_manifest(&[ManifestEntry {
            bash_path: Some("/tmp/a.csv".into()),
            ..entry.clone()
        }]);
        assert!(with_bash.contains("bash_path=\"/tmp/a.csv\""));
        assert!(with_bash.contains("processed with bash"));
        let many = vec![entry; 12];
        assert_eq!(
            history_manifest(&many)
                .unwrap()
                .matches("<attachment ")
                .count(),
            HISTORY_MANIFEST_ATTACHMENTS
        );
        assert_eq!(history_manifest(&[]), None);
    }

    #[test]
    fn documents_and_image_annotations() {
        assert_eq!(
            document_block("a.txt", "hi"),
            "<document>\n<filename>a.txt</filename>\n<content>\nhi\n</content>\n</document>"
        );
        assert_eq!(image_annotation(&[], true), "");
        let out = image_annotation(&[("p&q.png".into(), "attachment://p.png".into())], false);
        assert!(out.contains("<image name=\"p&amp;q.png\" path=\"attachment://p.png\" />"));
        assert!(out.contains("cannot be inspected in this conversation"));
    }

    #[test]
    fn project_turn_mixes_inline_head_manifest_and_media() {
        let big = "line of text here\n".repeat(6_000);
        let csv = "a,b\n".repeat(2_000);
        let files = [
            TurnFile {
                name: "notes.txt",
                mime_type: "text/plain",
                size: 5,
                reference: "attachment://notes.txt",
                content: "hello",
                kind: TurnFileKind::Text,
                attached_images: 0,
            },
            TurnFile {
                name: "pic.png",
                mime_type: "image/png",
                size: 9,
                reference: "attachment://pic.png",
                content: "",
                kind: TurnFileKind::Image,
                attached_images: 0,
            },
            TurnFile {
                name: "big.md",
                mime_type: "text/markdown",
                size: 1,
                reference: "attachment://big.md",
                content: &big,
                kind: TurnFileKind::Text,
                attached_images: 0,
            },
            TurnFile {
                name: "t.csv",
                mime_type: "text/csv",
                size: 2,
                reference: "attachment://t.csv",
                content: &csv,
                kind: TurnFileKind::Text,
                attached_images: 0,
            },
            TurnFile {
                name: "scan.pdf",
                mime_type: "application/pdf",
                size: 3,
                reference: "attachment://scan.pdf",
                content: "",
                kind: TurnFileKind::ScannedPdf,
                attached_images: 2,
            },
            TurnFile {
                name: "clip.mp4",
                mime_type: "video/mp4",
                size: 4,
                reference: "attachment://clip.mp4",
                content: "duration: 3s",
                kind: TurnFileKind::Video,
                attached_images: 0,
            },
        ];
        let text = project_turn(&files, true);
        assert!(text.contains("<filename>notes.txt</filename>\n<content>\nhello\n</content>"));
        assert!(!text.contains("pic.png"));
        assert!(text.contains("Continue with the read tool: path \"attachment://big.md\""));
        assert!(text.contains("name=\"t.csv\"") && text.contains("preview=\"a,b\na,b"));
        assert!(text.contains("the first 2 page images are attached"));
        assert!(text.contains("<filename>clip.mp4</filename>"));
        assert!(text.contains(VIDEO_SHOWN_NOTE));
        assert!(text.find("</document>").unwrap() < text.find("<attachments").unwrap());
    }

    #[test]
    fn project_turn_without_read_inlines_and_flags_scans() {
        let files = [TurnFile {
            name: "scan.pdf",
            mime_type: "application/pdf",
            size: 3,
            reference: "attachment://scan.pdf",
            content: "",
            kind: TurnFileKind::ScannedPdf,
            attached_images: 0,
        }];
        let text = project_turn(&files, false);
        assert!(text.starts_with("[Binary document \"scan.pdf\""));
        assert!(!text.contains("<attachments"));
    }
}
