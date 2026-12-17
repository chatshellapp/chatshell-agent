//! How a turn's attachments reach the model: the core's
//! [`core::attachment_projection`] (desktop `message_builder.rs`) exposed
//! to the mobile hosts.

use chatshell_agent_core as core;
use core::attachment_projection as ap;

/// What kind of file a [`ProjectionFile`] is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum ProjectionFileKind {
    Text,
    Pdf,
    ScannedPdf,
    Image,
    Video,
}

impl From<ProjectionFileKind> for ap::TurnFileKind {
    fn from(kind: ProjectionFileKind) -> Self {
        match kind {
            ProjectionFileKind::Text => Self::Text,
            ProjectionFileKind::Pdf => Self::Pdf,
            ProjectionFileKind::ScannedPdf => Self::ScannedPdf,
            ProjectionFileKind::Image => Self::Image,
            ProjectionFileKind::Video => Self::Video,
        }
    }
}

/// One attachment of the turn being sent.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ProjectionFile {
    pub name: String,
    pub mime_type: String,
    pub size: u64,
    /// `attachment://...` reference of the stored copy.
    pub reference: String,
    /// Extracted text (video metadata for videos).
    pub content: String,
    pub kind: ProjectionFileKind,
    /// Page images of a scanned PDF already attached to the message.
    pub attached_images: u32,
}

/// An attachment of an earlier turn.
#[derive(Debug, Clone, uniffi::Record)]
pub struct HistoryAttachment {
    pub name: String,
    pub mime_type: String,
    pub size: u64,
    pub reference: String,
}

/// An image a text-only model cannot see.
#[derive(Debug, Clone, uniffi::Record)]
pub struct ImageReference {
    pub name: String,
    pub reference: String,
}

/// Projection budgets the hosts read.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AttachmentProjectionConstants {
    pub inline_tokens: u32,
    pub inline_total_tokens: u32,
    pub history_manifest_messages: u32,
    pub history_manifest_attachments: u32,
}

#[uniffi::export]
pub fn attachment_projection_constants() -> AttachmentProjectionConstants {
    AttachmentProjectionConstants {
        inline_tokens: ap::INLINE_TOKENS as u32,
        inline_total_tokens: ap::INLINE_TOTAL_TOKENS as u32,
        history_manifest_messages: ap::HISTORY_MANIFEST_MESSAGES as u32,
        history_manifest_attachments: ap::HISTORY_MANIFEST_ATTACHMENTS as u32,
    }
}

/// The text appended to the user message for the turn's attachments:
/// `<document>` blocks, then the `<attachments>` manifest.
#[uniffi::export]
pub fn project_attachments(files: Vec<ProjectionFile>, read_available: bool) -> String {
    let turn: Vec<ap::TurnFile<'_>> = files
        .iter()
        .map(|f| ap::TurnFile {
            name: &f.name,
            mime_type: &f.mime_type,
            size: f.size,
            reference: &f.reference,
            content: &f.content,
            kind: f.kind.into(),
            attached_images: f.attached_images as usize,
        })
        .collect();
    ap::project_turn(&turn, read_available)
}

/// The manifest of an earlier turn's files, or `None` without files.
#[uniffi::export]
pub fn history_attachment_manifest(entries: Vec<HistoryAttachment>) -> Option<String> {
    let entries: Vec<ap::ManifestEntry> = entries
        .into_iter()
        .map(|e| ap::ManifestEntry {
            name: e.name,
            mime_type: e.mime_type,
            size: e.size,
            path: e.reference,
            ..Default::default()
        })
        .collect();
    ap::history_manifest(&entries)
}

/// What a text-only model gets in place of a turn's image pixels.
#[uniffi::export]
pub fn image_attachment_annotation(images: Vec<ImageReference>, tools_available: bool) -> String {
    let images: Vec<(String, String)> = images.into_iter().map(|i| (i.name, i.reference)).collect();
    ap::image_annotation(&images, tools_available)
}

/// Budget estimate for attachment text (CJK ~1 token/char, else ~4 chars/token).
#[uniffi::export]
pub fn estimate_attachment_tokens(text: String) -> u32 {
    ap::estimate_tokens(&text) as u32
}
