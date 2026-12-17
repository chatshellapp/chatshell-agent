//! SKILL.md documents for the mobile skill library.
//!
//! The parser, renderer, template, folder-name rule, and manifest hash are
//! the core's ([`core::skill_document`]), the ones desktop's scanner uses;
//! this is their FFI surface.

use chatshell_agent_core as core;
use core::skill_document;
use core::store::skill_file::SkillFile;

/// The skill row fields a SKILL.md yields.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SkillDocumentFields {
    pub name: String,
    pub description: Option<String>,
    pub icon: Option<String>,
    pub required_tool_ids: Vec<String>,
    pub allow_model_invocation: bool,
    pub allow_user_invocation: bool,
    pub instructions: String,
}

impl From<skill_document::SkillDocument> for SkillDocumentFields {
    fn from(d: skill_document::SkillDocument) -> Self {
        Self {
            name: d.name,
            description: d.description,
            icon: d.icon,
            required_tool_ids: d.required_tool_ids,
            allow_model_invocation: d.allow_model_invocation,
            allow_user_invocation: d.allow_user_invocation,
            instructions: d.instructions,
        }
    }
}

impl From<SkillDocumentFields> for skill_document::SkillDocument {
    fn from(d: SkillDocumentFields) -> Self {
        Self {
            name: d.name,
            description: d.description,
            icon: d.icon,
            required_tool_ids: d.required_tool_ids,
            allow_model_invocation: d.allow_model_invocation,
            allow_user_invocation: d.allow_user_invocation,
            instructions: d.instructions,
        }
    }
}

/// The frontmatter of a SKILL.md, field by field as written (absent fields
/// are `None`), plus the body after it.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SkillFrontmatter {
    pub id: Option<String>,
    pub name: Option<String>,
    pub description: Option<String>,
    pub icon: Option<String>,
    pub required_tools: Option<Vec<String>>,
    pub disable_model_invocation: Option<bool>,
    pub disable_user_invocation: Option<bool>,
    pub body: String,
}

/// One entry of a skill's file manifest.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SkillManifestEntry {
    /// Path relative to the skill directory, `/`-separated.
    pub path: String,
    /// BLAKE3 hex digest of the file bytes.
    pub hash: String,
    pub size: u64,
    pub executable: bool,
}

impl From<SkillManifestEntry> for SkillFile {
    fn from(e: SkillManifestEntry) -> Self {
        Self {
            path: e.path,
            hash: e.hash,
            size: e.size,
            executable: e.executable,
        }
    }
}

impl From<SkillFile> for SkillManifestEntry {
    fn from(f: SkillFile) -> Self {
        Self {
            path: f.path,
            hash: f.hash,
            size: f.size,
            executable: f.executable,
        }
    }
}

/// The file name that holds a skill's frontmatter and instructions.
#[uniffi::export]
pub fn skill_document_file_name() -> String {
    skill_document::FILE_NAME.to_string()
}

/// Parses a SKILL.md stored in directory `folder`; the name falls back to
/// the folder name.
#[uniffi::export]
pub fn parse_skill_document(content: String, folder: String) -> SkillDocumentFields {
    skill_document::parse(&content, &folder).into()
}

/// Parses only the frontmatter of a SKILL.md, keeping absent fields absent.
#[uniffi::export]
pub fn parse_skill_frontmatter(content: String) -> SkillFrontmatter {
    let (fm, body) = skill_document::parse_frontmatter(&content);
    SkillFrontmatter {
        id: fm.id,
        name: fm.name,
        description: fm.description,
        icon: fm.icon,
        required_tools: fm.required_tools,
        disable_model_invocation: fm.disable_model_invocation,
        disable_user_invocation: fm.disable_user_invocation,
        body,
    }
}

/// The full SKILL.md for a skill's fields; it parses back unchanged.
#[uniffi::export]
pub fn render_skill_document(skill: SkillDocumentFields) -> String {
    skill_document::render(&skill.into())
}

/// The SKILL.md a new skill named `name` starts from.
#[uniffi::export]
pub fn skill_document_template(name: String) -> String {
    skill_document::template(&name)
}

/// Whether `name` may name a new skill's folder.
#[uniffi::export]
pub fn is_valid_skill_folder_name(name: String) -> bool {
    skill_document::is_valid_folder_name(&name)
}

/// The manifest in its canonical order (paths compared bytewise).
#[uniffi::export]
pub fn sort_skill_manifest(files: Vec<SkillManifestEntry>) -> Vec<SkillManifestEntry> {
    let mut files: Vec<SkillFile> = files.into_iter().map(Into::into).collect();
    skill_document::sort_manifest(&mut files);
    files.into_iter().map(Into::into).collect()
}

/// The skill's content hash over its whole manifest, in the given order.
#[uniffi::export]
pub fn skill_manifest_hash(files: Vec<SkillManifestEntry>) -> String {
    let files: Vec<SkillFile> = files.into_iter().map(Into::into).collect();
    skill_document::manifest_hash(&files)
}
