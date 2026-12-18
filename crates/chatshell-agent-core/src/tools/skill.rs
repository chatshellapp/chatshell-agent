//! Skill tool for LLM agents.
//!
//! Loads the full instructions for a skill by name. The tool description contains
//! an XML catalog of all available skills so the model can discover them without
//! needing a separate system-prompt section.
//!
//! A skill's instructions come from one of two places: its SKILL.md on disk
//! (desktop, which also has `read` for the skill's other files), or the
//! store's cached instructions with the files manifest (mobile, which has
//! no file system tools: the tool's `file` argument reads one resource file
//! through the host's [`SkillFileReader`]).

use std::sync::Arc;

use rig::tool::Tool;
use serde::Deserialize;
use serde_json::json;

use crate::store::models::Skill;
use crate::store::skill_file::SkillFile;

/// Where a catalog skill's instructions come from.
#[derive(Debug, Clone)]
pub enum SkillLocation {
    /// Absolute path to the SKILL.md file.
    File(String),
    /// Instructions cached in the store and the skill directory's files.
    Stored {
        instructions: String,
        files: Vec<SkillFile>,
    },
}

#[derive(Debug, Clone)]
pub struct SkillCatalogEntry {
    pub name: String,
    pub description: Option<String>,
    pub location: SkillLocation,
}

impl SkillCatalogEntry {
    /// A skill read from its SKILL.md at `path`.
    pub fn on_disk(name: String, description: Option<String>, path: String) -> Self {
        Self {
            name,
            description,
            location: SkillLocation::File(path),
        }
    }

    /// A skill from the store: `None` without instructions on this device.
    pub fn stored(skill: &Skill) -> Option<Self> {
        let instructions = skill
            .cached_instructions
            .as_deref()
            .filter(|text| !text.trim().is_empty())?;
        Some(Self {
            name: skill.name.clone(),
            description: skill.description.clone(),
            location: SkillLocation::Stored {
                instructions: instructions.to_string(),
                files: skill.files_manifest.clone(),
            },
        })
    }
}

/// What reading one stored skill file produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkillFileContent {
    Data(Vec<u8>),
    /// The file is still being fetched (sync).
    Pending,
    /// The file is not on this device.
    Unavailable,
}

/// Reads a stored skill's files (the host's blob store). Called off the
/// async runtime; may block.
pub trait SkillFileReader: Send + Sync {
    fn read(&self, file: &SkillFile) -> SkillFileContent;
}

/// The skills a stored-skill turn offers, and what they need.
#[derive(Debug, Clone, Default)]
pub struct StoredSkillCatalog {
    pub entries: Vec<SkillCatalogEntry>,
    /// Ids of the skills kept, in catalog order.
    pub skill_ids: Vec<String>,
    /// Tool ids the kept skills require, first-seen order.
    pub required_tool_ids: Vec<String>,
    /// Names of skills left out because they need a tool the host lacks.
    pub unsupported: Vec<String>,
}

/// The skills a turn keeps out of the ones it was given, and what they need.
#[derive(Debug, Clone, Default)]
pub struct SkillSelection {
    /// The kept skills, in the order given.
    pub skills: Vec<Skill>,
    /// Tool ids the kept skills require, first-seen order.
    pub required_tool_ids: Vec<String>,
    /// Names of skills left out because they need a tool the host lacks.
    pub unsupported: Vec<String>,
}

/// The catalog rule every host follows, over `skills` (the assistant's,
/// then the conversation's): each id once, offered to the model, `available`
/// on this device (instructions or files present), every required tool in
/// `supported_tool_ids` when given (else listed in `unsupported`), and the
/// first skill of a name kept.
pub fn select_skills(
    skills: &[Skill],
    supported_tool_ids: Option<&[String]>,
    available: impl Fn(&Skill) -> bool,
) -> SkillSelection {
    let mut selection = SkillSelection::default();
    let mut seen_ids = std::collections::HashSet::new();
    let mut seen_names = std::collections::HashSet::new();
    for skill in skills {
        if !seen_ids.insert(skill.id.as_str()) || !skill.offered_to_model() || !available(skill) {
            continue;
        }
        if let Some(supported) = supported_tool_ids
            && !skill
                .required_tool_ids
                .iter()
                .all(|id| supported.contains(id))
        {
            selection.unsupported.push(skill.name.clone());
            continue;
        }
        if !seen_names.insert(skill.name.as_str()) {
            continue;
        }
        for id in &skill.required_tool_ids {
            if !selection.required_tool_ids.contains(id) {
                selection.required_tool_ids.push(id.clone());
            }
        }
        selection.skills.push(skill.clone());
    }
    selection
}

impl StoredSkillCatalog {
    /// [`select_skills`] over stored skills: available when their
    /// instructions are cached on this device.
    pub fn resolve(skills: &[Skill], supported_tool_ids: Option<&[String]>) -> Self {
        let selection = select_skills(skills, supported_tool_ids, |skill| {
            SkillCatalogEntry::stored(skill).is_some()
        });
        Self {
            entries: selection
                .skills
                .iter()
                .filter_map(SkillCatalogEntry::stored)
                .collect(),
            skill_ids: selection.skills.iter().map(|s| s.id.clone()).collect(),
            required_tool_ids: selection.required_tool_ids,
            unsupported: selection.unsupported,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct SkillArgs {
    pub name: String,
    /// A resource file of a stored skill.
    #[serde(default)]
    pub file: Option<String>,
}

#[derive(Debug, thiserror::Error)]
#[error("Skill error: {0}")]
pub struct SkillError(String);

#[derive(Clone)]
pub struct SkillTool {
    skills: Vec<SkillCatalogEntry>,
    files: Option<Arc<dyn SkillFileReader>>,
}

impl std::fmt::Debug for SkillTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SkillTool")
            .field("skills", &self.skills.len())
            .field("files", &self.files.is_some())
            .finish()
    }
}

/// Cap on a resource file returned to the model.
const MAX_FILE_CHARS: usize = 60_000;
/// Cap on the resource files listed with the instructions.
const MAX_RESOURCE_FILES: usize = 20;

impl SkillTool {
    pub fn new(skills: Vec<SkillCatalogEntry>) -> Self {
        Self {
            skills,
            files: None,
        }
    }

    /// Stored skills' resource files are read through `files`, and the
    /// tool takes a `file` argument.
    pub fn with_file_reader(mut self, files: Arc<dyn SkillFileReader>) -> Self {
        self.files = Some(files);
        self
    }

    fn find(&self, name: &str) -> Option<&SkillCatalogEntry> {
        self.skills.iter().find(|e| e.name == name).or_else(|| {
            self.skills
                .iter()
                .find(|e| e.name.eq_ignore_ascii_case(name))
        })
    }

    async fn load_file(&self, path: &str) -> Result<String, SkillError> {
        let path = std::path::Path::new(path);
        if !path.exists() {
            return Err(SkillError(format!(
                "Skill file not found: {}",
                path.display()
            )));
        }
        if !path.is_file() {
            return Err(SkillError(format!(
                "Skill path is not a file: {}",
                path.display()
            )));
        }

        let content = tokio::fs::read_to_string(path)
            .await
            .map_err(|e| SkillError(format!("Failed to read skill file: {}", e)))?;

        let body = strip_frontmatter(&content);
        let skill_dir = path.parent().unwrap_or(path);
        let dir = skill_dir.to_string_lossy().to_string();

        let resource_files = collect_resource_files(skill_dir).await;

        let path_note = if resource_files.is_empty() {
            format!("Skill directory: {}", dir)
        } else {
            let files_xml: String = resource_files
                .iter()
                .map(|f| format!("  <file>{}</file>", f))
                .collect::<Vec<_>>()
                .join("\n");
            format!(
                "Skill directory: {}\nRelative paths in this skill are relative to the skill directory.\n\n<skill_resources>\n{}\n</skill_resources>",
                dir, files_xml
            )
        };
        Ok(format!("{body}\n\n{path_note}"))
    }

    fn stored_instructions(&self, instructions: &str, files: &[SkillFile]) -> String {
        let body = strip_frontmatter(instructions);
        let resources: Vec<&SkillFile> = resources(files).take(MAX_RESOURCE_FILES).collect();
        let note = if resources.is_empty() {
            "This skill has no resource files.".to_string()
        } else {
            let listed = resources
                .iter()
                .map(|f| format!("  <file>{}</file>", escape(&f.path)))
                .collect::<Vec<_>>()
                .join("\n");
            let how = if self.files.is_some() {
                "Read a resource with this tool's `file` argument; relative paths in this skill \
                 are relative to the skill directory. Scripts cannot be run on this device."
            } else {
                "Relative paths in this skill are relative to the skill directory. \
                 Its files cannot be read on this device."
            };
            format!("{how}\n\n<skill_resources>\n{listed}\n</skill_resources>")
        };
        format!("{body}\n\n{note}")
    }

    async fn stored_file(
        &self,
        name: &str,
        requested: &str,
        files: &[SkillFile],
    ) -> Result<Option<String>, SkillError> {
        let normalized = requested.strip_prefix("./").unwrap_or(requested);
        if normalized == "SKILL.md" {
            return Ok(None);
        }
        let Some(file) = files.iter().find(|f| f.path == normalized).cloned() else {
            let listed: Vec<&str> = resources(files).map(|f| f.path.as_str()).collect();
            return Err(SkillError(format!(
                "'{requested}' is not a file of skill {name}. Files: {}",
                if listed.is_empty() {
                    "none".to_string()
                } else {
                    listed.join(", ")
                }
            )));
        };
        let Some(reader) = self.files.clone() else {
            return Err(SkillError(format!(
                "'{requested}' cannot be read on this device. Continue with the skill's instructions."
            )));
        };
        let read = {
            let file = file.clone();
            tokio::task::spawn_blocking(move || reader.read(&file))
                .await
                .unwrap_or(SkillFileContent::Unavailable)
        };
        match read {
            SkillFileContent::Pending => Err(SkillError(format!(
                "'{requested}' is still downloading. Try again in a moment, or continue without it."
            ))),
            SkillFileContent::Unavailable => Err(SkillError(format!(
                "'{requested}' is not available on this device. Continue with the skill's instructions."
            ))),
            SkillFileContent::Data(bytes) => {
                let Ok(text) = String::from_utf8(bytes.clone()) else {
                    return Ok(Some(format!(
                        "'{requested}' is a binary file ({} bytes) and cannot be shown as text.",
                        bytes.len()
                    )));
                };
                let clipped = if text.chars().count() > MAX_FILE_CHARS {
                    let head: String = text.chars().take(MAX_FILE_CHARS).collect();
                    format!("{head}\n\n[Truncated: showing the first {MAX_FILE_CHARS} characters.]")
                } else {
                    text
                };
                Ok(Some(format!(
                    "<skill_file skill=\"{}\" path=\"{}\">\n{clipped}\n</skill_file>",
                    escape(name),
                    escape(&file.path)
                )))
            }
        }
    }
}

/// A stored skill's files other than SKILL.md.
fn resources(files: &[SkillFile]) -> impl Iterator<Item = &SkillFile> {
    files
        .iter()
        .filter(|f| f.path != "SKILL.md" && !f.path.split('/').any(|p| p.starts_with('.')))
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

impl Tool for SkillTool {
    const NAME: &'static str = "skill";

    type Error = SkillError;
    type Args = SkillArgs;
    type Output = String;

    /// The model sees why the call failed (rig shows a generic "the tool
    /// failed" for errors a tool does not map): the text says what to do.
    fn map_error(&self, error: Self::Error) -> rig::tool::ToolExecutionError {
        rig::tool::ToolExecutionError::other(error.to_string())
    }

    fn description(&self) -> String {
        // Catalog budget: discovery needs names plus a one-line gist, not
        // full descriptions or filesystem paths - the tool returns the whole
        // SKILL.md on call. Bounds keep the schema cost flat as the skill
        // library grows.
        const MAX_SKILLS: usize = 40;
        const MAX_DESC_CHARS: usize = 120;

        let mut desc = String::from(
            "Load the full instructions for a skill by name. \
             Use this when a task matches an available skill.",
        );
        if self.files.is_some() {
            desc.push_str(" Pass `file` to read one of the skill's resource files instead.");
        }
        desc.push_str("\n\n<available_skills>\n");
        let total = self.skills.len();
        for entry in self.skills.iter().take(MAX_SKILLS) {
            let d = entry
                .description
                .as_deref()
                .map(str::trim)
                .filter(|d| !d.is_empty())
                .unwrap_or("No description");
            desc.push_str(&format!(
                "  <skill name=\"{}\">{}</skill>\n",
                escape(&entry.name),
                escape(&crate::context_pruning::ellipsize(d, MAX_DESC_CHARS))
            ));
        }
        if total > MAX_SKILLS {
            desc.push_str(&format!("  ...and {} more skills\n", total - MAX_SKILLS));
        }
        desc.push_str("</available_skills>");
        desc
    }

    fn parameters(&self) -> serde_json::Value {
        let mut properties = json!({
            "name": {
                "type": "string",
                "description": "Skill name from the available_skills catalog"
            }
        });
        if self.files.is_some() {
            properties["file"] = json!({
                "type": "string",
                "description": "Optional path of a resource file listed in the skill's skill_resources"
            });
        }
        json!({
            "type": "object",
            "properties": properties,
            "required": ["name"]
        })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        tracing::info!("🔧 [tool-call] skill: name=\"{}\"", args.name);

        let entry = self.find(&args.name).ok_or_else(|| {
            let known: Vec<&str> = self.skills.iter().map(|e| e.name.as_str()).collect();
            SkillError(format!(
                "Unknown skill: {}. Available skills: {}",
                args.name,
                known.join(", ")
            ))
        })?;

        let body = match &entry.location {
            SkillLocation::File(path) => self.load_file(path).await?,
            SkillLocation::Stored {
                instructions,
                files,
            } => {
                let requested = args
                    .file
                    .as_deref()
                    .map(str::trim)
                    .filter(|f| !f.is_empty());
                if let Some(requested) = requested
                    && let Some(file) = self.stored_file(&entry.name, requested, files).await?
                {
                    return Ok(file);
                }
                self.stored_instructions(instructions, files)
            }
        };
        Ok(format!(
            "<skill_content name=\"{}\">\n{}\n</skill_content>",
            escape(&entry.name),
            body
        ))
    }
}

/// Recursively collect all files in the skill directory except SKILL.md, returning
/// paths relative to that directory. Capped at 20 entries to keep output concise.
async fn collect_resource_files(dir: &std::path::Path) -> Vec<String> {
    const MAX_FILES: usize = 20;
    let mut results = Vec::new();
    collect_recursive(dir, dir, &mut results, MAX_FILES);
    results
}

fn collect_recursive(
    base: &std::path::Path,
    current: &std::path::Path,
    out: &mut Vec<String>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    let entries = match std::fs::read_dir(current) {
        Ok(e) => e,
        Err(_) => return,
    };
    let mut sorted: Vec<_> = entries.flatten().collect();
    sorted.sort_by_key(|e| e.file_name());
    for entry in sorted {
        if out.len() >= limit {
            break;
        }
        let path = entry.path();
        let file_name = entry.file_name();
        let name = file_name.to_string_lossy();
        // Skip hidden files/dirs and SKILL.md
        if name.starts_with('.') || name == "SKILL.md" {
            continue;
        }
        if path.is_dir() {
            collect_recursive(base, &path, out, limit);
        } else if path.is_file()
            && let Ok(rel) = path.strip_prefix(base)
        {
            out.push(rel.to_string_lossy().to_string());
        }
    }
}

fn strip_frontmatter(content: &str) -> &str {
    let trimmed = content.trim_start();
    if !trimmed.starts_with("---") {
        return content;
    }
    let after_opening = &trimmed[3..];
    if let Some(end_pos) = after_opening.find("\n---") {
        let body_start = end_pos + 4;
        after_opening[body_start..].trim_start()
    } else {
        content
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str, description: &str) -> SkillCatalogEntry {
        SkillCatalogEntry {
            name: name.to_string(),
            description: if description.is_empty() {
                None
            } else {
                Some(description.to_string())
            },
            location: SkillLocation::File(format!("/skills/{name}/SKILL.md")),
        }
    }

    #[test]
    fn description_budgets_long_skill_descriptions() {
        let long = "Does many detailed things. ".repeat(30);
        let tool = SkillTool::new(vec![entry("big-skill", &long)]);
        let desc = rig::tool::Tool::description(&tool);
        assert!(desc.contains("big-skill"));
        assert!(
            desc.chars().count() < 400,
            "description must stay budgeted: {} chars",
            desc.chars().count()
        );
        assert!(desc.contains('\u{2026}'), "must end with ellipsis: {desc}");
        assert!(!desc.contains("/skills/"), "paths must not ride the schema");
    }

    #[test]
    fn description_caps_entry_count() {
        let skills: Vec<SkillCatalogEntry> =
            (0..50).map(|i| entry(&format!("skill-{i}"), "d")).collect();
        let tool = SkillTool::new(skills);
        let desc = rig::tool::Tool::description(&tool);
        assert!(desc.contains("skill-0"));
        assert!(!desc.contains("skill-45"), "beyond the entry cap");
        assert!(desc.contains("...and 10 more skills"));
    }

    fn skill_dir(name: &str, markdown: &str) -> (tempfile::TempDir, SkillCatalogEntry) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("SKILL.md");
        std::fs::write(&path, markdown).unwrap();
        let entry = SkillCatalogEntry {
            name: name.to_string(),
            description: Some("d".to_string()),
            location: SkillLocation::File(path.to_string_lossy().to_string()),
        };
        (dir, entry)
    }

    async fn call_skill(tool: &SkillTool, name: &str) -> Result<String, SkillError> {
        let mut context = rig::tool::ToolContext::new();
        rig::tool::Tool::call(
            tool,
            &mut context,
            SkillArgs {
                name: name.to_string(),
                file: None,
            },
        )
        .await
    }

    #[tokio::test]
    async fn call_returns_body_without_frontmatter_plus_resource_manifest() {
        let (dir, entry) = skill_dir(
            "pdf",
            "---\nname: pdf\ndescription: d\n---\n\n## PDF steps\nUse the extractor.",
        );
        std::fs::write(dir.path().join("reference.md"), "r").unwrap();
        std::fs::create_dir(dir.path().join("scripts")).unwrap();
        std::fs::write(dir.path().join("scripts").join("run.sh"), "r").unwrap();
        std::fs::write(dir.path().join(".hidden"), "r").unwrap();
        let tool = SkillTool::new(vec![entry]);

        let out = call_skill(&tool, "pdf").await.unwrap();

        assert!(
            out.starts_with("<skill_content name=\"pdf\">"),
            "wrapped output: {out}"
        );
        assert!(out.contains("## PDF steps"), "body present: {out}");
        assert!(
            !out.contains("name: pdf"),
            "frontmatter must be stripped: {out}"
        );
        assert!(
            out.contains("<file>reference.md</file>"),
            "resources: {out}"
        );
        let script = format!("scripts{}run.sh", std::path::MAIN_SEPARATOR);
        assert!(out.contains(&format!("<file>{script}</file>")), "{out}");
        assert!(!out.contains(".hidden"), "hidden files skipped: {out}");
        assert!(!out.contains("<file>SKILL.md</file>"), "{out}");
    }

    #[tokio::test]
    async fn call_without_resources_lists_the_directory_only() {
        let (dir, entry) = skill_dir("bare", "Just instructions.");
        let tool = SkillTool::new(vec![entry]);

        let out = call_skill(&tool, "bare").await.unwrap();

        assert!(out.contains("Just instructions."), "{out}");
        assert!(
            out.contains(&format!(
                "Skill directory: {}",
                dir.path().to_string_lossy()
            )),
            "{out}"
        );
        assert!(!out.contains("<skill_resources>"), "{out}");
    }

    #[tokio::test]
    async fn resource_listing_caps_at_twenty_files() {
        let (dir, entry) = skill_dir("big", "Body.");
        for i in 0..25 {
            std::fs::write(dir.path().join(format!("f{i:02}.txt")), "x").unwrap();
        }
        let tool = SkillTool::new(vec![entry]);

        let out = call_skill(&tool, "big").await.unwrap();

        assert_eq!(out.matches("<file>").count(), 20, "{out}");
        assert!(out.contains("<file>f00.txt</file>"), "{out}");
        assert!(
            !out.contains("f24.txt"),
            "cap keeps the first 20 sorted: {out}"
        );
    }

    #[tokio::test]
    async fn unknown_skill_name_is_rejected() {
        let tool = SkillTool::new(vec![]);

        let error = call_skill(&tool, "nope").await.unwrap_err();

        assert!(
            error.to_string().contains("Unknown skill: nope"),
            "error: {error}"
        );
    }

    #[tokio::test]
    async fn missing_skill_file_is_reported() {
        let dir = tempfile::tempdir().unwrap();
        let entry = SkillCatalogEntry {
            name: "gone".to_string(),
            description: None,
            location: SkillLocation::File(
                dir.path()
                    .join("nope")
                    .join("SKILL.md")
                    .to_string_lossy()
                    .to_string(),
            ),
        };
        let tool = SkillTool::new(vec![entry]);

        let error = call_skill(&tool, "gone").await.unwrap_err();

        assert!(
            error.to_string().contains("Skill file not found"),
            "error: {error}"
        );
    }

    #[tokio::test]
    async fn directory_path_is_rejected_as_a_skill_file() {
        let dir = tempfile::tempdir().unwrap();
        let entry = SkillCatalogEntry {
            name: "dir-skill".to_string(),
            description: None,
            location: SkillLocation::File(dir.path().to_string_lossy().to_string()),
        };
        let tool = SkillTool::new(vec![entry]);

        let error = call_skill(&tool, "dir-skill").await.unwrap_err();

        assert!(
            error.to_string().contains("Skill path is not a file"),
            "error: {error}"
        );
    }

    #[test]
    fn frontmatter_without_closing_fence_is_kept_verbatim() {
        let content = "---\nname: broken\nstill body";
        assert_eq!(strip_frontmatter(content), content);
    }

    #[test]
    fn frontmatter_strip_skips_leading_whitespace() {
        let content = "\n  ---\nname: x\n---\n  Body here.";
        assert_eq!(strip_frontmatter(content), "Body here.");
    }
    fn stored_skill(id: &str, name: &str, instructions: Option<&str>, required: &[&str]) -> Skill {
        Skill {
            id: id.into(),
            name: name.into(),
            description: Some(format!("{name} things")),
            source: "user".into(),
            path: name.into(),
            local_path: None,
            files_manifest: vec![
                SkillFile {
                    path: "SKILL.md".into(),
                    hash: "h0".into(),
                    size: 1,
                    executable: false,
                },
                SkillFile {
                    path: "reference.md".into(),
                    hash: "h1".into(),
                    size: 1,
                    executable: false,
                },
                SkillFile {
                    path: "scripts/run.sh".into(),
                    hash: "h2".into(),
                    size: 1,
                    executable: true,
                },
            ],
            icon: None,
            required_tool_ids: required.iter().map(|s| s.to_string()).collect(),
            allow_model_invocation: true,
            allow_user_invocation: true,
            content_hash: None,
            cached_instructions: instructions.map(str::to_string),
            is_enabled: true,
            created_at: "t".into(),
            updated_at: "t".into(),
        }
    }

    struct Blobs;
    impl SkillFileReader for Blobs {
        fn read(&self, file: &SkillFile) -> SkillFileContent {
            match file.hash.as_str() {
                "h1" => SkillFileContent::Data(b"Reference text.".to_vec()),
                "h2" => SkillFileContent::Pending,
                _ => SkillFileContent::Unavailable,
            }
        }
    }

    async fn call_file(tool: &SkillTool, name: &str, file: &str) -> Result<String, SkillError> {
        let mut context = rig::tool::ToolContext::new();
        rig::tool::Tool::call(
            tool,
            &mut context,
            SkillArgs {
                name: name.to_string(),
                file: Some(file.to_string()),
            },
        )
        .await
    }

    #[test]
    fn stored_catalog_keeps_runnable_skills_once() {
        let skills = vec![
            stored_skill(
                "1",
                "pdf",
                Some("---\nname: pdf\n---\nPDF steps"),
                &["read"],
            ),
            stored_skill("2", "shell", Some("Run it"), &["bash"]),
            stored_skill("3", "empty", Some("  "), &[]),
            stored_skill("1", "pdf", Some("dup id"), &[]),
            stored_skill("4", "pdf", Some("dup name"), &[]),
            {
                let mut off = stored_skill("5", "off", Some("x"), &[]);
                off.allow_model_invocation = false;
                off
            },
        ];
        let catalog = StoredSkillCatalog::resolve(&skills, Some(&["read".to_string()]));
        assert_eq!(catalog.skill_ids, vec!["1".to_string()]);
        assert_eq!(catalog.required_tool_ids, vec!["read".to_string()]);
        assert_eq!(catalog.unsupported, vec!["shell".to_string()]);
    }

    #[tokio::test]
    async fn stored_skill_returns_instructions_and_lists_its_files() {
        let skill = stored_skill("1", "pdf", Some("---\nname: pdf\n---\nPDF steps"), &[]);
        let tool = SkillTool::new(vec![SkillCatalogEntry::stored(&skill).unwrap()])
            .with_file_reader(Arc::new(Blobs));
        let params = rig::tool::Tool::parameters(&tool);
        assert!(params["properties"]["file"].is_object(), "{params}");

        let out = call_skill(&tool, "PDF").await.unwrap();
        assert!(out.starts_with("<skill_content name=\"pdf\">"), "{out}");
        assert!(
            out.contains("PDF steps") && !out.contains("name: pdf"),
            "{out}"
        );
        assert!(out.contains("<file>reference.md</file>"), "{out}");
        assert!(out.contains("<file>scripts/run.sh</file>"), "{out}");
        assert!(!out.contains("<file>SKILL.md</file>"), "{out}");
        assert!(out.contains("`file` argument"), "{out}");
    }

    #[tokio::test]
    async fn stored_skill_files_go_through_the_reader() {
        let skill = stored_skill("1", "pdf", Some("PDF steps"), &[]);
        let tool = SkillTool::new(vec![SkillCatalogEntry::stored(&skill).unwrap()])
            .with_file_reader(Arc::new(Blobs));

        let out = call_file(&tool, "pdf", "./reference.md").await.unwrap();
        assert_eq!(
            out,
            "<skill_file skill=\"pdf\" path=\"reference.md\">\nReference text.\n</skill_file>"
        );
        let pending = call_file(&tool, "pdf", "scripts/run.sh").await.unwrap_err();
        assert!(
            pending.to_string().contains("still downloading"),
            "{pending}"
        );
        let missing = call_file(&tool, "pdf", "nope.md").await.unwrap_err();
        assert!(
            missing
                .to_string()
                .contains("Files: reference.md, scripts/run.sh"),
            "{missing}"
        );
        let skill_md = call_file(&tool, "pdf", "SKILL.md").await.unwrap();
        assert!(skill_md.starts_with("<skill_content"), "{skill_md}");
    }

    #[test]
    fn without_a_reader_the_schema_has_no_file_argument() {
        let skill = stored_skill("1", "pdf", Some("PDF steps"), &[]);
        let tool = SkillTool::new(vec![SkillCatalogEntry::stored(&skill).unwrap()]);
        let params = rig::tool::Tool::parameters(&tool);
        assert!(params["properties"].get("file").is_none(), "{params}");
        assert!(!rig::tool::Tool::description(&tool).contains("`file`"));
    }
}
