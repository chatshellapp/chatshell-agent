//! Skills for mobile turns: the host resolves a conversation's catalog
//! here (to switch on the tools its skills need), and core offers the
//! skills through its `skill` tool, reading instructions from the store
//! and resource files through the host's [`SkillFiles`].

use std::sync::Arc;

use chatshell_agent_core::conversation::skills::TurnSkills;
use chatshell_agent_core::store::Database;
use chatshell_agent_core::store::skill_file::SkillFile;
use chatshell_agent_core::tools::{SkillFileContent, SkillFileReader};

use crate::store::ChatShellStore;

/// The builtin tools the mobile apps run, by desktop tool id
/// (`builtin-web-search`) to model-facing name (`web_search`).
#[uniffi::export]
pub fn mobile_builtin_tool_names() -> std::collections::HashMap<String, String> {
    chatshell_agent_core::store::tools::MOBILE_TOOLS
        .iter()
        .map(|(id, name)| (id.to_string(), name.to_string()))
        .collect()
}

/// The MCP server ids among a conversation's enabled tool ids, in order: the
/// stored list also holds builtin tool ids (`builtin-*`), which a server
/// picker or badge must not count.
#[uniffi::export]
pub fn mcp_server_ids_of(enabled_tool_ids: Vec<String>) -> Vec<String> {
    chatshell_agent_core::store::tools::mcp_server_ids(&enabled_tool_ids)
}

/// Every tool a skill requires runs on the mobile apps.
#[uniffi::export]
pub fn skill_runs_on_mobile(required_tool_ids: Vec<String>) -> bool {
    chatshell_agent_core::store::tools::skill_runs_on_mobile(&required_tool_ids)
}

/// One file of a skill directory (the manifest entry).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SkillFileRef {
    /// Path relative to the skill directory, `/`-separated.
    pub path: String,
    /// BLAKE3 hex digest of the bytes (the blob name).
    pub hash: String,
    pub size: u64,
}

/// What reading one skill file produced.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum SkillFileRead {
    Data {
        bytes: Vec<u8>,
    },
    /// The file's blob is still downloading.
    Pending,
    /// No blob for the file on this device.
    Unavailable,
}

/// Reads skill files from the host's blob store. Called on a background
/// thread; may block.
#[uniffi::export(with_foreign)]
pub trait SkillFiles: Send + Sync {
    fn read(&self, file: SkillFileRef) -> SkillFileRead;
}

struct ForeignSkillFiles(Arc<dyn SkillFiles>);

impl SkillFileReader for ForeignSkillFiles {
    fn read(&self, file: &SkillFile) -> SkillFileContent {
        match self.0.read(SkillFileRef {
            path: file.path.clone(),
            hash: file.hash.clone(),
            size: file.size,
        }) {
            SkillFileRead::Data { bytes } => SkillFileContent::Data(bytes),
            SkillFileRead::Pending => SkillFileContent::Pending,
            SkillFileRead::Unavailable => SkillFileContent::Unavailable,
        }
    }
}

/// The app's skills as core's `skill` tool sees them. Keep one; pass it to
/// `ChatShellSession.start_turn`.
#[derive(uniffi::Object)]
pub struct SkillLibrary {
    db: Database,
    files: Option<Arc<dyn SkillFileReader>>,
}

#[uniffi::export]
impl SkillLibrary {
    /// `files` reads resource files; without it the tool offers
    /// instructions only.
    #[uniffi::constructor]
    pub fn new(store: Arc<ChatShellStore>, files: Option<Arc<dyn SkillFiles>>) -> Arc<Self> {
        Arc::new(Self {
            db: store.db(),
            files: files.map(|f| Arc::new(ForeignSkillFiles(f)) as Arc<dyn SkillFileReader>),
        })
    }
}

impl SkillLibrary {
    pub(crate) fn turn_skills(&self, skill_ids: Vec<String>) -> TurnSkills {
        TurnSkills {
            db: self.db.clone(),
            skill_ids,
            files: self.files.clone(),
        }
    }
}
