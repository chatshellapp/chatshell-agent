//! Skills for mobile turns: the host resolves a conversation's catalog
//! here (to switch on the tools its skills need), and core offers the
//! skills through its `skill` tool, reading instructions from the store
//! and resource files through the host's [`SkillFiles`].

use std::sync::Arc;

use chatshell_agent_core::conversation::skills::{TurnSkills, skills_in_order};
use chatshell_agent_core::store::Database;
use chatshell_agent_core::store::skill_file::SkillFile;
use chatshell_agent_core::tools::{SkillFileContent, SkillFileReader, StoredSkillCatalog};

use crate::store::{ChatShellStore, StoreError, blocking};

/// The builtin tools the mobile apps run, by desktop tool id
/// (`builtin-web-search`) to model-facing name (`web_search`).
#[uniffi::export]
pub fn mobile_builtin_tool_names() -> std::collections::HashMap<String, String> {
    chatshell_agent_core::store::tools::MOBILE_TOOLS
        .iter()
        .map(|(id, name)| (id.to_string(), name.to_string()))
        .collect()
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

/// A conversation's skill catalog (desktop `agent_streaming`'s rules).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct SkillResolution {
    /// Skills to pass in `TurnRequest.skill_ids`, in catalog order.
    pub skill_ids: Vec<String>,
    /// Tool ids those skills require (switch them on for the turn).
    pub required_tool_ids: Vec<String>,
    /// Names of skills left out because they need a tool this host lacks.
    pub unsupported: Vec<String>,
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

    /// The catalog over `skill_ids` (the assistant's, then the
    /// conversation's): skills offered to the model with instructions on
    /// this device, whose required tools are all in `supported_tool_ids`.
    pub fn resolve(
        &self,
        skill_ids: Vec<String>,
        supported_tool_ids: Vec<String>,
    ) -> Result<SkillResolution, StoreError> {
        let db = self.db.clone();
        let skills = blocking(async move { Ok(skills_in_order(&db, &skill_ids).await) })?;
        let catalog = StoredSkillCatalog::resolve(&skills, Some(&supported_tool_ids));
        Ok(SkillResolution {
            skill_ids: catalog.skill_ids,
            required_tool_ids: catalog.required_tool_ids,
            unsupported: catalog.unsupported,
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
