//! A turn's stored skills: read from the store when the turn starts and
//! offered through core's `skill` tool.

use std::sync::Arc;

use crate::store::Database;
use crate::tools::{SkillFileReader, SkillTool, StoredSkillCatalog};

/// The skills a turn offers (mobile: instructions from the store, files
/// through the host).
#[derive(Clone)]
pub struct TurnSkills {
    pub db: Database,
    /// Skill ids in catalog order (the host's resolved catalog).
    pub skill_ids: Vec<String>,
    pub files: Option<Arc<dyn SkillFileReader>>,
}

impl std::fmt::Debug for TurnSkills {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TurnSkills")
            .field("skill_ids", &self.skill_ids)
            .field("files", &self.files.is_some())
            .finish()
    }
}

/// Live skills among `ids`, in `ids` order (missing ones skipped).
pub async fn skills_in_order(db: &Database, ids: &[String]) -> Vec<crate::store::models::Skill> {
    let mut skills = Vec::new();
    for id in ids {
        match db.get_skill(id).await {
            Ok(Some(skill)) => skills.push(skill),
            Ok(None) => tracing::warn!("turn skill {id} not found"),
            Err(error) => tracing::warn!("turn skill {id} unreadable: {error}"),
        }
    }
    skills
}

impl TurnSkills {
    /// The `skill` tool over the turn's skills; `None` when none is usable.
    pub async fn prepare(&self) -> Option<SkillTool> {
        let skills = skills_in_order(&self.db, &self.skill_ids).await;
        let catalog = StoredSkillCatalog::resolve(&skills, None);
        if catalog.entries.is_empty() {
            return None;
        }
        let tool = SkillTool::new(catalog.entries);
        Some(match &self.files {
            Some(files) => tool.with_file_reader(files.clone()),
            None => tool,
        })
    }
}
