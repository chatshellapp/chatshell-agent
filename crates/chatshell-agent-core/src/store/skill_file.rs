//! One file of a skill directory, as the `skills.files_manifest` column stores it.

use serde::{Deserialize, Serialize};

/// One file of a skill directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct SkillFile {
    /// Path relative to the skill directory, `/`-separated.
    pub path: String,
    /// BLAKE3 hex digest of the file bytes (also its blob name).
    pub hash: String,
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub size: u64,
    /// Whether the owner-execute bit was set (scripts).
    #[serde(default)]
    pub executable: bool,
}
