//! Skill folders on disk: the file manifest of a skill directory, the
//! SKILL.md scanner, where each skill source lives on a device, and the
//! reconcile pass that keeps the skill index (and ChatShell's own synced
//! skills) in step with those folders. Hosts with a real filesystem of
//! skill folders (desktop) drive it; the paths come from the host.

mod manifest;
mod reconcile;
mod roots;
mod scanner;

pub use manifest::{
    MAX_SKILL_BYTES, MAX_SKILL_FILES, SkillFile, build_manifest, manifest_hash, safe_join,
};
pub use reconcile::{BlobAccess, ReconcileReport, move_to_trash, reconcile_skills};
pub use roots::{
    EXTERNAL_SKILL_SOURCES, LEGACY_USER_ROOT, SOURCE_BUILTIN, SOURCE_USER, SkillRoots,
    is_synced_source, user_root,
};
pub use scanner::{DiscoveredSkill, ScanDirectory, SkillScanner};

use crate::store::Database;
use crate::sync_crypto::CK_LEN;
use std::path::Path;

/// Ship the files of ChatShell's own skills (one blob per manifest entry).
/// Same rules as attachments: content-addressed, verified, encrypted, and
/// uploaded before the snapshot that references them.
pub async fn ensure_skill_blobs_uploaded(
    db: &Database,
    cloud_dir: &Path,
    roots: &SkillRoots,
    key: &[u8; CK_LEN],
) -> anyhow::Result<usize> {
    let mut items = Vec::new();
    for skill in db
        .live_skill_file_hashes()
        .await?
        .into_iter()
        .map(|(s, _)| s)
    {
        let Some(dir) = roots.skill_dir(SOURCE_USER, &skill.path) else {
            continue;
        };
        for file in &skill.files_manifest {
            let Ok(src) = safe_join(&dir, &file.path) else {
                continue;
            };
            items.push((
                format!("{}/{}", skill.path, file.path),
                src,
                file.hash.clone(),
            ));
        }
    }
    crate::blob_sync::upload_blobs(cloud_dir, items, key)
}
