//! Blob sidecar transport for the mobile apps
//! ([`chatshell_agent_core::blob_sync`], shared with desktop): the
//! upload-before-publish sweep, sealing content that lives only in the
//! database, fetch-on-open, orphan GC and stale temp cleanup. The apps
//! keep the cloud I/O that is theirs (iCloud download status, the SAF
//! mirror) and pass the local directory the blobs live in.

use std::path::Path;
use std::sync::Arc;

use chatshell_agent_core::blob_sync as core;
use chatshell_agent_core::sync_crypto::CK_LEN;

use crate::store::{ChatShellStore, StoreError, blocking};
use crate::sync_crypto::SyncCrypto;

/// What fetch-on-open did with one content hash: `cached`, `fetched`,
/// `gone` or `skipped` (outside the budget, still fetchable on demand).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct BlobFetch {
    pub content_hash: String,
    pub status: String,
}

/// One fetch-on-open pass.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct BlobFetchOutcome {
    pub statuses: Vec<BlobFetch>,
    /// A blob needs a content key this device does not hold.
    pub needs_unlock: bool,
}

fn content_key(crypto: &SyncCrypto) -> [u8; CK_LEN] {
    *crypto.inner.lock().expect("crypto lock").current_key()
}

fn failed(error: anyhow::Error) -> StoreError {
    StoreError::Failed {
        message: format!("{error:#}"),
    }
}

#[uniffi::export]
impl ChatShellStore {
    /// Seal every live attachment's bytes into `<cloud_dir>/blobs` before a
    /// snapshot that references them is published. Relative storage paths
    /// resolve against `base_dir`. Returns the number of blobs written.
    pub fn upload_attachment_blobs(
        &self,
        cloud_dir: String,
        base_dir: String,
        crypto: Arc<SyncCrypto>,
    ) -> Result<u32, StoreError> {
        let db = self.db();
        let key = content_key(&crypto);
        let written = blocking(async move {
            core::ensure_referenced_blobs_uploaded(
                &db,
                Path::new(&cloud_dir),
                Path::new(&base_dir),
                &key,
            )
            .await
        })?;
        Ok(written as u32)
    }

    /// Materialize the attachments a conversation references, newest
    /// first within the fetch budget, and repair peer-authored storage
    /// paths to `files/<hash>.<ext>` under `base_dir`.
    pub fn fetch_conversation_blobs(
        &self,
        cloud_dir: String,
        base_dir: String,
        conversation_id: String,
        crypto: Arc<SyncCrypto>,
    ) -> Result<BlobFetchOutcome, StoreError> {
        let db = self.db();
        let key = content_key(&crypto);
        let outcome = blocking(async move {
            core::fetch_conversation_blobs(
                &db,
                Path::new(&cloud_dir),
                Path::new(&base_dir),
                &conversation_id,
                &key,
            )
            .await
        })?;
        Ok(BlobFetchOutcome {
            statuses: outcome
                .statuses
                .into_iter()
                .map(|s| BlobFetch {
                    content_hash: s.content_hash,
                    status: s.status,
                })
                .collect(),
            needs_unlock: outcome.needs_unlock,
        })
    }

    /// Remove blobs no live file row or skill references, once older than
    /// the grace period (the core's default when `None`).
    pub fn gc_orphan_blobs(
        &self,
        cloud_dir: String,
        grace_secs: Option<u64>,
    ) -> Result<u32, StoreError> {
        let db = self.db();
        let removed = blocking(async move {
            core::gc_orphan_blobs(
                &db,
                Path::new(&cloud_dir),
                grace_secs.unwrap_or(core::GC_GRACE_SECS),
            )
            .await
        })?;
        Ok(removed as u32)
    }
}

/// Seal `bytes` (named by their BLAKE3 `hash`) into `<cloud_dir>/blobs`
/// unless that blob exists. For content held only in the database.
#[uniffi::export]
pub fn upload_blob_bytes(
    cloud_dir: String,
    hash: String,
    bytes: Vec<u8>,
    crypto: Arc<SyncCrypto>,
) -> Result<bool, StoreError> {
    core::upload_blob_bytes(Path::new(&cloud_dir), &hash, &bytes, &content_key(&crypto))
        .map_err(failed)
}

/// Remove upload temps a failed or crashed upload left behind (older than
/// an hour). Returns how many were removed.
#[uniffi::export]
pub fn sweep_stale_blob_temps(cloud_dir: String) -> u32 {
    core::sweep_stale_blob_temps(Path::new(&cloud_dir)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_upload_once() {
        let cloud = tempfile::tempdir().unwrap();
        let crypto = Arc::new(SyncCrypto::bootstrap("correct horse battery".into()).unwrap());
        let bytes = b"document".to_vec();
        let hash = core::blob_hash(&bytes);
        let dir = cloud.path().to_string_lossy().into_owned();
        assert!(
            upload_blob_bytes(dir.clone(), hash.clone(), bytes.clone(), crypto.clone()).unwrap()
        );
        assert!(!upload_blob_bytes(dir.clone(), hash, bytes, crypto).unwrap());
        assert_eq!(sweep_stale_blob_temps(dir), 0);
    }
}
