//! Content-key (CK) lifecycle shared by every sync host (ADR 04 §3, §7).
//!
//! [`ContentKeys`] owns the transitions: bootstrap a group, join one
//! silently when a key is already at hand, unlock with the passphrase under
//! the wrong-passphrase budget, latch the passphrase rung when a held key
//! is proven wrong, and the two-tier disable. It also owns the device-local
//! chain cache file. Hosts keep only storage behind [`SyncKeyHost`]: where
//! the [`SyncRecords`] live (a settings file, UserDefaults,
//! SharedPreferences) and, on Apple platforms, the synchronizable keychain
//! item.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::sync::{ENCRYPTED_SNAPSHOT_FILE, SNAPSHOT_FILE, compressed_snapshot_name};
use crate::sync_crypto::{SyncCrypto, SyncCryptoError, read_artifact_header};
use crate::sync_key::{self, KeyLadder, KeyResolution, UnlockAttempts};

/// Longest pass error kept for Settings.
const PASS_ERROR_MAX_CHARS: usize = 300;
/// Name of the blob sidecar directory inside the cloud dir.
const BLOBS_DIR: &str = "blobs";

/// Device-local sync records. Enablement is a per-device decision and is
/// never synced.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SyncRecords {
    /// Whether sync passes run at all.
    pub enabled: bool,
    /// Whether onboarding was completed (bootstrap or join).
    pub onboarded: bool,
    /// Times the onboarding card was declined (ADR 04 §7).
    pub declined_count: u32,
    /// Ladder latch: the artifact failed to unwrap under every held key, so
    /// acquisition re-enters at the passphrase rung.
    pub needs_unlock: bool,
    /// Last failed sync pass, the cue for the escape hatches in Settings.
    pub last_pass_error: Option<String>,
    /// Wrong-passphrase attempts in the current window.
    pub unlock_attempts: u32,
    /// Unix seconds the current window started; 0 without one.
    pub unlock_window_start: i64,
}

impl SyncRecords {
    fn attempts(&self) -> UnlockAttempts {
        UnlockAttempts {
            attempts: self.unlock_attempts,
            window_start: self.unlock_window_start,
        }
    }

    fn set_attempts(&mut self, attempts: UnlockAttempts) {
        self.unlock_attempts = attempts.attempts;
        self.unlock_window_start = attempts.window_start;
    }

    /// The state after a key this device holds was adopted or proven.
    fn mark_joined(&mut self) {
        self.enabled = true;
        self.onboarded = true;
        self.needs_unlock = false;
        self.set_attempts(UnlockAttempts::default());
    }
}

/// Host storage for the content-key lifecycle.
pub trait SyncKeyHost: Send + Sync {
    fn load_records(&self) -> SyncRecords;
    fn save_records(&self, records: &SyncRecords);
    /// The synchronizable keychain item (`v1:<b64>`); `None` when absent or
    /// when the platform has no such slot.
    fn keychain_item(&self) -> Option<String> {
        None
    }
    fn write_keychain_item(&self, _value: &str) {}
    fn delete_keychain_item(&self) {}
}

/// Why an unlock failed.
#[derive(Debug, thiserror::Error)]
pub enum UnlockError {
    #[error("Too many wrong passphrase attempts. Try again in {retry_after_secs} seconds.")]
    RateLimited { retry_after_secs: i64 },
    #[error("No sync snapshot found in the sync location.")]
    NoArtifact,
    #[error("wrong passphrase")]
    WrongPassphrase,
    #[error(transparent)]
    Crypto(SyncCryptoError),
}

/// What a disable removed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DisableReport {
    /// Cloud data was asked to be deleted and the cloud dir was known.
    pub cloud_reachable: bool,
    /// Snapshot artifacts removed (encrypted, plaintext, compressed).
    pub snapshots_removed: u32,
}

/// Path of the encrypted transport artifact inside a cloud dir.
pub fn artifact_path(cloud_dir: &Path) -> PathBuf {
    cloud_dir.join(ENCRYPTED_SNAPSHOT_FILE)
}

/// Whether a cloud dir holds a sync group's artifact.
pub fn has_artifact(cloud_dir: Option<&Path>) -> bool {
    cloud_dir.is_some_and(|dir| artifact_path(dir).is_file())
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// The content-key lifecycle over host storage.
#[derive(Clone)]
pub struct ContentKeys {
    host: Arc<dyn SyncKeyHost>,
    chain_cache: PathBuf,
}

impl std::fmt::Debug for ContentKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContentKeys")
            .field("chain_cache", &self.chain_cache)
            .finish_non_exhaustive()
    }
}

impl ContentKeys {
    /// `chain_cache` is the device-local full-state cache file. It sits
    /// beside the plaintext database by design (ADR 04 §2).
    pub fn new(host: Arc<dyn SyncKeyHost>, chain_cache: PathBuf) -> Self {
        Self { host, chain_cache }
    }

    pub fn chain_cache_path(&self) -> &Path {
        &self.chain_cache
    }

    pub fn records(&self) -> SyncRecords {
        self.host.load_records()
    }

    /// Apply one edit to the records and save them.
    pub fn update(&self, edit: impl FnOnce(&mut SyncRecords)) -> SyncRecords {
        let mut records = self.host.load_records();
        edit(&mut records);
        self.host.save_records(&records);
        records
    }

    /// Whether the onboarding card is still within its re-ask budget.
    pub fn needs_onboarding(&self) -> bool {
        let records = self.records();
        sync_key::needs_onboarding(records.onboarded, records.declined_count)
    }

    /// Onboarding is offered while its budget lasts and no group exists yet
    /// (a group already there is joined through the unlock path).
    pub fn should_offer_onboarding(&self, cloud_dir: Option<&Path>) -> bool {
        self.needs_onboarding() && !has_artifact(cloud_dir)
    }

    /// The user declined the onboarding card: sync stays off.
    pub fn decline_onboarding(&self) {
        self.update(|r| {
            r.enabled = false;
            r.declined_count = r.declined_count.saturating_add(1);
        });
    }

    /// Seconds to wait before the next unlock attempt; `None` when one is
    /// allowed.
    pub fn unlock_retry_after(&self, now: i64) -> Option<i64> {
        self.records().attempts().retry_after(now)
    }

    /// Run the graded acquisition ladder. Without a cloud dir the artifact
    /// is unknowable and reads as an empty cloud.
    pub fn resolve(&self, cloud_dir: Option<&Path>) -> KeyResolution {
        let records = self.records();
        let artifact = cloud_dir.map(artifact_path).unwrap_or_default();
        let item = self.host.keychain_item();
        let cached = std::fs::read(&self.chain_cache).ok();
        sync_key::resolve_content_key(KeyLadder {
            needs_unlock: records.needs_unlock,
            artifact_path: &artifact,
            keychain_item: item.as_deref(),
            cached_state: cached.as_deref(),
        })
    }

    /// First device of a sync group: mint a CK and wrap it under the group
    /// passphrase (ADR 04 §3 rule 1: the passphrase fallback exists from
    /// day one, even on Apple). Hosts refuse this while a group's artifact
    /// exists: joining is the unlock path.
    pub fn bootstrap(&self, passphrase: &str) -> Result<SyncCrypto, SyncCryptoError> {
        let crypto = SyncCrypto::bootstrap(passphrase.trim())?;
        self.persist_proven(&crypto)?;
        self.update(SyncRecords::mark_joined);
        tracing::info!("Sync group bootstrapped (content key v1)");
        Ok(crypto)
    }

    /// Silent join: when the ladder already yields a key (keychain or cache
    /// rung), adopt it and mark enablement done. `None` when only the
    /// passphrase or a bootstrap is left.
    pub fn adopt_if_ready(&self, cloud_dir: &Path) -> Option<SyncCrypto> {
        match self.resolve(Some(cloud_dir)) {
            KeyResolution::Ready(crypto) => {
                if let Err(err) = self.persist(&crypto) {
                    tracing::warn!("Failed to cache the adopted content key: {err}");
                }
                self.update(SyncRecords::mark_joined);
                tracing::info!("Adopted the existing sync group silently");
                Some(crypto)
            }
            KeyResolution::NeedBootstrap | KeyResolution::NeedPassphrase => None,
        }
    }

    /// Passphrase rung: unwrap the artifact's slot into the CK, persist it,
    /// and clear the latch. Joining is consent (ADR 04 §7), so a successful
    /// unlock also enables sync. Rate limited before any Argon2 work (ADR 04
    /// §3 rule 3).
    pub fn unlock(
        &self,
        cloud_dir: &Path,
        passphrase: &str,
        now: i64,
    ) -> Result<SyncCrypto, UnlockError> {
        if let Some(retry_after_secs) = self.unlock_retry_after(now) {
            return Err(UnlockError::RateLimited {
                retry_after_secs: retry_after_secs.max(1),
            });
        }
        let artifact = artifact_path(cloud_dir);
        if !artifact.is_file() {
            return Err(UnlockError::NoArtifact);
        }
        let header = read_artifact_header(&artifact).map_err(UnlockError::Crypto)?;
        match SyncCrypto::from_passphrase(&header, passphrase.trim(), true) {
            Ok(crypto) => {
                self.persist_proven(&crypto).map_err(UnlockError::Crypto)?;
                self.update(SyncRecords::mark_joined);
                tracing::info!("Sync content key unlocked via passphrase");
                Ok(crypto)
            }
            Err(err @ (SyncCryptoError::WrongPassphrase | SyncCryptoError::Auth)) => {
                self.update(|r| {
                    let mut attempts = r.attempts();
                    attempts.record_failure(now);
                    r.set_attempts(attempts);
                });
                tracing::info!("Sync unlock rejected: {err}");
                Err(UnlockError::WrongPassphrase)
            }
            Err(err) => Err(UnlockError::Crypto(err)),
        }
    }

    /// [`Self::unlock`] at the current time.
    pub fn unlock_now(
        &self,
        cloud_dir: &Path,
        passphrase: &str,
    ) -> Result<SyncCrypto, UnlockError> {
        self.unlock(cloud_dir, passphrase, unix_now())
    }

    /// Latch the ladder at the passphrase rung and drop the proven-wrong
    /// cache.
    pub fn enter_needs_unlock(&self) {
        let _ = std::fs::remove_file(&self.chain_cache);
        self.update(|r| r.needs_unlock = true);
    }

    /// Two-tier disable (ADR 04 §7): stop publishing (peers untouched), or
    /// also delete this group's cloud data. The delete tier tears the group
    /// down (snapshots, blobs, chain cache, keychain item, onboarding
    /// latch) so a later enablement bootstraps a fresh group.
    pub fn disable(&self, delete_cloud_data: bool, cloud_dir: Option<&Path>) -> DisableReport {
        if !delete_cloud_data {
            self.update(|r| r.enabled = false);
            return DisableReport::default();
        }
        let mut report = DisableReport::default();
        if let Some(dir) = cloud_dir {
            report.cloud_reachable = true;
            let plain = dir.join(SNAPSHOT_FILE);
            for snapshot in [artifact_path(dir), compressed_snapshot_name(&plain), plain] {
                match std::fs::remove_file(&snapshot) {
                    Ok(()) => report.snapshots_removed += 1,
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                    Err(err) => tracing::warn!("Failed to remove {}: {err}", snapshot.display()),
                }
            }
            let blobs = dir.join(BLOBS_DIR);
            if blobs.is_dir()
                && let Err(err) = std::fs::remove_dir_all(&blobs)
            {
                tracing::warn!("Failed to remove the cloud blob store: {err}");
            }
        }
        let _ = std::fs::remove_file(&self.chain_cache);
        self.host.delete_keychain_item();
        self.update(|r| {
            *r = SyncRecords {
                enabled: false,
                ..SyncRecords::default()
            }
        });
        report
    }

    /// Record a failed pass so Settings can surface it.
    pub fn record_pass_error(&self, error: &str) {
        let error: String = error.chars().take(PASS_ERROR_MAX_CHARS).collect();
        self.update(|r| r.last_pass_error = Some(error));
    }

    /// Clear the surfaced failure after a successful pass.
    pub fn clear_pass_error(&self) {
        if self.records().last_pass_error.is_some() {
            self.update(|r| r.last_pass_error = None);
        }
    }

    /// Write the full-state encoding to the cache file (owner-only on Unix).
    pub fn persist_chain_bytes(&self, chain: &[u8]) -> std::io::Result<()> {
        if let Some(parent) = self.chain_cache.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = self.chain_cache.with_extension("tmp");
        std::fs::write(&tmp, chain)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp, &self.chain_cache)
    }

    /// Cache an adopted key. The keychain item is written only when absent:
    /// overwriting it would replace the ecosystem key with a stale local
    /// one whenever the item read fails transiently.
    pub fn persist(&self, crypto: &SyncCrypto) -> std::io::Result<()> {
        self.persist_chain_bytes(&crypto.encode_state())?;
        if self.host.keychain_item().is_none() {
            self.host
                .write_keychain_item(&crypto.synchronizable_item_value());
        }
        Ok(())
    }

    /// Cache a PROVEN current key and overwrite the keychain item. Only
    /// bootstrap (a fresh group: any existing item is an orphan) and unlock
    /// (the key just opened the live artifact) prove a key.
    fn persist_proven(&self, crypto: &SyncCrypto) -> Result<(), SyncCryptoError> {
        self.persist_chain_bytes(&crypto.encode_state())?;
        self.host
            .write_keychain_item(&crypto.synchronizable_item_value());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync_crypto::{ArgonParams, encode_synchronizable_item};
    use crate::sync_key::MAX_UNLOCK_ATTEMPTS;
    use std::sync::Mutex;

    #[derive(Default)]
    struct MemoryHost {
        records: Mutex<SyncRecords>,
        item: Mutex<Option<String>>,
        has_keychain: bool,
    }

    impl SyncKeyHost for MemoryHost {
        fn load_records(&self) -> SyncRecords {
            self.records.lock().unwrap().clone()
        }
        fn save_records(&self, records: &SyncRecords) {
            *self.records.lock().unwrap() = records.clone();
        }
        fn keychain_item(&self) -> Option<String> {
            self.item.lock().unwrap().clone()
        }
        fn write_keychain_item(&self, value: &str) {
            if self.has_keychain {
                *self.item.lock().unwrap() = Some(value.to_string());
            }
        }
        fn delete_keychain_item(&self) {
            *self.item.lock().unwrap() = None;
        }
    }

    fn keys(dir: &Path, has_keychain: bool) -> (ContentKeys, Arc<MemoryHost>) {
        let host = Arc::new(MemoryHost {
            has_keychain,
            ..Default::default()
        });
        (
            ContentKeys::new(host.clone(), dir.join("sync-ck-chain.bin")),
            host,
        )
    }

    /// Publish a real artifact for `crypto` into `cloud`.
    fn publish_artifact(crypto: &SyncCrypto, cloud: &Path) {
        let conn = rusqlite::Connection::open_in_memory().unwrap();
        conn.execute_batch(
            "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);",
        )
        .unwrap();
        crate::sync::publish_snapshot_encrypted(&conn, &cloud.join(SNAPSHOT_FILE), cloud, crypto)
            .unwrap();
    }

    fn fast_crypto(passphrase: &str) -> SyncCrypto {
        SyncCrypto::bootstrap_with_params(passphrase, ArgonParams::test()).unwrap()
    }

    #[test]
    fn bootstrap_marks_the_device_joined_and_caches_the_key() {
        let dir = tempfile::tempdir().unwrap();
        let (keys, host) = keys(dir.path(), true);
        keys.update(|r| r.unlock_attempts = 3);
        let crypto = keys.bootstrap("  correct horse battery staple  ").unwrap();
        let records = keys.records();
        assert!(records.enabled && records.onboarded && !records.needs_unlock);
        assert_eq!(records.unlock_attempts, 0);
        assert!(keys.chain_cache_path().is_file());
        assert_eq!(
            host.keychain_item(),
            Some(crypto.synchronizable_item_value())
        );
        // No artifact yet: the cache wins and resolves the same key.
        match keys.resolve(Some(&dir.path().join("cloud"))) {
            KeyResolution::Ready(c) => assert_eq!(c.current_key(), crypto.current_key()),
            other => panic!("expected Ready, got {other:?}"),
        }
    }

    #[test]
    fn persist_writes_the_item_only_when_absent() {
        let dir = tempfile::tempdir().unwrap();
        let (keys, host) = keys(dir.path(), true);
        *host.item.lock().unwrap() = Some("v1:existing".into());
        keys.persist(&fast_crypto("first passphrase here")).unwrap();
        assert_eq!(host.keychain_item().as_deref(), Some("v1:existing"));
        host.delete_keychain_item();
        let crypto = fast_crypto("second passphrase here");
        keys.persist(&crypto).unwrap();
        assert_eq!(
            host.keychain_item(),
            Some(crypto.synchronizable_item_value())
        );
    }

    #[test]
    fn adopt_if_ready_joins_from_the_keychain_item() {
        let dir = tempfile::tempdir().unwrap();
        let cloud = dir.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        let group = fast_crypto("group passphrase value");
        publish_artifact(&group, &cloud);

        let (keys, host) = keys(dir.path(), true);
        assert!(keys.adopt_if_ready(&cloud).is_none());
        *host.item.lock().unwrap() = Some(encode_synchronizable_item(group.current_key()));
        let adopted = keys.adopt_if_ready(&cloud).unwrap();
        assert_eq!(adopted.current_key(), group.current_key());
        assert!(keys.records().enabled && keys.records().onboarded);
        assert!(keys.chain_cache_path().is_file());
    }

    #[test]
    fn unlock_counts_wrong_passphrases_and_rate_limits() {
        let dir = tempfile::tempdir().unwrap();
        let cloud = dir.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        let (keys, _) = keys(dir.path(), false);
        assert!(matches!(
            keys.unlock(&cloud, "anything at all", 1000),
            Err(UnlockError::NoArtifact)
        ));

        let group = fast_crypto("group passphrase value");
        publish_artifact(&group, &cloud);
        for _ in 0..MAX_UNLOCK_ATTEMPTS {
            assert!(matches!(
                keys.unlock(&cloud, "not the passphrase", 1000),
                Err(UnlockError::WrongPassphrase)
            ));
        }
        assert!(matches!(
            keys.unlock(&cloud, "group passphrase value", 1001),
            Err(UnlockError::RateLimited { .. })
        ));
        let later = 1000 + sync_key::UNLOCK_WINDOW_SECS;
        let crypto = keys
            .unlock(&cloud, " group passphrase value ", later)
            .unwrap();
        assert_eq!(crypto.current_key(), group.current_key());
        let records = keys.records();
        assert!(records.enabled && records.onboarded && !records.needs_unlock);
        assert_eq!(records.unlock_attempts, 0);
    }

    #[test]
    fn needs_unlock_latch_drops_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let (keys, _) = keys(dir.path(), false);
        keys.bootstrap("correct horse battery staple").unwrap();
        keys.enter_needs_unlock();
        assert!(keys.records().needs_unlock);
        assert!(!keys.chain_cache_path().exists());
    }

    #[test]
    fn disable_tiers() {
        let dir = tempfile::tempdir().unwrap();
        let cloud = dir.path().join("cloud");
        std::fs::create_dir_all(cloud.join(BLOBS_DIR)).unwrap();
        let (keys, host) = keys(dir.path(), true);
        let crypto = keys.bootstrap("correct horse battery staple").unwrap();
        publish_artifact(&crypto, &cloud);
        keys.record_pass_error("boom");

        // Stop publishing: everything else stays.
        assert_eq!(keys.disable(false, Some(&cloud)), DisableReport::default());
        assert!(!keys.records().enabled && keys.records().onboarded);
        assert!(artifact_path(&cloud).is_file());

        // Delete: the group is torn down.
        let report = keys.disable(true, Some(&cloud));
        assert!(report.cloud_reachable);
        assert_eq!(report.snapshots_removed, 1);
        assert!(!artifact_path(&cloud).exists() && !cloud.join(BLOBS_DIR).exists());
        assert!(!keys.chain_cache_path().exists());
        assert!(host.keychain_item().is_none());
        assert_eq!(keys.records(), SyncRecords::default());
    }

    #[test]
    fn onboarding_budget_and_pass_errors() {
        let dir = tempfile::tempdir().unwrap();
        let (keys, _) = keys(dir.path(), false);
        assert!(keys.should_offer_onboarding(None));
        keys.decline_onboarding();
        assert!(keys.needs_onboarding());
        keys.decline_onboarding();
        assert!(!keys.needs_onboarding());

        keys.record_pass_error(&"x".repeat(1000));
        assert_eq!(keys.records().last_pass_error.unwrap().len(), 300);
        keys.clear_pass_error();
        assert!(keys.records().last_pass_error.is_none());
    }
}
