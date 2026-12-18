//! Content-key lifecycle (ADR 04 §3, §7) for the mobile hosts: the core's
//! [`core::sync_keys::ContentKeys`] over host storage.

use std::sync::Arc;

use chatshell_agent_core as core;

use crate::sync_crypto::{ContentKeyResolution, SyncCrypto};

/// Device-local sync records (never synced).
#[derive(Debug, Clone, Default, PartialEq, Eq, uniffi::Record)]
pub struct SyncRecords {
    pub enabled: bool,
    pub onboarded: bool,
    pub declined_count: u32,
    pub needs_unlock: bool,
    pub last_pass_error: Option<String>,
    pub unlock_attempts: u32,
    pub unlock_window_start: i64,
}

impl From<core::sync_keys::SyncRecords> for SyncRecords {
    fn from(r: core::sync_keys::SyncRecords) -> Self {
        Self {
            enabled: r.enabled,
            onboarded: r.onboarded,
            declined_count: r.declined_count,
            needs_unlock: r.needs_unlock,
            last_pass_error: r.last_pass_error,
            unlock_attempts: r.unlock_attempts,
            unlock_window_start: r.unlock_window_start,
        }
    }
}

impl From<SyncRecords> for core::sync_keys::SyncRecords {
    fn from(r: SyncRecords) -> Self {
        Self {
            enabled: r.enabled,
            onboarded: r.onboarded,
            declined_count: r.declined_count,
            needs_unlock: r.needs_unlock,
            last_pass_error: r.last_pass_error,
            unlock_attempts: r.unlock_attempts,
            unlock_window_start: r.unlock_window_start,
        }
    }
}

/// Host storage for the content-key lifecycle: the records (UserDefaults,
/// SharedPreferences) and, on Apple platforms, the synchronizable keychain
/// item. Called on the caller's thread; may block briefly.
#[uniffi::export(with_foreign)]
pub trait SyncKeyStorage: Send + Sync {
    fn load_records(&self) -> SyncRecords;
    fn save_records(&self, records: SyncRecords);
    /// The synchronizable item (`v1:<b64>`); `None` when absent or when the
    /// platform has no such slot.
    fn keychain_item(&self) -> Option<String>;
    fn write_keychain_item(&self, value: String);
    fn delete_keychain_item(&self);
}

struct ForeignStorage(Arc<dyn SyncKeyStorage>);

impl core::sync_keys::SyncKeyHost for ForeignStorage {
    fn load_records(&self) -> core::sync_keys::SyncRecords {
        self.0.load_records().into()
    }
    fn save_records(&self, records: &core::sync_keys::SyncRecords) {
        self.0.save_records(records.clone().into());
    }
    fn keychain_item(&self) -> Option<String> {
        self.0.keychain_item()
    }
    fn write_keychain_item(&self, value: &str) {
        self.0.write_keychain_item(value.to_string());
    }
    fn delete_keychain_item(&self) {
        self.0.delete_keychain_item();
    }
}

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum SyncUnlockError {
    #[error("Too many wrong passphrase attempts. Try again in {retry_after_secs} seconds.")]
    RateLimited { retry_after_secs: i64 },
    #[error("No sync snapshot found in the sync location.")]
    NoArtifact,
    #[error("wrong passphrase")]
    WrongPassphrase,
    #[error("{message}")]
    Failed { message: String },
}

impl From<core::sync_keys::UnlockError> for SyncUnlockError {
    fn from(e: core::sync_keys::UnlockError) -> Self {
        use core::sync_keys::UnlockError as E;
        match e {
            E::RateLimited { retry_after_secs } => Self::RateLimited { retry_after_secs },
            E::NoArtifact => Self::NoArtifact,
            E::WrongPassphrase => Self::WrongPassphrase,
            E::Crypto(err) => Self::Failed {
                message: err.to_string(),
            },
        }
    }
}

/// What a disable removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct SyncDisableReport {
    pub cloud_reachable: bool,
    pub snapshots_removed: u32,
}

fn wrap(crypto: core::sync_crypto::SyncCrypto) -> Arc<SyncCrypto> {
    Arc::new(SyncCrypto {
        inner: std::sync::Mutex::new(crypto),
    })
}

fn cloud(dir: &Option<String>) -> Option<&std::path::Path> {
    dir.as_deref()
        .filter(|d| !d.is_empty())
        .map(std::path::Path::new)
}

/// The content-key lifecycle: bootstrap, silent join, passphrase unlock
/// under the wrong-passphrase budget, the needs-unlock latch, and the
/// two-tier disable. The host supplies storage and the chain cache path.
#[derive(uniffi::Object)]
pub struct ContentKeys {
    pub(crate) inner: core::sync_keys::ContentKeys,
}

#[uniffi::export]
impl ContentKeys {
    /// `chain_cache_path` is the device-local full-state cache file.
    #[uniffi::constructor]
    pub fn new(storage: Arc<dyn SyncKeyStorage>, chain_cache_path: String) -> Self {
        Self {
            inner: core::sync_keys::ContentKeys::new(
                Arc::new(ForeignStorage(storage)),
                chain_cache_path.into(),
            ),
        }
    }

    pub fn records(&self) -> SyncRecords {
        self.inner.records().into()
    }

    pub fn needs_onboarding(&self) -> bool {
        self.inner.needs_onboarding()
    }

    /// Budget left and no group in `cloud_dir` yet.
    pub fn should_offer_onboarding(&self, cloud_dir: Option<String>) -> bool {
        self.inner.should_offer_onboarding(cloud(&cloud_dir))
    }

    pub fn decline_onboarding(&self) {
        self.inner.decline_onboarding();
    }

    /// Seconds to wait before the next unlock attempt; `None` when allowed.
    pub fn unlock_retry_after(&self, now_secs: i64) -> Option<i64> {
        self.inner.unlock_retry_after(now_secs)
    }

    /// Run the acquisition ladder; without a cloud dir the cloud reads as
    /// empty.
    pub fn resolve(&self, cloud_dir: Option<String>) -> ContentKeyResolution {
        match self.inner.resolve(cloud(&cloud_dir)) {
            core::sync_key::KeyResolution::Ready(crypto) => ContentKeyResolution::Ready {
                crypto: wrap(crypto),
            },
            core::sync_key::KeyResolution::NeedBootstrap => ContentKeyResolution::NeedBootstrap,
            core::sync_key::KeyResolution::NeedPassphrase => ContentKeyResolution::NeedPassphrase,
        }
    }

    /// Mint a new group under `passphrase` and enable sync. Runs Argon2:
    /// call off the main thread.
    pub fn bootstrap(
        &self,
        passphrase: String,
    ) -> Result<Arc<SyncCrypto>, crate::sync_crypto::SyncCryptoError> {
        Ok(wrap(self.inner.bootstrap(&passphrase)?))
    }

    /// Join silently when a key is already at hand; `None` otherwise.
    pub fn adopt_if_ready(&self, cloud_dir: String) -> Option<Arc<SyncCrypto>> {
        self.inner
            .adopt_if_ready(std::path::Path::new(&cloud_dir))
            .map(wrap)
    }

    /// Passphrase rung. Runs Argon2: call off the main thread.
    pub fn unlock(
        &self,
        cloud_dir: String,
        passphrase: String,
        now_secs: i64,
    ) -> Result<Arc<SyncCrypto>, SyncUnlockError> {
        Ok(wrap(self.inner.unlock(
            std::path::Path::new(&cloud_dir),
            &passphrase,
            now_secs,
        )?))
    }

    pub fn enter_needs_unlock(&self) {
        self.inner.enter_needs_unlock();
    }

    pub fn disable(&self, delete_cloud_data: bool, cloud_dir: Option<String>) -> SyncDisableReport {
        let report = self.inner.disable(delete_cloud_data, cloud(&cloud_dir));
        SyncDisableReport {
            cloud_reachable: report.cloud_reachable,
            snapshots_removed: report.snapshots_removed,
        }
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.inner.update(|r| r.enabled = enabled);
    }

    pub fn record_pass_error(&self, error: String) {
        self.inner.record_pass_error(&error);
    }

    pub fn clear_pass_error(&self) {
        self.inner.clear_pass_error();
    }

    /// Cache raw chain bytes (an engine's post-pass state).
    pub fn persist_chain_bytes(&self, chain: Vec<u8>) {
        if let Err(err) = self.inner.persist_chain_bytes(&chain) {
            tracing::warn!("Failed to write the content-key cache: {err}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Memory(Mutex<SyncRecords>);

    impl SyncKeyStorage for Memory {
        fn load_records(&self) -> SyncRecords {
            self.0.lock().unwrap().clone()
        }
        fn save_records(&self, records: SyncRecords) {
            *self.0.lock().unwrap() = records;
        }
        fn keychain_item(&self) -> Option<String> {
            None
        }
        fn write_keychain_item(&self, _value: String) {}
        fn delete_keychain_item(&self) {}
    }

    #[test]
    fn records_round_trip_through_foreign_storage() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(Memory::default());
        let keys = ContentKeys::new(
            storage.clone(),
            dir.path().join("chain.bin").display().to_string(),
        );
        assert!(matches!(
            keys.resolve(None),
            ContentKeyResolution::NeedBootstrap
        ));
        keys.set_enabled(true);
        keys.record_pass_error("boom".into());
        let records = storage.load_records();
        assert!(records.enabled);
        assert_eq!(records.last_pass_error.as_deref(), Some("boom"));
        keys.decline_onboarding();
        assert!(!keys.records().enabled);
        assert_eq!(keys.records().declined_count, 1);
    }
}
