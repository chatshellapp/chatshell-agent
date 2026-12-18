//! The shared sync pass (core `sync_pass`) for the mobile hosts.

use std::path::Path;
use std::sync::Arc;

use chatshell_agent_core as core;
use futures::future::BoxFuture;

use crate::store::{ChatShellStore, StoreError, blocking};
use crate::sync::{SyncError, SyncOutcome};
use crate::sync_crypto::SyncCrypto;
use crate::sync_keys::ContentKeys;

/// What kind of pass to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum SyncPassMode {
    /// Scheduled or event-driven (publish throttled).
    Auto,
    /// User-triggered or a session boundary (throttle bypassed).
    Manual,
    /// Publish unconditionally with a version bump.
    Force,
}

impl From<SyncPassMode> for core::sync_pass::PassMode {
    fn from(mode: SyncPassMode) -> Self {
        match mode {
            SyncPassMode::Auto => Self::Auto,
            SyncPassMode::Manual => Self::Manual,
            SyncPassMode::Force => Self::Force,
        }
    }
}

/// Which key step a stopped pass waits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum SyncKeyNeed {
    /// No group yet: onboarding owns the next step.
    Bootstrap,
    /// A group exists but no held key opens it.
    Passphrase,
}

/// How a pass ended.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum SyncPassStatus {
    Disabled,
    /// No key; `has_artifact` tells "nothing published yet" from "locked".
    NeedKey {
        need: SyncKeyNeed,
        has_artifact: bool,
    },
    /// The pass ran; a forced publish reports action `force-published`.
    Synced {
        outcome: SyncOutcome,
    },
    /// The held key was rejected: engine dropped, passphrase rung latched.
    KeyRejected,
    /// No artifact reached the cloud dir yet; not a failure.
    Deferred {
        message: String,
    },
    /// Recorded as the last pass error.
    Failed {
        message: String,
    },
}

impl From<core::sync_pass::PassStatus> for SyncPassStatus {
    fn from(status: core::sync_pass::PassStatus) -> Self {
        use core::sync_pass::{KeyNeed, PassStatus};
        match status {
            PassStatus::Disabled => Self::Disabled,
            PassStatus::NeedKey { need, has_artifact } => Self::NeedKey {
                need: match need {
                    KeyNeed::Bootstrap => SyncKeyNeed::Bootstrap,
                    KeyNeed::Passphrase => SyncKeyNeed::Passphrase,
                },
                has_artifact,
            },
            PassStatus::Synced(outcome) => Self::Synced {
                outcome: outcome.into(),
            },
            PassStatus::KeyRejected => Self::KeyRejected,
            PassStatus::Deferred(message) => Self::Deferred { message },
            PassStatus::Failed(message) => Self::Failed { message },
        }
    }
}

/// Host work inside a pass. Called on a background thread; may block and
/// may call the store.
#[uniffi::export(with_foreign)]
pub trait SyncPassHooks: Send + Sync {
    /// Ship host blobs (skill files) into `<cloud_dir>/blobs` before a
    /// snapshot can reference them. Attachments are handled by the pass.
    fn before_publish(&self, cloud_dir: String, crypto: Arc<SyncCrypto>);
}

struct ForeignHooks {
    hooks: Arc<dyn SyncPassHooks>,
    pass: core::sync_pass::SyncPass,
}

impl core::sync_pass::PassHooks for ForeignHooks {
    fn before_publish<'a>(
        &'a self,
        cloud_dir: &'a Path,
        _key: &'a [u8; core::sync_crypto::CK_LEN],
    ) -> BoxFuture<'a, ()> {
        let hooks = Arc::clone(&self.hooks);
        // The pass built the engine before calling: hand over its key.
        let crypto = ensure_crypto(&self.pass);
        let dir = cloud_dir.display().to_string();
        Box::pin(async move {
            let Some(crypto) = crypto else { return };
            // Off the runtime's workers: the host may call the store, which
            // waits on this runtime.
            if let Err(err) =
                tokio::task::spawn_blocking(move || hooks.before_publish(dir, crypto)).await
            {
                tracing::warn!("Sync pass hook failed: {err}");
            }
        })
    }
}

fn wrap(crypto: core::sync_crypto::SyncCrypto) -> Arc<SyncCrypto> {
    Arc::new(SyncCrypto {
        inner: std::sync::Mutex::new(crypto),
    })
}

/// The process-lifetime sync engine and the pass every trigger runs.
#[derive(uniffi::Object)]
pub struct SyncDriver {
    inner: core::sync_pass::SyncPass,
    store: Arc<ChatShellStore>,
}

#[uniffi::export]
impl SyncDriver {
    /// `db_path` is the store's database file; `cache_dir` the app-private
    /// staging dir for decrypted snapshots.
    #[uniffi::constructor]
    pub fn new(
        store: Arc<ChatShellStore>,
        keys: Arc<ContentKeys>,
        db_path: String,
        cache_dir: String,
    ) -> Self {
        Self {
            inner: core::sync_pass::SyncPass::new(
                keys.inner.clone(),
                db_path.into(),
                cache_dir.into(),
            ),
            store,
        }
    }

    /// Run one pass against `cloud_dir`. `attachments_dir` resolves
    /// relative attachment paths for the blob upload. Blocks; call off the
    /// main thread.
    pub fn run(
        &self,
        cloud_dir: String,
        attachments_dir: Option<String>,
        mode: SyncPassMode,
        hooks: Option<Arc<dyn SyncPassHooks>>,
    ) -> SyncPassStatus {
        let pass = self.inner.clone();
        let db = self.store.db();
        let result: Result<SyncPassStatus, StoreError> = blocking(async move {
            let cloud_dir = Path::new(&cloud_dir);
            let attachments_dir = attachments_dir.as_deref().map(Path::new);
            let status = match hooks {
                Some(hooks) => {
                    let hooks = ForeignHooks {
                        hooks,
                        pass: pass.clone(),
                    };
                    pass.run(&db, cloud_dir, attachments_dir, mode.into(), &hooks)
                        .await
                }
                None => {
                    let hooks = core::sync_pass::NoHooks;
                    pass.run(&db, cloud_dir, attachments_dir, mode.into(), &hooks)
                        .await
                }
            };
            Ok(status.into())
        });
        result.unwrap_or_else(|err| SyncPassStatus::Failed {
            message: err.to_string(),
        })
    }

    /// Install an engine for `cloud_dir` under `crypto` (after a bootstrap
    /// or an unlock), replacing any other.
    pub fn install(&self, cloud_dir: String, crypto: Arc<SyncCrypto>) -> Result<(), SyncError> {
        let crypto = crypto.inner.lock().expect("crypto lock").clone();
        self.inner
            .install(Path::new(&cloud_dir), crypto)
            .map_err(|e| SyncError::Failed {
                message: format!("{e:#}"),
            })
    }

    /// Take the engine out of use; the next pass rebuilds it.
    pub fn drop_engine(&self) {
        self.inner.drop_engine();
    }

    pub fn has_engine(&self) -> bool {
        self.inner.has_engine()
    }

    /// The installed engine's key (blob paths outside a pass).
    pub fn crypto(&self) -> Option<Arc<SyncCrypto>> {
        ensure_crypto(&self.inner)
    }

    /// Publish now without the pass flow (a join's terminal flush).
    pub fn publish(&self) -> Result<(), SyncError> {
        let mut guard = self
            .inner
            .slot()
            .lock()
            .map_err(|_| SyncError::Unavailable)?;
        match guard.as_mut() {
            Some(engine) => engine.publish().map_err(|e| SyncError::Failed {
                message: format!("{e:#}"),
            }),
            None => Ok(()),
        }
    }
}

fn ensure_crypto(pass: &core::sync_pass::SyncPass) -> Option<Arc<SyncCrypto>> {
    let guard = pass.slot().lock().ok()?;
    guard.as_ref()?.crypto().cloned().map(wrap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync_keys::{SyncKeyStorage, SyncRecords};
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

    #[derive(Default)]
    struct CountingHooks(Mutex<u32>);

    impl SyncPassHooks for CountingHooks {
        fn before_publish(&self, cloud_dir: String, _crypto: Arc<SyncCrypto>) {
            assert!(Path::new(&cloud_dir).is_dir());
            *self.0.lock().unwrap() += 1;
        }
    }

    #[test]
    fn a_bootstrapped_device_publishes_and_calls_the_hook() {
        let dir = tempfile::tempdir().unwrap();
        let cloud = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("chatshell.sqlite").display().to_string();
        let store = crate::store::open_chat_shell_store(db_path.clone()).unwrap();
        let keys = Arc::new(ContentKeys::new(
            Arc::new(Memory::default()),
            dir.path().join("chain.bin").display().to_string(),
        ));
        let driver = SyncDriver::new(
            store,
            keys.clone(),
            db_path,
            dir.path().join("stage").display().to_string(),
        );
        let cloud_dir = cloud.path().display().to_string();
        assert!(matches!(
            driver.run(cloud_dir.clone(), None, SyncPassMode::Auto, None),
            SyncPassStatus::Disabled
        ));

        keys.bootstrap("ffi driver passphrase".into()).unwrap();
        let hooks = Arc::new(CountingHooks::default());
        let status = driver.run(
            cloud_dir.clone(),
            None,
            SyncPassMode::Manual,
            Some(hooks.clone()),
        );
        assert!(
            matches!(status, SyncPassStatus::Synced { .. }),
            "{status:?}"
        );
        assert_eq!(*hooks.0.lock().unwrap(), 1);
        assert!(driver.has_engine() && driver.crypto().is_some());
        assert!(
            core::sync_keys::has_artifact(Some(cloud.path())),
            "the first pass publishes the group's artifact"
        );
    }
}
