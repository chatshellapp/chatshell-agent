//! One snapshot-sync pass, shared by every host (ADR 01, ADR 02, ADR 04).
//!
//! [`SyncPass`] holds the process-lifetime engine slot and runs the pass
//! body every app used to write itself: gate on enablement, resolve the
//! content key through the ladder, build the engine once, ship blobs before
//! any snapshot can reference them, sync (or force-publish), cache the
//! engine's refreshed key state, reconcile the search index after a merge,
//! and classify failures: a rejected key drops the engine and latches the
//! passphrase rung, a missing first artifact is time rather than failure,
//! anything else is recorded for Settings.
//!
//! Hosts keep where the cloud dir is (iCloud container, sync folder, SAF
//! mirror), extra uploads ([`PassHooks`]), and what to tell the UI.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures::future::BoxFuture;

use crate::blob_sync;
use crate::store::Database;
use crate::sync::{SyncEngine, SyncOutcome};
use crate::sync_crypto::{CK_LEN, SyncCryptoError};
use crate::sync_key::KeyResolution;
use crate::sync_keys::{ContentKeys, has_artifact};

/// The process-lifetime engine. One engine per process: an engine built per
/// pass would absorb earlier pool writes into its dirty baseline and never
/// ship them.
pub type EngineSlot = Arc<Mutex<Option<SyncEngine>>>;

/// What kind of pass to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassMode {
    /// A scheduled or event-driven pass (publish throttled).
    Auto,
    /// User-triggered (Sync Now) or a session boundary: the publish
    /// throttle is bypassed so same-session writes ship now.
    Manual,
    /// Escape hatch: publish unconditionally with a version bump.
    Force,
}

/// Which key step a stopped pass is waiting on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyNeed {
    /// No group yet: onboarding (bootstrap) owns the next step.
    Bootstrap,
    /// A group exists but no held key opens it: ask for the passphrase.
    Passphrase,
}

/// How a pass ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PassStatus {
    /// Sync is off on this device.
    Disabled,
    /// The ladder yielded no key. `has_artifact` tells "nothing published
    /// yet" (wait) from "locked" (ask).
    NeedKey { need: KeyNeed, has_artifact: bool },
    /// The pass ran. A forced publish reports action `force-published`.
    Synced(SyncOutcome),
    /// The cloud artifact rejected the held key: the engine was dropped and
    /// the passphrase rung latched.
    KeyRejected,
    /// No artifact reached the cloud dir yet: key material or the first
    /// snapshot is still propagating. Not recorded as a failure.
    Deferred(String),
    /// Anything else; recorded as the last pass error.
    Failed(String),
}

/// Action reported for a forced publish.
pub const FORCE_PUBLISHED: &str = "force-published";

/// Host work inside a pass.
pub trait PassHooks: Send + Sync {
    /// Ship host-specific blobs (skill files) before a snapshot can
    /// reference them. Attachments are uploaded by the pass itself.
    fn before_publish<'a>(
        &'a self,
        _cloud_dir: &'a Path,
        _key: &'a [u8; CK_LEN],
    ) -> BoxFuture<'a, ()> {
        Box::pin(async {})
    }
}

/// Hooks that do nothing.
pub struct NoHooks;
impl PassHooks for NoHooks {}

/// The shared pass driver.
#[derive(Clone)]
pub struct SyncPass {
    keys: ContentKeys,
    db_path: PathBuf,
    cache_dir: PathBuf,
    slot: EngineSlot,
}

fn is_key_rejection(err: &anyhow::Error) -> bool {
    matches!(
        err.downcast_ref::<SyncCryptoError>(),
        Some(SyncCryptoError::Auth)
    )
}

impl SyncPass {
    /// `cache_dir` is the app-private staging dir for decrypted snapshots
    /// (never a shared temp dir, ADR 04 §1).
    pub fn new(keys: ContentKeys, db_path: PathBuf, cache_dir: PathBuf) -> Self {
        Self::with_slot(keys, db_path, cache_dir, EngineSlot::default())
    }

    /// Share an engine slot the host already hands to other paths (blob
    /// fetches, the exit publish).
    pub fn with_slot(
        keys: ContentKeys,
        db_path: PathBuf,
        cache_dir: PathBuf,
        slot: EngineSlot,
    ) -> Self {
        Self {
            keys,
            db_path,
            cache_dir,
            slot,
        }
    }

    pub fn keys(&self) -> &ContentKeys {
        &self.keys
    }

    pub fn slot(&self) -> &EngineSlot {
        &self.slot
    }

    pub fn has_engine(&self) -> bool {
        self.slot.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    /// Take the engine out of use; the next pass builds it from the
    /// resolved key.
    pub fn drop_engine(&self) {
        if let Ok(mut guard) = self.slot.lock() {
            *guard = None;
        }
    }

    /// Install an engine for `cloud_dir` under `crypto`, replacing any
    /// other (after a bootstrap, an unlock, or a folder change).
    pub fn install(
        &self,
        cloud_dir: &Path,
        crypto: crate::sync_crypto::SyncCrypto,
    ) -> anyhow::Result<()> {
        std::fs::create_dir_all(&self.cache_dir)?;
        let engine = SyncEngine::new(
            &self.db_path,
            cloud_dir.to_path_buf(),
            self.cache_dir.clone(),
            Some(crypto),
        )?;
        *self
            .slot
            .lock()
            .map_err(|_| anyhow::anyhow!("sync engine poisoned"))? = Some(engine);
        Ok(())
    }

    /// Make sure an engine for `cloud_dir` exists, running the ladder when
    /// it does not. Blocking: the ladder reads the keychain and the
    /// artifact header.
    pub fn ensure_engine(&self, cloud_dir: &Path) -> Result<(), PassStatus> {
        let records = self.keys.records();
        if !records.enabled {
            return Err(PassStatus::Disabled);
        }
        if records.needs_unlock {
            // The latch outranks a running engine: its key was proven wrong
            // (here or by a peer's reset), and syncing or force-publishing
            // under it could overwrite the live group's snapshot.
            // Same answer as the ladder: with the cloud data gone, a fresh
            // bootstrap is the only coherent next step.
            self.drop_engine();
            let has_artifact = has_artifact(Some(cloud_dir));
            return Err(PassStatus::NeedKey {
                need: if has_artifact {
                    KeyNeed::Passphrase
                } else {
                    KeyNeed::Bootstrap
                },
                has_artifact,
            });
        }
        if let Ok(guard) = self.slot.lock()
            && let Some(engine) = guard.as_ref()
            && engine.cloud_dir() == cloud_dir
        {
            return Ok(());
        }
        let need = match self.keys.resolve(Some(cloud_dir)) {
            KeyResolution::Ready(crypto) => {
                return self
                    .install(cloud_dir, crypto)
                    .map_err(|err| PassStatus::Failed(format!("{err:#}")));
            }
            KeyResolution::NeedBootstrap => KeyNeed::Bootstrap,
            KeyResolution::NeedPassphrase => KeyNeed::Passphrase,
        };
        Err(PassStatus::NeedKey {
            need,
            has_artifact: has_artifact(Some(cloud_dir)),
        })
    }

    /// The installed engine's cloud dir and content key (what blob
    /// transfers need).
    pub fn blob_access(&self) -> Option<(PathBuf, [u8; CK_LEN])> {
        let guard = self.slot.lock().ok()?;
        let engine = guard.as_ref()?;
        Some((
            engine.cloud_dir().to_path_buf(),
            *engine.crypto()?.current_key(),
        ))
    }

    /// Run one pass against `cloud_dir`. `attachments_dir` resolves
    /// relative attachment paths for the blob upload; `None` skips it.
    pub async fn run(
        &self,
        db: &Database,
        cloud_dir: &Path,
        attachments_dir: Option<&Path>,
        mode: PassMode,
        hooks: &dyn PassHooks,
    ) -> PassStatus {
        let this = self.clone();
        let dir = cloud_dir.to_path_buf();
        let ensured = tokio::task::spawn_blocking(move || this.ensure_engine(&dir))
            .await
            .unwrap_or_else(|err| Err(PassStatus::Failed(format!("sync task failed: {err}"))));
        if let Err(status) = ensured {
            return status;
        }

        // Upload-before-publish (ADR 02): blobs land before any snapshot
        // that references them, so peers never see a dangling hash.
        if let Some((dir, key)) = self.blob_access() {
            let swept = blob_sync::sweep_stale_blob_temps(&dir);
            if swept > 0 {
                tracing::info!("Swept {swept} stale blob temp file(s) from the sync location");
            }
            if let Some(base) = attachments_dir
                && let Err(err) =
                    blob_sync::ensure_referenced_blobs_uploaded(db, &dir, base, &key).await
            {
                tracing::warn!("Attachment blob upload before sync failed: {err:#}");
            }
            hooks.before_publish(&dir, &key).await;
        }

        let slot = Arc::clone(&self.slot);
        let result = tokio::task::spawn_blocking(move || -> anyhow::Result<Option<SyncOutcome>> {
            let mut guard = slot
                .lock()
                .map_err(|_| anyhow::anyhow!("sync engine poisoned"))?;
            let Some(engine) = guard.as_mut() else {
                return Ok(None);
            };
            let outcome = match mode {
                PassMode::Auto => engine.sync_now()?,
                PassMode::Manual => engine.sync_now_manual()?,
                PassMode::Force => {
                    engine.force_publish()?;
                    SyncOutcome {
                        action: FORCE_PUBLISHED.to_string(),
                        rows_merged: 0,
                        republished: true,
                    }
                }
            };
            Ok(Some(outcome))
        })
        .await
        .unwrap_or_else(|err| Err(anyhow::anyhow!("sync task failed: {err}")));

        match result {
            // The engine was dropped meanwhile (disable, key swap).
            Ok(None) => PassStatus::Disabled,
            Ok(Some(outcome)) => {
                self.after_success(db, &outcome).await;
                PassStatus::Synced(outcome)
            }
            Err(err) => self.classify_failure(err, cloud_dir, mode),
        }
    }

    async fn after_success(&self, db: &Database, outcome: &SyncOutcome) {
        // The engine may have adopted the wrapped slot from the remote
        // header: cache the refreshed state so the next launch resolves
        // complete key material from the cache rung.
        let chain = self.slot.lock().ok().and_then(|g| {
            g.as_ref()
                .and_then(|e| e.crypto().map(|c| c.encode_state()))
        });
        if let Some(chain) = chain
            && let Err(err) = self.keys.persist_chain_bytes(&chain)
        {
            tracing::warn!("Failed to cache the content key after a pass: {err}");
        }
        self.keys.clear_pass_error();
        if outcome.rows_merged > 0 {
            tracing::info!("Sync merged {} rows", outcome.rows_merged);
            // Merged rows bypass the insert path that maintains the
            // search index.
            if let Err(err) = db.sync_fts_incremental().await {
                tracing::warn!("Search index reconcile after sync failed: {err:#}");
            }
        }
    }

    fn classify_failure(&self, err: anyhow::Error, cloud_dir: &Path, mode: PassMode) -> PassStatus {
        if is_key_rejection(&err) {
            tracing::warn!("Sync content key rejected by the cloud artifact: {err:#}");
            self.drop_engine();
            self.keys.enter_needs_unlock();
            return PassStatus::KeyRejected;
        }
        if mode != PassMode::Force && !has_artifact(Some(cloud_dir)) {
            // Nothing to pull and, on a keys-only state, nothing to publish
            // yet: time, not failure (latching it stranded the bootstrap
            // device behind a bogus error).
            tracing::info!("Sync pass deferred: no cloud artifact yet ({err:#})");
            return PassStatus::Deferred(format!("{err:#}"));
        }
        let message = format!("{err:#}");
        tracing::error!("Sync pass failed: {message}");
        self.keys.record_pass_error(&message);
        PassStatus::Failed(message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync_keys::{SyncKeyHost, SyncRecords};

    #[derive(Default)]
    struct Records(std::sync::Mutex<SyncRecords>);

    impl SyncKeyHost for Records {
        fn load_records(&self) -> SyncRecords {
            self.0.lock().unwrap().clone()
        }
        fn save_records(&self, records: &SyncRecords) {
            *self.0.lock().unwrap() = records.clone();
        }
    }

    struct Device {
        dir: tempfile::TempDir,
        db: Database,
        pass: SyncPass,
    }

    async fn device() -> Device {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("data.db");
        let db = Database::new(db_path.to_str().unwrap()).await.unwrap();
        let keys = ContentKeys::new(
            Arc::new(Records::default()),
            dir.path().join("sync-ck-chain.bin"),
        );
        let pass = SyncPass::new(keys, db_path, dir.path().join("stage"));
        Device { dir, db, pass }
    }

    async fn add_conversation(db: &Database, title: &str) {
        db.create_conversation(crate::store::models::CreateConversationRequest {
            id: None,
            title: title.to_string(),
        })
        .await
        .unwrap();
    }

    async fn titles(db: &Database) -> Vec<String> {
        let mut titles: Vec<String> = db
            .list_conversations()
            .await
            .unwrap()
            .into_iter()
            .map(|c| c.title)
            .collect();
        titles.sort();
        titles
    }

    async fn run(device: &Device, cloud: &Path, mode: PassMode) -> PassStatus {
        device
            .pass
            .run(&device.db, cloud, None, mode, &NoHooks)
            .await
    }

    #[tokio::test]
    async fn two_devices_converge_through_the_pass() {
        let cloud_dir = tempfile::tempdir().unwrap();
        let cloud = cloud_dir.path();
        let a = device().await;
        let b = device().await;

        assert_eq!(run(&a, cloud, PassMode::Auto).await, PassStatus::Disabled);

        a.pass.keys().update(|r| r.enabled = true);
        assert_eq!(
            run(&a, cloud, PassMode::Auto).await,
            PassStatus::NeedKey {
                need: KeyNeed::Bootstrap,
                has_artifact: false
            }
        );

        a.pass.keys().bootstrap("pass driver test phrase").unwrap();
        add_conversation(&a.db, "from a").await;
        assert!(matches!(
            run(&a, cloud, PassMode::Manual).await,
            PassStatus::Synced(_)
        ));
        assert!(has_artifact(Some(cloud)));

        // B is locked until it unlocks with the passphrase, then merges.
        b.pass.keys().update(|r| r.enabled = true);
        assert_eq!(
            run(&b, cloud, PassMode::Auto).await,
            PassStatus::NeedKey {
                need: KeyNeed::Passphrase,
                has_artifact: true
            }
        );
        b.pass
            .keys()
            .unlock_now(cloud, "pass driver test phrase")
            .unwrap();
        match run(&b, cloud, PassMode::Manual).await {
            PassStatus::Synced(outcome) => assert!(outcome.rows_merged > 0),
            other => panic!("expected Synced, got {other:?}"),
        }
        assert_eq!(titles(&b.db).await, vec!["from a".to_string()]);

        // Force publish reports its own action and stays healthy.
        match run(&b, cloud, PassMode::Force).await {
            PassStatus::Synced(outcome) => assert_eq!(outcome.action, FORCE_PUBLISHED),
            other => panic!("expected Synced, got {other:?}"),
        }
        assert!(b.pass.keys().records().last_pass_error.is_none());
        let _ = (a.dir, b.dir);
    }

    #[tokio::test]
    async fn a_foreign_group_rejects_the_key_and_latches_the_passphrase() {
        let cloud_dir = tempfile::tempdir().unwrap();
        let cloud = cloud_dir.path();
        let a = device().await;
        let b = device().await;
        a.pass.keys().bootstrap("first group passphrase").unwrap();
        assert!(matches!(
            run(&a, cloud, PassMode::Manual).await,
            PassStatus::Synced(_)
        ));

        // B holds another group's cached key: its first pull fails Auth.
        b.pass.keys().bootstrap("second group passphrase").unwrap();
        assert_eq!(
            run(&b, cloud, PassMode::Auto).await,
            PassStatus::KeyRejected
        );
        assert!(!b.pass.has_engine());
        assert!(b.pass.keys().records().needs_unlock);
        assert!(!b.pass.keys().chain_cache_path().exists());
    }

    #[tokio::test]
    async fn the_needs_unlock_latch_stops_a_running_engine() {
        let cloud_dir = tempfile::tempdir().unwrap();
        let cloud = cloud_dir.path();
        let a = device().await;
        a.pass.keys().bootstrap("latched group passphrase").unwrap();
        assert!(matches!(
            run(&a, cloud, PassMode::Manual).await,
            PassStatus::Synced(_)
        ));
        assert!(a.pass.has_engine());

        a.pass.keys().update(|r| r.needs_unlock = true);
        assert_eq!(
            run(&a, cloud, PassMode::Force).await,
            PassStatus::NeedKey {
                need: KeyNeed::Passphrase,
                has_artifact: true
            }
        );
        assert!(!a.pass.has_engine());
    }
}
