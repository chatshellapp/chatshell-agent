//! Snapshot sync engine (ADR 01).

use super::*;
use chatshell_agent_core as core;

// ---------------------------------------------------------------------------
// Snapshot sync (ADR 01). The engine runs on the caller's database file
// through a dedicated side connection; the host keeps its own async access.
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum SyncError {
    #[error("{message}")]
    Failed { message: String },
    /// The cloud artifact rejected this device's key material (wrong or
    /// missing content key — sync group reset elsewhere, rotation we never
    /// learned). Hosts drop the engine and re-enter the acquisition ladder
    /// at the passphrase rung (ADR 04 §3 rule 2) — never an error loop.
    #[error("content key rejected: {message}")]
    KeyMaterial { message: String },
    #[error("sync engine unavailable (poisoned lock)")]
    Unavailable,
}

#[derive(Debug, Clone, uniffi::Record)]
pub struct SyncOutcome {
    pub action: String,
    pub rows_merged: u64,
    pub republished: bool,
}

/// Map an engine error, preserving the key-material classification that
/// core's typed `SyncCryptoError` carries through anyhow.
fn classify_sync_error(e: anyhow::Error) -> SyncError {
    if let Some(core_err) = e.downcast_ref::<core::sync_crypto::SyncCryptoError>()
        && matches!(core_err, core::sync_crypto::SyncCryptoError::Auth)
    {
        return SyncError::KeyMaterial {
            message: format!("{e:#}"),
        };
    }
    SyncError::Failed {
        message: format!("{e:#}"),
    }
}

impl From<core::sync::SyncOutcome> for SyncOutcome {
    fn from(outcome: core::sync::SyncOutcome) -> Self {
        Self {
            action: outcome.action,
            rows_merged: outcome.rows_merged as u64,
            republished: outcome.republished,
        }
    }
}

/// The canonical sync schema as one idempotent SQL batch (CREATE TABLE IF
/// NOT EXISTS, parents-first). Clients whose schema predates the shared
/// registry apply this in their own migration tooling (e.g. GRDB on iOS) so
/// every device carries the same table/column shape for snapshot merging.
#[uniffi::export]
pub fn current_sync_schema_sql() -> String {
    core::sync_schema::SYNC_SCHEMA_SQL.to_string()
}

#[derive(uniffi::Object)]
pub struct SyncEngine {
    inner: std::sync::Mutex<core::sync::SyncEngine>,
}

#[uniffi::export]
impl SyncEngine {
    /// Open a sync side connection. `cloud_dir` must already exist (the
    /// device that owns the iCloud container provisions it). `cache_dir` is
    /// the app-private staging directory for decrypted snapshots — never a
    /// shared temp dir (ADR 04 §1). `crypto` enables encrypted transport;
    /// `None` keeps the legacy plaintext artifacts (debug staging only).
    #[uniffi::constructor]
    pub fn new(
        db_path: String,
        cloud_dir: String,
        cache_dir: String,
        crypto: Option<std::sync::Arc<SyncCrypto>>,
    ) -> Result<Self, SyncError> {
        let engine = core::sync::SyncEngine::new(
            std::path::Path::new(&db_path),
            std::path::PathBuf::from(cloud_dir),
            std::path::PathBuf::from(cache_dir),
            crypto.map(|c| c.inner.lock().expect("crypto lock").clone()),
        )
        .map_err(|e| SyncError::Failed {
            message: e.to_string(),
        })?;
        Ok(Self {
            inner: std::sync::Mutex::new(engine),
        })
    }

    /// Publish the current state to the cloud snapshot.
    pub fn publish(&self) -> Result<(), SyncError> {
        self.inner
            .lock()
            .map_err(|_| SyncError::Unavailable)?
            .publish()
            .map_err(classify_sync_error)
    }

    /// Manual escape hatch: publish unconditionally WITH a version bump,
    /// even when the engine believes everything is up-to-date (the
    /// counter-strand rescue — see the core `force_publish` docs).
    pub fn force_publish(&self) -> Result<(), SyncError> {
        self.inner
            .lock()
            .map_err(|_| SyncError::Unavailable)?
            .force_publish()
            .map_err(classify_sync_error)
    }

    /// One sync pass: merge remote changes, then republish when needed.
    pub fn sync_now(&self) -> Result<SyncOutcome, SyncError> {
        self.inner
            .lock()
            .map_err(|_| SyncError::Unavailable)?
            .sync_now()
            .map(Into::into)
            .map_err(classify_sync_error)
    }

    /// One user-triggered pass (Settings -> Sync Now): same as `sync_now`
    /// except the flush ignores the publish throttle, so same-session
    /// writes ship immediately.
    pub fn sync_now_manual(&self) -> Result<SyncOutcome, SyncError> {
        self.inner
            .lock()
            .map_err(|_| SyncError::Unavailable)?
            .sync_now_manual()
            .map(Into::into)
            .map_err(classify_sync_error)
    }

    /// The engine's current crypto state (may have adopted its slot from a
    /// remote header), serialized for the device-local cache file in the
    /// same full-state format `from_chain` decodes. `None` when this
    /// engine does not encrypt.
    pub fn sync_crypto_chain(&self) -> Option<Vec<u8>> {
        self.inner
            .lock()
            .ok()
            .and_then(|engine| engine.crypto().map(|c| c.encode_state()))
    }
}
