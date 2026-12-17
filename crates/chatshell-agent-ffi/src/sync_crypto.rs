//! Transport encryption for sync (ADR 04).

use chatshell_agent_core as core;

// ---------------------------------------------------------------------------
// Transport encryption (ADR 04). One cryptographic implementation shared by
// every platform; the host owns Keychain access and file IO.
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum SyncCryptoError {
    #[error("{message}")]
    Failed { message: String },
    #[error("artifact is corrupt or foreign: {message}")]
    Corrupt { message: String },
    #[error("unsupported transport format version {version}")]
    UnsupportedFormat { version: u16 },
    #[error("decryption failed (wrong key or tampered data)")]
    Auth,
    #[error("wrong passphrase")]
    WrongPassphrase,
}

impl From<core::sync_crypto::SyncCryptoError> for SyncCryptoError {
    fn from(e: core::sync_crypto::SyncCryptoError) -> Self {
        match e {
            core::sync_crypto::SyncCryptoError::Corrupt(m) => {
                SyncCryptoError::Corrupt { message: m }
            }
            core::sync_crypto::SyncCryptoError::UnsupportedFormat(v) => {
                SyncCryptoError::UnsupportedFormat { version: v }
            }
            core::sync_crypto::SyncCryptoError::Auth => SyncCryptoError::Auth,
            core::sync_crypto::SyncCryptoError::InvalidPassphrase(m) => {
                SyncCryptoError::Failed { message: m }
            }
            // Doc contract of `unlock_from_artifact`: a wrong passphrase is
            // typed, not collapsed into `Failed` (which hosts treat as a
            // generic error and cannot rate-limit on).
            core::sync_crypto::SyncCryptoError::WrongPassphrase => SyncCryptoError::WrongPassphrase,
            other => SyncCryptoError::Failed {
                message: other.to_string(),
            },
        }
    }
}

/// Generate a high-entropy diceware-style sync passphrase (shown once with
/// save guidance; never stored by the app — ADR 04 §3).
#[uniffi::export]
pub fn generate_sync_passphrase() -> String {
    core::sync_crypto::generate_passphrase()
}

/// Serialize a single-key crypto state (Keychain adoption: the item holds
/// only the CK). Keeps the cache format owned by Rust.
#[uniffi::export]
pub fn sync_chain_from_single_key(key_b64: String) -> Result<Vec<u8>, SyncCryptoError> {
    use base64::{Engine as _, engine::general_purpose};
    let key: [u8; core::sync_crypto::CK_LEN] = general_purpose::STANDARD
        .decode(key_b64)
        .map_err(|_| SyncCryptoError::Failed {
            message: "content key must be base64 of 32 bytes".into(),
        })?
        .try_into()
        .map_err(|_| SyncCryptoError::Failed {
            message: "content key must be base64 of 32 bytes".into(),
        })?;
    let crypto = core::sync_crypto::SyncCrypto::from_keys(key, None, true)?;
    Ok(crypto.encode_state())
}

/// Parsed Apple-slot synchronizable-item value: the raw CK. `None` for
/// legacy bare-base64 values, rotation-era versions, and anything
/// malformed — hosts treat `None` as "no item" (ladder rung 1 miss).
#[derive(Debug, Clone, uniffi::Record)]
pub struct SyncSynchronizableItem {
    pub key_b64: String,
}

/// Parse a synchronizable-item value (`v1:<base64 key>`).
#[uniffi::export]
pub fn parse_synchronizable_item(value: String) -> Option<SyncSynchronizableItem> {
    use base64::{Engine as _, engine::general_purpose};
    let key = core::sync_crypto::parse_synchronizable_item(&value)?;
    Some(SyncSynchronizableItem {
        key_b64: general_purpose::STANDARD.encode(key),
    })
}

/// Decrypt + decompress an encrypted snapshot artifact into a plain SQLite
/// file (diagnostics/verification; the payload must be readable with the
/// given full-state chain).
#[uniffi::export]
pub fn decrypt_snapshot_artifact(
    artifact_path: String,
    chain: Vec<u8>,
    output_path: String,
) -> Result<(), SyncCryptoError> {
    let state = core::sync_crypto::SyncCrypto::decode_state(&chain)?;
    let artifact = std::fs::read(&artifact_path).map_err(|e| SyncCryptoError::Failed {
        message: format!("read artifact: {e}"),
    })?;
    let (header, payload) = core::sync_crypto::split_artifact(&artifact)?;
    let zst = core::sync_crypto::decrypt_snapshot_payload(
        state.current_key(),
        &header.payload_salt,
        payload,
    )?;
    let plain = zstd::stream::decode_all(&zst[..]).map_err(|e| SyncCryptoError::Failed {
        message: format!("zstd: {e}"),
    })?;
    std::fs::write(&output_path, plain).map_err(|e| SyncCryptoError::Failed {
        message: format!("write: {e}"),
    })?;
    Ok(())
}

/// Plaintext header of an encrypted artifact, minus the slot payloads
/// (hosts never need raw slot bytes — `SyncCrypto.from_chain` re-carries
/// them from the artifact path itself).
#[derive(Debug, Clone, uniffi::Record)]
pub struct ArtifactHeaderInfo {
    pub sync_version: String,
    pub schema_version: u64,
    pub key_version: u32,
    pub icloud_slot: bool,
}

#[uniffi::export]
pub fn read_artifact_header_info(path: String) -> Result<ArtifactHeaderInfo, SyncCryptoError> {
    let header = core::sync_crypto::read_artifact_header(std::path::Path::new(&path))?;
    Ok(ArtifactHeaderInfo {
        sync_version: header.sync_version,
        schema_version: header.schema_version,
        key_version: header.key_version,
        icloud_slot: header.icloud_slot,
    })
}

/// Transport-encryption state for one sync group: the content key plus the
/// Argon2id slot wrapping it under the group passphrase. Hosts keep the
/// state in their own cache (`chain_bytes`) and the CK in a dedicated
/// iCloud Keychain synchronizable item (`synchronizable_item_value`).
#[derive(uniffi::Object)]
pub struct SyncCrypto {
    pub(crate) inner: std::sync::Mutex<core::sync_crypto::SyncCrypto>,
}

#[uniffi::export]
impl SyncCrypto {
    /// First device of a sync group: mint a content key and wrap it under
    /// the group passphrase (required even on Apple platforms so the
    /// fallback exists when the Keychain slot fails — ADR 04 §3 rule 1).
    #[uniffi::constructor]
    pub fn bootstrap(passphrase: String) -> Result<Self, SyncCryptoError> {
        let inner = core::sync_crypto::SyncCrypto::bootstrap(&passphrase)?;
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
        })
    }

    /// Rebuild from the device-local state cache (CK AND wrapped slot —
    /// the bootstrap device needs its slot to publish the FIRST artifact
    /// when no artifact exists to adopt one from; real-device finding
    /// 2026-08-27). When `artifact_path` points at an existing remote
    /// artifact and this state holds no slot yet, the slot is adopted from
    /// it; a missing artifact is not an error — the first device publishes
    /// before one exists.
    #[uniffi::constructor]
    pub fn from_chain(
        chain: Vec<u8>,
        artifact_path: Option<String>,
    ) -> Result<Self, SyncCryptoError> {
        let mut inner = core::sync_crypto::SyncCrypto::decode_state(&chain)?;
        if let Some(path) = artifact_path.as_deref().filter(|p| !p.is_empty())
            && let Ok(header) = core::sync_crypto::read_artifact_header(std::path::Path::new(path))
        {
            inner.adopt_slot_from(&header);
        }
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
        })
    }

    /// Publishability predicate: build the publish header from the current
    /// state and discard it (the engine builds the real header internally).
    /// Fails with `BadChain("no wrapped slot …")` when this device holds no
    /// wrapped slot — with no remote artifact there is nothing to adopt a
    /// slot from, so a keys-only device cannot publish the FIRST artifact
    /// (real-device finding 2026-08-28; the ladder's cache-first rule
    /// prevents exactly this).
    pub fn build_header(
        &self,
        sync_version: String,
        schema_version: u64,
    ) -> Result<(), SyncCryptoError> {
        self.inner
            .lock()
            .expect("crypto lock")
            .build_header(&sync_version, schema_version)?;
        Ok(())
    }

    /// Passphrase rung: unwrap the remote artifact's single slot into the
    /// CK. A wrong passphrase fails typed as `WrongPassphrase`.
    #[uniffi::constructor]
    pub fn unlock_from_artifact(
        artifact_path: String,
        passphrase: String,
    ) -> Result<Self, SyncCryptoError> {
        let header = core::sync_crypto::read_artifact_header(std::path::Path::new(&artifact_path))?;
        let inner = core::sync_crypto::SyncCrypto::from_passphrase(&header, &passphrase, true)?;
        Ok(Self {
            inner: std::sync::Mutex::new(inner),
        })
    }

    /// Serialized full state (CK AND wrapped slot) for the device-local
    /// cache file.
    pub fn chain_bytes(&self) -> Vec<u8> {
        self.inner.lock().expect("crypto lock").encode_state()
    }

    /// Value for the Apple-slot synchronizable item (`v1:<base64 CK>`).
    pub fn synchronizable_item_value(&self) -> String {
        self.inner
            .lock()
            .expect("crypto lock")
            .synchronizable_item_value()
    }

    /// Encrypt attachment bytes for the blob sidecar (`BlobStore` stays
    /// IO-only; this is the single crypto implementation).
    pub fn encrypt_blob(
        &self,
        digest_hex: String,
        plaintext: Vec<u8>,
    ) -> Result<Vec<u8>, SyncCryptoError> {
        self.inner
            .lock()
            .expect("crypto lock")
            .encrypt_blob(&digest_hex, &plaintext)
            .map_err(Into::into)
    }

    /// Decrypt a blob sidecar (verifies the content hash after decrypt).
    pub fn decrypt_blob(
        &self,
        digest_hex: String,
        ciphertext: Vec<u8>,
    ) -> Result<Vec<u8>, SyncCryptoError> {
        self.inner
            .lock()
            .expect("crypto lock")
            .decrypt_blob(&digest_hex, &ciphertext)
            .map_err(Into::into)
    }
}

/// What the content-key acquisition ladder found (ADR 04 §3 rule 2).
#[derive(uniffi::Enum)]
pub enum ContentKeyResolution {
    Ready { crypto: std::sync::Arc<SyncCrypto> },
    NeedBootstrap,
    NeedPassphrase,
}

/// Run the shared acquisition ladder. `artifact_path` is the cloud
/// artifact's path (it may not exist yet); `keychain_item` is the Apple
/// synchronizable item value; `cached_chain` the device-local full state.
#[uniffi::export]
pub fn resolve_sync_content_key(
    needs_unlock: bool,
    artifact_path: String,
    keychain_item: Option<String>,
    cached_chain: Option<Vec<u8>>,
) -> ContentKeyResolution {
    use core::sync_key::{KeyLadder, KeyResolution, resolve_content_key};
    match resolve_content_key(KeyLadder {
        needs_unlock,
        artifact_path: std::path::Path::new(&artifact_path),
        keychain_item: keychain_item.as_deref(),
        cached_state: cached_chain.as_deref(),
    }) {
        KeyResolution::Ready(inner) => ContentKeyResolution::Ready {
            crypto: std::sync::Arc::new(SyncCrypto {
                inner: std::sync::Mutex::new(inner),
            }),
        },
        KeyResolution::NeedBootstrap => ContentKeyResolution::NeedBootstrap,
        KeyResolution::NeedPassphrase => ContentKeyResolution::NeedPassphrase,
    }
}

/// Wrong-passphrase budget state the host persists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct SyncUnlockAttempts {
    pub attempts: u32,
    /// Unix seconds the current window started; 0 without one.
    pub window_start: i64,
}

impl From<SyncUnlockAttempts> for core::sync_key::UnlockAttempts {
    fn from(a: SyncUnlockAttempts) -> Self {
        Self {
            attempts: a.attempts,
            window_start: a.window_start,
        }
    }
}

/// Seconds to wait before the next unlock attempt; `None` when allowed.
#[uniffi::export]
pub fn sync_unlock_retry_after(state: SyncUnlockAttempts, now_secs: i64) -> Option<i64> {
    core::sync_key::UnlockAttempts::from(state).retry_after(now_secs)
}

/// The budget after one more failed attempt.
#[uniffi::export]
pub fn sync_record_unlock_failure(state: SyncUnlockAttempts, now_secs: i64) -> SyncUnlockAttempts {
    let mut a = core::sync_key::UnlockAttempts::from(state);
    a.record_failure(now_secs);
    SyncUnlockAttempts {
        attempts: a.attempts,
        window_start: a.window_start,
    }
}

/// Whether the onboarding card is still within its re-ask budget.
#[uniffi::export]
pub fn sync_needs_onboarding(onboarded: bool, declined_count: u32) -> bool {
    core::sync_key::needs_onboarding(onboarded, declined_count)
}
