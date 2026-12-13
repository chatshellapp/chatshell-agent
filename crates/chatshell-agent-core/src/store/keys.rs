//! The master key that seals secrets stored in the database (provider API
//! keys, MCP credentials): `base64(nonce ‖ AES-256-GCM ciphertext)`, the
//! format owned by [`crate::crypto`].
//!
//! Hosts resolve the key from their secure storage (desktop: the OS
//! keychain; mobile: Keychain / Keystore) and [`install`] it before the
//! store reads or writes a secret. A host whose secure storage is
//! unavailable installs an ephemeral key and reports it, so secrets work
//! for the run of the app but are not kept. A previous-generation key may
//! ride along as a decrypt fallback until the host's repair pass re-seals
//! every row under the current key.

use std::collections::HashMap;
use std::sync::{LazyLock, RwLock};

use anyhow::Result;

static CURRENT: RwLock<Option<[u8; 32]>> = RwLock::new(None);
static PREVIOUS: RwLock<Option<[u8; 32]>> = RwLock::new(None);
static SECURE_STORAGE: RwLock<bool> = RwLock::new(false);

/// API keys held in memory when secure storage is unavailable, by provider id.
static EPHEMERAL_API_KEYS: LazyLock<RwLock<HashMap<String, String>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Install the resolved keys. `secure_storage` says whether they come from
/// (and secrets persist through) the host's secure storage.
pub fn install(current: [u8; 32], previous: Option<[u8; 32]>, secure_storage: bool) {
    *CURRENT.write().unwrap() = Some(current);
    *PREVIOUS.write().unwrap() = previous;
    *SECURE_STORAGE.write().unwrap() = secure_storage;
}

/// Whether a key is installed.
pub fn is_installed() -> bool {
    CURRENT.read().unwrap().is_some()
}

/// The current key; tests run with a fixed one unless they set their own.
fn current_key() -> Result<[u8; 32]> {
    if cfg!(test) {
        let mut current = CURRENT.write().unwrap();
        if current.is_none() {
            *current = Some([0x5a; 32]);
            *SECURE_STORAGE.write().unwrap() = true;
        }
    }
    (*CURRENT.read().unwrap()).ok_or_else(|| {
        anyhow::anyhow!("Encryption key not installed: the host must install it before use")
    })
}

/// The current key, for a host that exports it to its other devices.
pub fn current() -> Result<[u8; 32]> {
    current_key()
}

/// Whether secrets persist through the host's secure storage.
pub fn is_keychain_available() -> bool {
    *SECURE_STORAGE.read().unwrap()
}

/// Whether a previous-generation key is held as a decrypt fallback.
pub fn has_previous_key() -> bool {
    PREVIOUS.read().unwrap().is_some()
}

/// Drop the previous-key fallback (the repair pass re-sealed every row).
/// The host also removes it from its secure storage.
pub fn clear_previous_key() {
    *PREVIOUS.write().unwrap() = None;
}

/// Seal `plaintext` under the current key.
pub fn encrypt(plaintext: &str) -> Result<String> {
    crate::crypto::encrypt(&current_key()?, plaintext)
}

/// Open a sealed value, falling back to the previous key when the current
/// one does not open it (rows sealed before an adoption).
pub fn decrypt(encrypted: &str) -> Result<String> {
    let current = current_key()?;
    match crate::crypto::decrypt(&current, encrypted) {
        Ok(plaintext) => Ok(plaintext),
        Err(current_err) => {
            let previous = *PREVIOUS.read().unwrap();
            match previous.map(|key| crate::crypto::decrypt(&key, encrypted)) {
                Some(Ok(plaintext)) => Ok(plaintext),
                _ => Err(current_err),
            }
        }
    }
}

/// Open with the current key only (the repair pass tells re-sealed rows
/// apart this way).
pub fn decrypt_current_only(encrypted: &str) -> Result<String> {
    crate::crypto::decrypt(&current_key()?, encrypted)
}

/// Hold an API key in memory (secure storage unavailable).
pub fn cache_api_key(provider_id: &str, api_key: &str) {
    EPHEMERAL_API_KEYS
        .write()
        .unwrap()
        .insert(provider_id.to_string(), api_key.to_string());
    tracing::info!("🔐 [keys] Cached API key in memory for provider: {provider_id}");
}

pub fn get_cached_api_key(provider_id: &str) -> Option<String> {
    EPHEMERAL_API_KEYS.read().unwrap().get(provider_id).cloned()
}

pub fn remove_cached_api_key(provider_id: &str) {
    EPHEMERAL_API_KEYS.write().unwrap().remove(provider_id);
}

/// Serializes tests that read or write the process-global keys: a key swap
/// between one test's `encrypt` and its decrypt assertion corrupts it.
/// Hold the guard for the whole test body.
pub fn keys_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static GUARD: std::sync::Mutex<()> = std::sync::Mutex::new(());
    GUARD.lock().unwrap_or_else(|e| e.into_inner())
}

/// Test seam: install explicit key material. Hold [`keys_test_guard`].
pub fn set_keys_for_tests(current: [u8; 32], previous: Option<[u8; 32]>) {
    install(current, previous, true);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_previous_key_opens_rows_sealed_before_an_adoption() {
        let _guard = keys_test_guard();
        let old = crate::crypto::generate_master_key();
        let new = crate::crypto::generate_master_key();
        set_keys_for_tests(old, None);
        let sealed_old = encrypt("sk-old").unwrap();

        set_keys_for_tests(new, Some(old));
        assert_eq!(decrypt(&sealed_old).unwrap(), "sk-old");
        assert!(decrypt_current_only(&sealed_old).is_err());
        let sealed_new = encrypt("sk-new").unwrap();
        assert_eq!(decrypt_current_only(&sealed_new).unwrap(), "sk-new");

        clear_previous_key();
        assert!(!has_previous_key());
        assert!(decrypt(&sealed_old).is_err());
    }

    #[test]
    fn api_keys_can_live_in_memory() {
        cache_api_key("p-mem", "sk-1");
        assert_eq!(get_cached_api_key("p-mem").as_deref(), Some("sk-1"));
        remove_cached_api_key("p-mem");
        assert!(get_cached_api_key("p-mem").is_none());
    }
}
