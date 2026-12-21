//! Content-key policy shared by every sync host (ADR 04 §3, §7): the graded
//! acquisition ladder, the wrong-passphrase budget, and the onboarding
//! re-ask budget. Hosts own storage (settings files, UserDefaults,
//! SharedPreferences, keychains) and feed the values in.

use std::path::Path;

use crate::sync_crypto::{SyncCrypto, parse_synchronizable_item, read_artifact_header};

/// Wrong-passphrase attempts allowed per window.
pub const MAX_UNLOCK_ATTEMPTS: u32 = 5;
/// Length of the wrong-passphrase window (seconds).
pub const UNLOCK_WINDOW_SECS: i64 = 10 * 60;
/// How many times onboarding is offered before it becomes a settings item.
pub const ONBOARDING_ASKS: u32 = 2;

/// What the acquisition ladder found for this device right now.
#[derive(Debug)]
pub enum KeyResolution {
    /// A usable crypto state: ready to construct the engine.
    Ready(SyncCrypto),
    /// No artifact and no key: the sync group must be bootstrapped.
    NeedBootstrap,
    /// An artifact exists but no rung produced a key: ask for the
    /// passphrase (non-blocking).
    NeedPassphrase,
}

/// Inputs of the ladder, read from host storage.
#[derive(Debug, Clone, Copy)]
pub struct KeyLadder<'a> {
    /// The latch set when the artifact failed to unwrap under every held
    /// key: the ladder re-enters at the passphrase rung.
    pub needs_unlock: bool,
    /// The cloud artifact path; it may not exist yet.
    pub artifact_path: &'a Path,
    /// The synchronizable keychain item (Apple slot), when the host has one.
    pub keychain_item: Option<&'a str>,
    /// The device-local full-state cache (CK and wrapped slot).
    pub cached_state: Option<&'a [u8]>,
}

/// Run the graded acquisition ladder (ADR 04 §3 rule 2).
pub fn resolve_content_key(ladder: KeyLadder<'_>) -> KeyResolution {
    let has_artifact = ladder.artifact_path.is_file();
    let fallback = if has_artifact {
        KeyResolution::NeedPassphrase
    } else {
        KeyResolution::NeedBootstrap
    };
    if ladder.needs_unlock {
        // No artifact left (cloud data deleted): a fresh bootstrap is the
        // only coherent next step.
        return fallback;
    }

    let from_cache = || {
        ladder
            .cached_state
            .and_then(|bytes| SyncCrypto::decode_state(bytes).ok())
    };

    // Before the first artifact exists, the keychain rung is inert: a
    // keys-only state can neither pull (nothing there) nor publish (no slot
    // to adopt). The full-state cache written at bootstrap is the only
    // state that can mint the FIRST artifact, so it wins while the cloud is
    // empty (real-device finding 2026-08-28).
    if !has_artifact && let Some(crypto) = from_cache() {
        return KeyResolution::Ready(crypto);
    }

    // Rung 1: the synchronizable keychain item (`v1:<b64>`); adoption is
    // format-gated. A stale-but-v1 item installs a wrong-key engine whose
    // first pull fails Auth and re-enters at the passphrase rung.
    if let Some(ck) = ladder.keychain_item.and_then(parse_synchronizable_item) {
        return match SyncCrypto::from_keys(ck, None, true) {
            Ok(mut crypto) => {
                adopt_remote_slot(&mut crypto, ladder.artifact_path);
                KeyResolution::Ready(crypto)
            }
            Err(_) => KeyResolution::NeedPassphrase,
        };
    }

    // Rung 2: the locally cached full state. A cache holding the wrong key
    // fails the same Auth path as rung 1.
    if let Some(mut crypto) = from_cache() {
        adopt_remote_slot(&mut crypto, ladder.artifact_path);
        return KeyResolution::Ready(crypto);
    }

    // Rung 3 is time (sync triggers re-run the ladder silently); rung 4 is
    // the passphrase banner.
    fallback
}

/// Adopt the wrapped slot from the live artifact's header when this state
/// holds none yet. Slots are public ciphertext (ADR 04 §4).
pub fn adopt_remote_slot(crypto: &mut SyncCrypto, artifact_path: &Path) {
    if let Ok(header) = read_artifact_header(artifact_path) {
        crypto.adopt_slot_from(&header);
    }
}

/// Wrong-passphrase budget (ADR 04 §3 rule 3): at most
/// [`MAX_UNLOCK_ATTEMPTS`] per [`UNLOCK_WINDOW_SECS`] window.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UnlockAttempts {
    pub attempts: u32,
    /// Unix seconds the current window started; 0 without one.
    pub window_start: i64,
}

impl UnlockAttempts {
    /// Seconds to wait before the next attempt; `None` when one is allowed.
    pub fn retry_after(&self, now: i64) -> Option<i64> {
        if self.attempts < MAX_UNLOCK_ATTEMPTS {
            return None;
        }
        let elapsed = now.saturating_sub(self.window_start);
        (elapsed < UNLOCK_WINDOW_SECS).then(|| UNLOCK_WINDOW_SECS - elapsed)
    }

    /// Record one failed attempt. An expired window restarts the count.
    pub fn record_failure(&mut self, now: i64) {
        if self.attempts == 0 || now.saturating_sub(self.window_start) >= UNLOCK_WINDOW_SECS {
            self.attempts = 0;
            self.window_start = now;
        }
        self.attempts += 1;
    }
}

/// Whether the onboarding card is still within its re-ask budget.
pub fn needs_onboarding(onboarded: bool, declined_count: u32) -> bool {
    !onboarded && declined_count < ONBOARDING_ASKS
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync_crypto::{ArgonParams, encode_synchronizable_item};

    fn crypto() -> SyncCrypto {
        SyncCrypto::bootstrap_with_params("correct horse battery staple", ArgonParams::test())
            .unwrap()
    }

    fn ladder<'a>(path: &'a Path, item: Option<&'a str>, cache: Option<&'a [u8]>) -> KeyLadder<'a> {
        KeyLadder {
            needs_unlock: false,
            artifact_path: path,
            keychain_item: item,
            cached_state: cache,
        }
    }

    /// Regression (real device, 2026-08-28): the bootstrap device holds its
    /// own key both in the keychain item and in the cache. Before the first
    /// artifact the keys-only item must not shadow the cache, or the device
    /// can never build a header for its first publish ("no wrapped slot").
    #[test]
    fn before_the_first_artifact_the_resolved_key_can_publish() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("snapshot.db.enc");
        let bootstrapped = crypto();
        let state = bootstrapped.encode_state();
        let item = bootstrapped.synchronizable_item_value();

        let KeyResolution::Ready(resolved) =
            resolve_content_key(ladder(&path, Some(&item), Some(&state)))
        else {
            panic!("expected Ready");
        };
        assert_eq!(resolved.current_key(), bootstrapped.current_key());
        assert!(resolved.build_header("1:test-device", 1).is_ok());
    }

    #[test]
    fn empty_ladder_bootstraps_or_asks_for_the_passphrase() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("snapshot.db.enc");
        assert!(matches!(
            resolve_content_key(ladder(&path, None, None)),
            KeyResolution::NeedBootstrap
        ));
        std::fs::write(&path, b"x").unwrap();
        assert!(matches!(
            resolve_content_key(ladder(&path, None, None)),
            KeyResolution::NeedPassphrase
        ));
    }

    #[test]
    fn latch_short_circuits_every_rung() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("snapshot.db.enc");
        std::fs::write(&path, b"x").unwrap();
        let state = crypto().encode_state();
        let l = KeyLadder {
            needs_unlock: true,
            ..ladder(&path, None, Some(&state))
        };
        assert!(matches!(
            resolve_content_key(l),
            KeyResolution::NeedPassphrase
        ));
    }

    #[test]
    fn cache_wins_before_the_first_artifact_and_item_after() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("snapshot.db.enc");
        let cached = crypto();
        let state = cached.encode_state();
        let other = crypto();
        let item = encode_synchronizable_item(other.current_key());

        // No artifact: the cache (with its slot) wins over the item.
        match resolve_content_key(ladder(&path, Some(&item), Some(&state))) {
            KeyResolution::Ready(c) => assert_eq!(c.current_key(), cached.current_key()),
            other => panic!("expected Ready, got {other:?}"),
        }
        // Artifact present: the keychain item is rung 1.
        std::fs::write(&path, b"x").unwrap();
        match resolve_content_key(ladder(&path, Some(&item), Some(&state))) {
            KeyResolution::Ready(c) => assert_eq!(c.current_key(), other.current_key()),
            other => panic!("expected Ready, got {other:?}"),
        }
        // A legacy item never parses; the cache answers.
        match resolve_content_key(ladder(&path, Some("bm90LWEta2V5"), Some(&state))) {
            KeyResolution::Ready(c) => assert_eq!(c.current_key(), cached.current_key()),
            other => panic!("expected Ready, got {other:?}"),
        }
    }

    #[test]
    fn unlock_budget_windows() {
        let mut a = UnlockAttempts::default();
        for _ in 0..MAX_UNLOCK_ATTEMPTS {
            assert_eq!(a.retry_after(1_000), None);
            a.record_failure(1_000);
        }
        assert_eq!(a.retry_after(1_000), Some(UNLOCK_WINDOW_SECS));
        assert_eq!(a.retry_after(1_000 + 60), Some(UNLOCK_WINDOW_SECS - 60));
        assert_eq!(a.retry_after(1_000 + UNLOCK_WINDOW_SECS), None);
        // A failure after the window restarts the count from one.
        a.record_failure(1_000 + UNLOCK_WINDOW_SECS);
        assert_eq!(a.attempts, 1);
        assert_eq!(a.retry_after(1_000 + UNLOCK_WINDOW_SECS), None);
    }

    #[test]
    fn onboarding_budget() {
        assert!(needs_onboarding(false, 0));
        assert!(needs_onboarding(false, 1));
        assert!(!needs_onboarding(false, 2));
        assert!(!needs_onboarding(true, 0));
    }
}
