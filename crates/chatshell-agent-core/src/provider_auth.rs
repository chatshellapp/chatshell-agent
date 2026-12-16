//! OAuth sign-in for the providers used by signing in instead of with an
//! API key: ChatGPT (a ChatGPT subscription) and GitHub Copilot.
//!
//! rig's authenticators run the flows and refresh the tokens; this module
//! keeps what they store in the host's secure storage (the keychain on
//! Apple platforms and desktop, the Android Keystore), which the host
//! registers once at startup with [`set_credential_vault`]. Credentials are
//! per device and never synced.
//!
//! A sign-in reports what the user must do through a [`SignInPrompt`]: a
//! page to open, and for the device-code flow the code to enter there. The
//! host opens the page itself; rig never launches a browser.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock};

use rig::providers::auth::{AuthContext, AuthError, DeviceCodeHandler, StoreLock, TokenStore};
use rig::providers::{chatgpt, copilot};
use rig::wasm_compat::WasmBoxedFuture;

use crate::provider_catalog::{self, Backend};
use crate::types::AgentError;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Secure, device-local storage the host provides for sign-in records.
/// Every method may block briefly (a keychain call); none is called on a
/// UI thread.
pub trait CredentialVault: Send + Sync {
    /// The record kept under `key`, or `None`.
    fn load(&self, key: &str) -> Result<Option<String>, String>;
    /// Keep `value` under `key`, replacing any record there.
    fn save(&self, key: &str, value: &str) -> Result<(), String>;
    /// Forget the record under `key`; forgetting a missing record succeeds.
    fn delete(&self, key: &str) -> Result<(), String>;
}

/// Prefix of every vault key this module writes, so hosts sharing one
/// keychain service keep sign-ins apart from their own secrets.
pub const VAULT_KEY_PREFIX: &str = "provider_sign_in.";

static VAULT: RwLock<Option<Arc<dyn CredentialVault>>> = RwLock::new(None);

/// Authenticators shared by every request of a provider, so concurrent
/// turns share one refresh lock and one remembered credential.
static AUTHENTICATORS: Mutex<Option<HashMap<&'static str, Shared>>> = Mutex::new(None);

#[derive(Clone)]
enum Shared {
    ChatGpt(chatgpt::auth::Authenticator),
    Copilot(copilot::auth::Authenticator),
}

/// Register the host's secure storage. Called once at startup, before any
/// signed-in provider is used; a later call replaces the vault.
pub fn set_credential_vault(vault: Arc<dyn CredentialVault>) {
    *VAULT.write().unwrap_or_else(|poison| poison.into_inner()) = Some(vault);
    forget_authenticators(None);
}

fn vault() -> Result<Arc<dyn CredentialVault>, AgentError> {
    VAULT
        .read()
        .unwrap_or_else(|poison| poison.into_inner())
        .clone()
        .ok_or_else(|| AgentError::InvalidProvider("no credential vault is registered".into()))
}

/// rig's token store over the host vault.
struct VaultStore(Arc<dyn CredentialVault>);

fn vault_error(message: String) -> BoxError {
    message.into()
}

impl TokenStore for VaultStore {
    fn load<'a>(&'a self, key: &'a str) -> WasmBoxedFuture<'a, Result<Option<String>, BoxError>> {
        Box::pin(async move {
            self.0
                .load(&format!("{VAULT_KEY_PREFIX}{key}"))
                .map_err(vault_error)
        })
    }

    fn save<'a>(
        &'a self,
        key: &'a str,
        record: &'a str,
    ) -> WasmBoxedFuture<'a, Result<(), BoxError>> {
        Box::pin(async move {
            self.0
                .save(&format!("{VAULT_KEY_PREFIX}{key}"), record)
                .map_err(vault_error)
        })
    }

    fn delete<'a>(&'a self, key: &'a str) -> WasmBoxedFuture<'a, Result<(), BoxError>> {
        Box::pin(async move {
            self.0
                .delete(&format!("{VAULT_KEY_PREFIX}{key}"))
                .map_err(vault_error)
        })
    }

    fn lock<'a>(&'a self, _key: &'a str) -> WasmBoxedFuture<'a, Result<StoreLock, BoxError>> {
        // One process owns the vault; the authenticator's own lock suffices.
        Box::pin(async { Ok(StoreLock::new(())) })
    }
}

/// What the user must do to finish a sign-in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignInPrompt {
    /// The page to open: the sign-in page, or where the device code is
    /// entered.
    pub url: String,
    /// The code to enter at `url`, for the device-code flow.
    pub user_code: Option<String>,
}

/// How a sign-in asks the user to authorize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SignInMethod {
    /// A page opened in the browser that returns to a listener on
    /// `127.0.0.1` (desktop). Falls back to the device code when the
    /// listener's ports are taken. GitHub Copilot always uses the device
    /// code.
    Browser,
    /// A code the user enters on a page, on any device (mobile).
    DeviceCode,
}

/// The signed-in provider `provider_type` names, with its display name.
fn signed_in_provider(provider_type: &str) -> Result<(Backend, &'static str), AgentError> {
    let route = provider_catalog::resolve(provider_type)
        .filter(|route| route.sign_in())
        .ok_or_else(|| {
            AgentError::InvalidProvider(format!("{provider_type} is not a sign-in provider"))
        })?;
    Ok((route.backend, route.name))
}

/// The authenticator shared by requests to `backend`, built on first use.
fn shared(backend: Backend) -> Result<Shared, AgentError> {
    let key = match backend {
        Backend::ChatGpt => chatgpt::PROVIDER_NAME,
        Backend::Copilot => copilot::PROVIDER_NAME,
        _ => unreachable!("only sign-in backends have authenticators"),
    };
    let mut guard = AUTHENTICATORS
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let map = guard.get_or_insert_with(HashMap::new);
    if let Some(found) = map.get(key) {
        return Ok(found.clone());
    }
    let store = VaultStore(vault()?);
    // Requests never start a device flow: a missing sign-in fails the turn
    // and asks the user to sign in from Settings.
    let built = match backend {
        Backend::ChatGpt => Shared::ChatGpt(
            chatgpt::auth::Authenticator::new(
                chatgpt::auth::AuthSource::OAuth,
                store,
                DeviceCodeHandler::default(),
                false,
            )
            .with_browser_opener(|_| false)
            .with_app_name("ChatShell"),
        ),
        _ => Shared::Copilot(copilot::auth::Authenticator::new(
            copilot::auth::AuthSource::OAuth,
            store,
            DeviceCodeHandler::default(),
            false,
        )),
    };
    map.insert(key, built.clone());
    Ok(built)
}

/// Drop the shared authenticators (all, or `provider`'s), so the next
/// request reads the vault afresh.
fn forget_authenticators(provider: Option<&str>) {
    let mut guard = AUTHENTICATORS
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    match (guard.as_mut(), provider) {
        (Some(map), Some(provider)) => {
            map.remove(provider);
        }
        _ => *guard = None,
    }
}

fn auth_failure(name: &'static str, error: AuthError) -> AgentError {
    match error {
        AuthError::Message(_) => AgentError::SignInRequired(name),
        other => AgentError::Provider(format!("{name} sign-in failed: {other}")),
    }
}

/// The credential a request to the signed-in `backend` is sent with,
/// refreshed when it has expired.
pub(crate) async fn auth_context(
    backend: Backend,
    name: &'static str,
) -> Result<AuthContext, AgentError> {
    let http = crate::agent::http_transport();
    let context = match shared(backend)? {
        Shared::ChatGpt(auth) => auth.auth_context(&http).await,
        Shared::Copilot(auth) => auth.auth_context(&http).await,
    };
    context.map_err(|error| auth_failure(name, error))
}

/// Sign in to `provider_type` (`chatgpt` or `copilot`), replacing any
/// earlier sign-in. `on_prompt` is told what the user must do; it may be
/// called more than once (a browser sign-in that falls back to a device
/// code). Drop the future to cancel.
pub async fn sign_in(
    provider_type: &str,
    method: SignInMethod,
    on_prompt: impl Fn(SignInPrompt) + Send + Sync + 'static,
) -> Result<(), AgentError> {
    let (backend, name) = signed_in_provider(provider_type)?;
    let on_prompt = Arc::new(on_prompt);
    let device_prompt = Arc::clone(&on_prompt);
    let handler = DeviceCodeHandler::new(move |prompt| {
        device_prompt(SignInPrompt {
            url: prompt.verification_uri,
            user_code: Some(prompt.user_code),
        });
    });
    let http = crate::agent::http_transport();
    let store = VaultStore(vault()?);
    let result = match backend {
        Backend::ChatGpt => {
            let auth = chatgpt::auth::Authenticator::new(
                chatgpt::auth::AuthSource::OAuth,
                store,
                handler,
                true,
            )
            .with_browser_opener(|_| false)
            .with_app_name("ChatShell");
            let method = match method {
                SignInMethod::Browser => chatgpt::auth::SignInMethod::Browser,
                SignInMethod::DeviceCode => chatgpt::auth::SignInMethod::DeviceCode,
            };
            auth.sign_in(&http, method, move |prompt| {
                if let chatgpt::auth::SignInPrompt::Browser(page) = prompt {
                    on_prompt(SignInPrompt {
                        url: page.authorize_url,
                        user_code: None,
                    });
                }
            })
            .await
            .map(drop)
        }
        _ => {
            // Copilot signs in when no sign-in is stored; forget the old one
            // so the device flow runs.
            store
                .0
                .delete(&format!("{VAULT_KEY_PREFIX}{}", copilot::PROVIDER_NAME))
                .map_err(AgentError::Provider)?;
            copilot::auth::Authenticator::new(
                copilot::auth::AuthSource::OAuth,
                store,
                handler,
                true,
            )
            .auth_context(&http)
            .await
            .map(drop)
        }
    };
    forget_authenticators(Some(match backend {
        Backend::ChatGpt => chatgpt::PROVIDER_NAME,
        _ => copilot::PROVIDER_NAME,
    }));
    result.map_err(|error| AgentError::Provider(format!("{name} sign-in failed: {error}")))
}

/// Sign out of `provider_type`: ChatGPT revokes its tokens; the stored
/// sign-in is deleted either way.
pub async fn sign_out(provider_type: &str) -> Result<(), AgentError> {
    let (backend, name) = signed_in_provider(provider_type)?;
    let vault = vault()?;
    let result = match backend {
        Backend::ChatGpt => {
            let auth = chatgpt::auth::Authenticator::new(
                chatgpt::auth::AuthSource::OAuth,
                VaultStore(Arc::clone(&vault)),
                DeviceCodeHandler::default(),
                false,
            );
            auth.sign_out(&crate::agent::http_transport())
                .await
                .map(drop)
                .map_err(|error| AgentError::Provider(format!("{name} sign-out failed: {error}")))
        }
        _ => vault
            .delete(&format!("{VAULT_KEY_PREFIX}{}", copilot::PROVIDER_NAME))
            .map_err(AgentError::Provider),
    };
    forget_authenticators(Some(match backend {
        Backend::ChatGpt => chatgpt::PROVIDER_NAME,
        _ => copilot::PROVIDER_NAME,
    }));
    result
}

/// Whether a sign-in to `provider_type` is stored on this device. A stored
/// sign-in may still have been revoked; the next request reports that.
pub fn is_signed_in(provider_type: &str) -> Result<bool, AgentError> {
    let (backend, _) = signed_in_provider(provider_type)?;
    let key = match backend {
        Backend::ChatGpt => chatgpt::PROVIDER_NAME,
        _ => copilot::PROVIDER_NAME,
    };
    let record = vault()?
        .load(&format!("{VAULT_KEY_PREFIX}{key}"))
        .map_err(AgentError::Provider)?;
    Ok(record.is_some_and(|record| !record.trim().is_empty()))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// An in-memory vault for tests.
    #[derive(Default)]
    pub(crate) struct MemoryVault(pub Mutex<HashMap<String, String>>);

    impl CredentialVault for MemoryVault {
        fn load(&self, key: &str) -> Result<Option<String>, String> {
            Ok(self.0.lock().unwrap().get(key).cloned())
        }
        fn save(&self, key: &str, value: &str) -> Result<(), String> {
            self.0.lock().unwrap().insert(key.into(), value.into());
            Ok(())
        }
        fn delete(&self, key: &str) -> Result<(), String> {
            self.0.lock().unwrap().remove(key);
            Ok(())
        }
    }

    #[test]
    fn only_sign_in_providers_sign_in() {
        assert!(signed_in_provider("chatgpt").is_ok());
        assert!(signed_in_provider("copilot").is_ok());
        assert!(signed_in_provider("openai").is_err());
    }

    #[tokio::test]
    async fn a_missing_sign_in_asks_the_user_to_sign_in() {
        set_credential_vault(Arc::new(MemoryVault::default()));
        assert!(!is_signed_in("copilot").unwrap());
        let error = auth_context(Backend::Copilot, "GitHub Copilot")
            .await
            .unwrap_err();
        assert_eq!(error, AgentError::SignInRequired("GitHub Copilot"));
        let error = auth_context(Backend::ChatGpt, "ChatGPT").await.unwrap_err();
        assert_eq!(error, AgentError::SignInRequired("ChatGPT"));
    }

    #[tokio::test]
    async fn the_vault_store_prefixes_keys() {
        let vault = Arc::new(MemoryVault::default());
        let store = VaultStore(vault.clone());
        store.save("copilot", "{}").await.unwrap();
        assert!(
            vault
                .0
                .lock()
                .unwrap()
                .contains_key("provider_sign_in.copilot")
        );
        assert_eq!(store.load("copilot").await.unwrap().as_deref(), Some("{}"));
        store.delete("copilot").await.unwrap();
        assert!(store.load("copilot").await.unwrap().is_none());
    }
}
