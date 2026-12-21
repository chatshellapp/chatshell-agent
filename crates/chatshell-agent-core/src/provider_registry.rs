//! Built-in provider templates for the provider picker on every platform,
//! read from the shared provider table ([`crate::provider_catalog`]).

use serde::{Deserialize, Serialize};

use crate::provider_catalog::{self, Credential, PROVIDERS, ProviderRoute};

/// A built-in provider template shown in the provider picker UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct BuiltinProvider {
    /// Stable identifier stored in `providers.provider_type`
    /// (e.g. `"openai"`, `"anthropic"`, `"ollama"`).
    pub id: String,
    /// Human-readable name shown in the UI.
    pub name: String,
    /// Default API base URL. Empty string for providers that require a
    /// user-supplied endpoint (e.g. Azure OpenAI).
    pub default_base_url: String,
    /// Whether this provider requires an API key. Local servers and
    /// signed-in providers do not.
    pub requires_api_key: bool,
    /// Whether the provider is used by signing in (ChatGPT, GitHub
    /// Copilot) instead of with an API key.
    pub requires_sign_in: bool,
    /// Whether the model list can be fetched from the provider.
    pub supports_model_fetch: bool,
}

impl From<&ProviderRoute> for BuiltinProvider {
    fn from(route: &ProviderRoute) -> Self {
        Self {
            id: route.id.to_string(),
            name: route.name.to_string(),
            default_base_url: route.default_base_url.to_string(),
            requires_api_key: route.key_required(),
            requires_sign_in: route.sign_in(),
            supports_model_fetch: route.supports_model_listing(),
        }
    }
}

/// The sentinel row for creating a custom provider endpoint.
pub fn custom_provider() -> BuiltinProvider {
    BuiltinProvider {
        id: "custom".to_string(),
        name: "Custom Provider".to_string(),
        default_base_url: String::new(),
        requires_api_key: true,
        requires_sign_in: false,
        supports_model_fetch: true,
    }
}

/// Whether `provider_type` names a built-in provider template. Built-in
/// provider rows are singletons by type: every device that adds "OpenAI"
/// must produce the SAME row id, or cross-device merges duplicate the
/// provider and the type-based singleton lookups silently pick the wrong
/// twin (real-device finding: two MiniMax CN rows made model switching
/// appear broken).
pub fn is_builtin_provider_type(provider_type: &str) -> bool {
    PROVIDERS
        .iter()
        .any(|route| route.builtin && route.id == provider_type)
}

/// All built-in provider templates, ordered as they should appear in the UI.
pub fn builtin_providers() -> Vec<BuiltinProvider> {
    PROVIDERS
        .iter()
        .filter(|route| route.builtin)
        .map(BuiltinProvider::from)
        .collect()
}

/// Whether a provider type supports auto-fetching models via API.
pub fn is_supported_fetch_provider(provider_type: &str) -> bool {
    provider_catalog::resolve(provider_type).is_some_and(ProviderRoute::supports_model_listing)
}

/// Whether fetching models for this provider requires an API key.
/// Local servers and signed-in providers do not.
pub fn requires_api_key_for_model_fetch(provider_type: &str) -> bool {
    provider_catalog::resolve(provider_type)
        .is_none_or(|route| route.credential == Credential::ApiKey)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_list_includes_all_providers() {
        let providers = builtin_providers();
        assert!(providers.len() >= 48);
        for id in [
            "openai",
            "ollama",
            "ovms",
            "chatgpt",
            "copilot",
            "llamacpp",
            "venice",
            "doubleword",
            "opencode",
            "opencode_go",
            "zai",
            "zai_coding",
        ] {
            assert!(providers.iter().any(|p| p.id == id), "{id} is missing");
        }
        assert!(!providers.iter().any(|p| p.id.starts_with("custom")));
    }

    #[test]
    fn retired_providers_resolve_but_are_not_offered() {
        let providers = builtin_providers();
        for id in ["galadriel", "hunyuan", "tencent_cloud_ti"] {
            assert!(
                !providers.iter().any(|p| p.id == id),
                "{id} is still offered"
            );
            assert!(!is_builtin_provider_type(id), "{id}");
            assert!(
                crate::provider_catalog::resolve(id).is_some(),
                "{id} no longer resolves"
            );
        }
    }

    #[test]
    fn local_and_signed_in_providers_dont_require_api_key() {
        for p in builtin_providers() {
            let keyless = matches!(
                p.id.as_str(),
                "ollama" | "llamacpp" | "lmstudio" | "gpustack" | "ovms" | "chatgpt" | "copilot"
            );
            assert_eq!(p.requires_api_key, !keyless, "mismatch for {}", p.id);
            assert_eq!(
                p.requires_sign_in,
                matches!(p.id.as_str(), "chatgpt" | "copilot"),
                "mismatch for {}",
                p.id
            );
        }
    }

    #[test]
    fn fetch_support_excludes_azure() {
        assert!(!is_supported_fetch_provider("azure"));
        assert!(is_supported_fetch_provider("custom_anthropic"));
        assert!(is_supported_fetch_provider("gemini"));
        assert!(is_supported_fetch_provider("anthropic"));
        assert!(is_supported_fetch_provider("copilot"));
    }

    #[test]
    fn fetch_support_includes_custom_openai() {
        assert!(is_supported_fetch_provider("custom"));
        assert!(is_supported_fetch_provider("custom_openai"));
    }

    #[test]
    fn api_key_not_required_for_local_or_signed_in() {
        assert!(!requires_api_key_for_model_fetch("ollama"));
        assert!(!requires_api_key_for_model_fetch("lmstudio"));
        assert!(!requires_api_key_for_model_fetch("chatgpt"));
        assert!(requires_api_key_for_model_fetch("openai"));
    }

    #[test]
    fn custom_provider_sentinel() {
        let c = custom_provider();
        assert_eq!(c.id, "custom");
        assert!(c.default_base_url.is_empty());
        assert!(c.requires_api_key);
        assert!(!is_builtin_provider_type("custom"));
    }
}
