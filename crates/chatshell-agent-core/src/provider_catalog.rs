//! The provider table shared by every platform.
//!
//! One row per provider type stored in `providers.provider_type`. A row
//! says how the provider is shown (name, default endpoint, credential), how
//! its completion model is built ([`Backend`]) and how its models are
//! listed ([`ModelListing`]). Desktop, iOS and Android read it through
//! [`resolve`], [`crate::provider_registry`] and the FFI exports; nothing
//! about a provider lives anywhere else.
//!
//! Every provider rig ships a client or dialect for is built from rig's own
//! code. Only endpoints rig has no dialect for go through
//! [`Backend::Compatible`], a plain OpenAI Chat Completions gateway.

use rig::providers::anthropic::wire as anthropic_wire;
use rig::providers::openai::wire::{self as openai_wire, Dialect};

/// How a provider authenticates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Credential {
    /// An API key the user enters.
    ApiKey,
    /// An API key a local server may do without.
    OptionalKey,
    /// An OAuth sign-in kept by [`crate::provider_auth`].
    SignIn,
}

/// How a provider's completion model is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// An OpenAI-shaped API rig has a dialect for. The dialect's own
    /// completion route (Responses or Chat Completions) is used unless the
    /// row lets the user choose ([`ProviderRoute::default_api_style`]).
    OpenAi(&'static Dialect),
    /// An OpenAI Chat Completions endpoint rig has no dialect for.
    Compatible,
    /// Anthropic's Messages API, or a Messages-format gateway.
    Anthropic(&'static anthropic_wire::Dialect),
    /// Google Gemini's native API.
    Gemini,
    /// Ollama's native chat API.
    Ollama,
    /// Cohere's native chat API.
    Cohere,
    /// Azure OpenAI (deployment in the URL, `api-version` query).
    Azure,
    /// A ChatGPT subscription, signed in with OAuth.
    ChatGpt,
    /// GitHub Copilot, signed in with OAuth.
    Copilot,
}

/// How a provider's model list is fetched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelListing {
    /// The backend's own model listing through rig.
    Rig,
    /// OpenRouter's `/models`, which also carries prices and context sizes.
    OpenRouter,
    /// The provider offers no listing; models are entered by hand.
    None,
}

/// Everything known about one provider type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderRoute {
    /// Stable identifier stored in `providers.provider_type`.
    pub id: &'static str,
    /// Name shown in the UI.
    pub name: &'static str,
    /// Default API endpoint. Empty when the user must supply one.
    pub default_base_url: &'static str,
    /// How the provider authenticates.
    pub credential: Credential,
    /// How its completion model is built.
    pub backend: Backend,
    /// How its models are listed.
    pub listing: ModelListing,
    /// `Some("responses")` / `Some("chat_completions")` for rows whose
    /// OpenAI API surface the user picks; `None` when the backend decides.
    pub default_api_style: Option<&'static str>,
    /// Shown in the built-in provider picker. Custom endpoints are created
    /// through the "custom" sentinel instead.
    pub builtin: bool,
    /// Name of the brand icon every app bundles for this provider (without
    /// extension); `None` shows a letter. Defaults to the row's id.
    pub logo: Option<&'static str>,
}

impl ProviderRoute {
    /// Whether a request needs an API key.
    pub fn key_required(&self) -> bool {
        self.credential == Credential::ApiKey
    }

    /// Whether the provider is signed in to rather than given a key.
    pub fn sign_in(&self) -> bool {
        self.credential == Credential::SignIn
    }

    /// Whether the user must supply the base URL.
    pub fn base_url_required(&self) -> bool {
        self.default_base_url.is_empty() && !self.sign_in()
    }

    /// Whether the model list can be fetched.
    pub fn supports_model_listing(&self) -> bool {
        self.listing != ModelListing::None
    }
}

const fn row(
    id: &'static str,
    name: &'static str,
    default_base_url: &'static str,
    backend: Backend,
) -> ProviderRoute {
    ProviderRoute {
        id,
        name,
        default_base_url,
        credential: Credential::ApiKey,
        backend,
        listing: ModelListing::Rig,
        default_api_style: None,
        builtin: true,
        logo: Some(id),
    }
}

const fn compatible(id: &'static str, name: &'static str, url: &'static str) -> ProviderRoute {
    row(id, name, url, Backend::Compatible)
}

const fn local(id: &'static str, name: &'static str, url: &'static str) -> ProviderRoute {
    ProviderRoute {
        credential: Credential::OptionalKey,
        ..compatible(id, name, url)
    }
}

/// Anthropic-format gateways (custom endpoints): the gateway contract -
/// no strict tool schemas - under Anthropic's name, so the catalog still
/// knows the Claude models a proxy forwards to.
pub static ANTHROPIC_GATEWAY: anthropic_wire::Dialect = anthropic_wire::Dialect {
    quirks: anthropic_wire::Quirks::gateway(),
    ..anthropic_wire::ANTHROPIC
};

/// Every provider, in picker order.
pub static PROVIDERS: &[ProviderRoute] = &[
    ProviderRoute {
        default_api_style: Some("responses"),
        ..row(
            "openai",
            "OpenAI",
            "https://api.openai.com/v1",
            Backend::OpenAi(&openai_wire::OPENAI),
        )
    },
    row(
        "anthropic",
        "Anthropic",
        "https://api.anthropic.com",
        Backend::Anthropic(&anthropic_wire::ANTHROPIC),
    ),
    ProviderRoute {
        logo: Some("google"),
        ..row(
            "gemini",
            "Google Gemini",
            "https://generativelanguage.googleapis.com",
            Backend::Gemini,
        )
    },
    ProviderRoute {
        listing: ModelListing::OpenRouter,
        ..row(
            "openrouter",
            "OpenRouter",
            "https://openrouter.ai/api/v1",
            Backend::OpenAi(&openai_wire::OPENROUTER),
        )
    },
    ProviderRoute {
        logo: Some("openai"),
        credential: Credential::SignIn,
        ..row(
            "chatgpt",
            "ChatGPT",
            rig::providers::chatgpt::DIALECT.base_url,
            Backend::ChatGpt,
        )
    },
    ProviderRoute {
        logo: Some("githubcopilot"),
        credential: Credential::SignIn,
        ..row(
            "copilot",
            "GitHub Copilot",
            rig::providers::copilot::wire::DIALECT.base_url,
            Backend::Copilot,
        )
    },
    ProviderRoute {
        listing: ModelListing::None,
        ..row("azure", "Azure OpenAI", "", Backend::Azure)
    },
    row(
        "deepseek",
        "DeepSeek",
        "https://api.deepseek.com",
        Backend::OpenAi(&openai_wire::DEEPSEEK),
    ),
    row(
        "groq",
        "Groq",
        "https://api.groq.com/openai/v1",
        Backend::OpenAi(&openai_wire::GROQ),
    ),
    row(
        "mistral",
        "Mistral",
        "https://api.mistral.ai",
        Backend::OpenAi(&openai_wire::MISTRAL),
    ),
    row(
        "perplexity",
        "Perplexity",
        "https://api.perplexity.ai",
        Backend::OpenAi(&openai_wire::PERPLEXITY),
    ),
    row(
        "together",
        "Together AI",
        "https://api.together.xyz",
        Backend::OpenAi(&openai_wire::TOGETHER),
    ),
    // xAI became SpaceX Super Intelligence; the id stays for stored rows.
    row(
        "xai",
        "SpaceXSI (Grok)",
        "https://api.x.ai",
        Backend::OpenAi(&rig::providers::xai::DIALECT),
    ),
    row("cohere", "Cohere", "https://api.cohere.ai", Backend::Cohere),
    row(
        "moonshot",
        "Moonshot",
        "https://api.moonshot.cn/v1",
        Backend::OpenAi(&openai_wire::MOONSHOT_CHINA),
    ),
    row(
        "hyperbolic",
        "Hyperbolic",
        "https://api.hyperbolic.xyz",
        Backend::OpenAi(&openai_wire::HYPERBOLIC),
    ),
    row(
        "minimax",
        "MiniMax",
        "https://api.minimax.io/v1",
        Backend::OpenAi(&openai_wire::MINIMAX),
    ),
    ProviderRoute {
        logo: Some("minimax"),
        ..row(
            "minimax_cn",
            "MiniMax CN",
            "https://api.minimaxi.com/v1",
            Backend::OpenAi(&openai_wire::MINIMAX_CHINA),
        )
    },
    row(
        "mira",
        "Mira",
        "https://api.mira.network",
        Backend::OpenAi(&openai_wire::MIRA),
    ),
    row(
        "venice",
        "Venice",
        "https://api.venice.ai/api/v1",
        Backend::OpenAi(&openai_wire::VENICE),
    ),
    row(
        "doubleword",
        "Doubleword",
        "https://api.doubleword.ai/v1",
        Backend::OpenAi(&openai_wire::DOUBLEWORD),
    ),
    row(
        "opencode",
        "OpenCode Zen",
        "https://opencode.ai/inference",
        Backend::OpenAi(&openai_wire::OPENCODE),
    ),
    ProviderRoute {
        logo: Some("opencode"),
        ..row(
            "opencode_go",
            "OpenCode Go",
            "https://opencode.ai/inference/go",
            Backend::OpenAi(&openai_wire::OPENCODE_GO),
        )
    },
    // International
    ProviderRoute {
        logo: Some("github"),
        ..compatible(
            "github_models",
            "GitHub Models",
            "https://models.inference.ai.azure.com",
        )
    },
    compatible(
        "fireworks",
        "Fireworks AI",
        "https://api.fireworks.ai/inference/v1",
    ),
    compatible(
        "nvidia",
        "NVIDIA NIM",
        "https://integrate.api.nvidia.com/v1",
    ),
    row(
        "huggingface",
        "Hugging Face",
        "https://router.huggingface.co",
        Backend::OpenAi(&openai_wire::HUGGINGFACE),
    ),
    compatible("cerebras", "Cerebras", "https://api.cerebras.ai/v1"),
    compatible("zenmux", "ZenMux", "https://zenmux.ai/api/v1"),
    row(
        "zai",
        "Z.ai",
        "https://api.z.ai/api/paas/v4",
        Backend::OpenAi(&openai_wire::ZAI),
    ),
    ProviderRoute {
        logo: Some("zai"),
        ..row(
            "zai_coding",
            "Z.ai Coding Plan",
            "https://api.z.ai/api/coding/paas/v4",
            Backend::OpenAi(&openai_wire::ZAI_CODING),
        )
    },
    // Chinese AI
    row(
        "zhipu",
        "Zhipu AI",
        "https://open.bigmodel.cn/api/paas/v4",
        Backend::OpenAi(&openai_wire::ZAI),
    ),
    compatible("yi", "01.AI", "https://api.lingyiwanwu.com/v1"),
    compatible("baichuan", "Baichuan", "https://api.baichuan-ai.com/v1"),
    ProviderRoute {
        logo: Some("bailian"),
        ..compatible(
            "dashscope",
            "Alibaba Cloud Bailian",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
    },
    compatible("stepfun", "StepFun", "https://api.stepfun.com/v1"),
    ProviderRoute {
        logo: Some("volcengine"),
        ..compatible(
            "doubao",
            "Volcengine",
            "https://ark.cn-beijing.volces.com/api/v3",
        )
    },
    ProviderRoute {
        logo: Some("tencentcloud"),
        ..compatible(
            "tokenhub",
            "Tencent Cloud TokenHub",
            "https://tokenhub.tencentmaas.com/v1",
        )
    },
    ProviderRoute {
        logo: Some("baiducloud"),
        ..compatible(
            "baidu_cloud",
            "Baidu Cloud",
            "https://qianfan.baidubce.com/v2",
        )
    },
    compatible(
        "siliconflow",
        "SiliconFlow",
        "https://api.siliconflow.cn/v1",
    ),
    compatible(
        "modelscope",
        "ModelScope",
        "https://api-inference.modelscope.cn/v1",
    ),
    ProviderRoute {
        logo: Some("statecloud"),
        ..compatible("xirang", "Xirang", "https://wishub-x1.ctyun.cn/v1")
    },
    row(
        "mimo",
        "Xiaomi MiMo",
        "https://api.xiaomimimo.com/v1",
        Backend::OpenAi(&openai_wire::XIAOMIMIMO),
    ),
    // Local
    ProviderRoute {
        credential: Credential::OptionalKey,
        ..row(
            "ollama",
            "Ollama",
            "http://127.0.0.1:11434",
            Backend::Ollama,
        )
    },
    ProviderRoute {
        credential: Credential::OptionalKey,
        ..row(
            "llamacpp",
            "llama.cpp",
            "http://127.0.0.1:8080/v1",
            Backend::OpenAi(&openai_wire::LLAMACPP),
        )
    },
    local("lmstudio", "LM Studio", "http://127.0.0.1:1234/v1"),
    local("gpustack", "GPUStack", "http://127.0.0.1:80/v1"),
    local("ovms", "OVMS", "http://127.0.0.1:8000/v1"),
    // Retired platforms (2026-09-30), kept so stored rows still resolve.
    ProviderRoute {
        logo: None,
        builtin: false,
        ..compatible(
            "hunyuan",
            "Tencent Hunyuan",
            "https://api.hunyuan.cloud.tencent.com/v1",
        )
    },
    ProviderRoute {
        logo: None,
        builtin: false,
        ..compatible(
            "tencent_cloud_ti",
            "Tencent Cloud TI",
            "https://api.lkeap.cloud.tencent.com/v1",
        )
    },
    // Retired 2026-12-20: Galadriel turned into a game engine and its API
    // host no longer completes a TLS handshake.
    ProviderRoute {
        builtin: false,
        ..compatible(
            "galadriel",
            "Galadriel",
            "https://api.galadriel.com/v1/verified",
        )
    },
    // Custom endpoints, created through the "custom" sentinel.
    ProviderRoute {
        logo: None,
        default_api_style: Some("responses"),
        builtin: false,
        ..row(
            "custom_openai",
            "Custom OpenAI-compatible",
            "",
            Backend::OpenAi(&openai_wire::OPENAI),
        )
    },
    ProviderRoute {
        logo: None,
        builtin: false,
        ..row(
            "custom_anthropic",
            "Custom Anthropic-compatible",
            "",
            Backend::Anthropic(&ANTHROPIC_GATEWAY),
        )
    },
];

/// The row for `provider_type`. `custom` (the picker's sentinel, stored by
/// older rows) reads as `custom_openai`. `None` for unknown types.
pub fn resolve(provider_type: &str) -> Option<&'static ProviderRoute> {
    let provider_type = match provider_type {
        "custom" => "custom_openai",
        other => other,
    };
    PROVIDERS.iter().find(|route| route.id == provider_type)
}

/// The brand icon for a provider type, from its row. `None` for unknown
/// types and for rows without one (custom endpoints, retired platforms with
/// no icon).
pub fn provider_logo(provider_type: &str) -> Option<&'static str> {
    resolve(provider_type).and_then(|route| route.logo)
}

/// Default base URL for a provider type, when it has one.
pub fn default_base_url(provider_type: &str) -> Option<&'static str> {
    resolve(provider_type)
        .map(|route| route.default_base_url)
        .filter(|url| !url.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_builtin_provider_has_a_logo() {
        let missing: Vec<_> = PROVIDERS
            .iter()
            .filter(|route| route.builtin && route.logo.is_none())
            .map(|route| route.id)
            .collect();
        assert!(missing.is_empty(), "{missing:?}");
        assert_eq!(provider_logo("chatgpt"), Some("openai"));
        assert_eq!(provider_logo("galadriel"), Some("galadriel"));
        assert_eq!(provider_logo("custom"), None);
        assert_eq!(provider_logo("not-a-provider"), None);
    }

    #[test]
    fn ids_are_unique() {
        let mut ids: Vec<_> = PROVIDERS.iter().map(|route| route.id).collect();
        ids.sort_unstable();
        let before = ids.len();
        ids.dedup();
        assert_eq!(ids.len(), before);
    }

    #[test]
    fn custom_reads_as_custom_openai() {
        assert_eq!(resolve("custom").unwrap().id, "custom_openai");
        assert!(resolve("nope").is_none());
    }

    #[test]
    fn only_custom_rows_need_a_base_url() {
        for route in PROVIDERS {
            let custom = matches!(route.id, "custom_openai" | "custom_anthropic" | "azure");
            assert_eq!(route.base_url_required(), custom, "{}", route.id);
        }
    }

    #[test]
    fn rig_dialect_rows_use_rig_dialects() {
        let dialect = |id: &str| match resolve(id).unwrap().backend {
            Backend::OpenAi(dialect) => dialect.name,
            other => panic!("{id} is {other:?}"),
        };
        assert_eq!(dialect("minimax"), "minimax");
        assert_eq!(dialect("minimax_cn"), "minimax");
        assert_eq!(dialect("zhipu"), "zai");
        assert_eq!(dialect("mimo"), "xiaomimimo");
        assert_eq!(dialect("huggingface"), "huggingface");
        assert_eq!(dialect("llamacpp"), "llamacpp");
        assert_eq!(dialect("xai"), "xai");
    }

    #[test]
    fn sign_in_rows_take_no_key() {
        for id in ["chatgpt", "copilot"] {
            let route = resolve(id).unwrap();
            assert!(route.sign_in());
            assert!(!route.key_required());
        }
    }

    #[test]
    fn local_rows_take_an_optional_key() {
        for id in ["ollama", "llamacpp", "lmstudio", "gpustack", "ovms"] {
            assert_eq!(resolve(id).unwrap().credential, Credential::OptionalKey);
        }
    }

    #[test]
    fn custom_anthropic_uses_the_gateway_contract() {
        let Backend::Anthropic(dialect) = resolve("custom_anthropic").unwrap().backend else {
            panic!("custom_anthropic is not Anthropic-format");
        };
        assert!(!dialect.quirks.strict_tool_schemas);
        assert_eq!(dialect.name, anthropic_wire::ANTHROPIC.name);
    }
}
