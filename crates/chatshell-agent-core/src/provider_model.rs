//! Completion models for every provider in [`crate::provider_catalog`],
//! built from rig's own provider configurations, and the request defaults
//! each provider needs. Desktop and the FFI hosts (iOS, Android) build
//! their agents from here.

use rig::DynModel;
use rig::Model;
use rig::operation::Completion;
use rig::providers::anthropic::AnthropicConfig;
use rig::providers::cohere::CohereConfig;
use rig::providers::gemini::GeminiConfig;
use rig::providers::ollama::OllamaConfig;
use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::wire::{self as openai_wire, Auth, Dialect, Route};
use rig::providers::{chatgpt, copilot};

use crate::agent::{Attribution, http_transport_for};
use crate::provider_catalog::{self, Backend, Credential, ProviderRoute};
use crate::reasoning_level::{self, ReasoningWire, reasoning_wire};
use crate::types::{AgentError, ProviderConfig, SamplingParameters};

/// A provider's completion model and how requests to it are shaped.
#[derive(Clone)]
pub struct ProviderModel {
    /// The model, erased.
    pub model: DynModel<Completion>,
    /// The provider's row.
    pub route: &'static ProviderRoute,
    /// Whether tool results must be text on this wire, so images in them
    /// move into the user content that follows (Chat Completions-style
    /// wires). See [`crate::tool_images::ToolResultImagesAsUserContent`].
    pub move_tool_images: bool,
    /// Whether the request goes to the OpenAI Responses API.
    pub responses_api: bool,
    /// The shape reasoning controls take on this provider and API pick.
    pub reasoning_wire: Option<ReasoningWire>,
    /// The provider, its key left out: where a reasoning level is sent
    /// ([`reasoning_level::ReasoningTarget`]).
    pub endpoint: ProviderConfig,
}

/// Build the completion model `model_id` of `provider`. Async because a
/// signed-in provider resolves (and refreshes) its credential first.
pub async fn completion_model(
    provider: &ProviderConfig,
    model_id: &str,
) -> Result<ProviderModel, AgentError> {
    let route = provider_catalog::resolve(&provider.provider_type).ok_or_else(|| {
        AgentError::InvalidProvider(format!("Unknown provider: {}", provider.provider_type))
    })?;
    let key = api_key(provider, route)?;
    let base_url = base_url(provider, route)?;
    let reasoning_wire = reasoning_wire(&provider.provider_type, provider.api_style.as_deref());
    let endpoint = ProviderConfig {
        api_key: None,
        ..provider.clone()
    };
    let built = |model: DynModel<Completion>, move_tool_images: bool, responses_api: bool| {
        Ok(ProviderModel {
            model,
            route,
            move_tool_images,
            responses_api,
            reasoning_wire,
            endpoint: endpoint.clone(),
        })
    };
    match route.backend {
        Backend::OpenAi(dialect) => {
            let mut config = OpenAIConfig::with_key(dialect, key)
                .with_base_url(dialect_base_url(dialect, &base_url));
            if route.credential == Credential::OptionalKey {
                config = config.with_auth(Auth::OptionalBearer);
            }
            if let Some(style) = selected_api_style(provider, route) {
                config = config.with_route(if style == "chat_completions" {
                    Route::Chat
                } else {
                    Route::Responses
                });
            }
            openai_family(config, dialect, model_id, route, endpoint.clone())
        }
        Backend::Compatible => {
            let dialect = gateway_dialect(route);
            let mut config = OpenAIConfig::with_key(&dialect, key).with_base_url(base_url);
            if route.credential == Credential::OptionalKey {
                config = config.with_auth(Auth::OptionalBearer);
            }
            built(
                Model::new(config.chat(model_id), transport(route)).into(),
                true,
                false,
            )
        }
        Backend::Anthropic(dialect) => {
            let wire = AnthropicConfig::with_key(dialect, key)
                .with_base_url(&base_url)
                .completion(model_id)
                .with_prompt_caching();
            built(Model::new(wire, transport(route)).into(), false, false)
        }
        Backend::Gemini => {
            let client = GeminiConfig::new(key)
                .with_base_url(base_url)
                .connect(transport(route));
            built(client.completion(model_id).into(), false, false)
        }
        Backend::Ollama => {
            let mut config = OllamaConfig::new().with_base_url(&base_url);
            if !key.is_empty() {
                config = config.with_api_key(key);
            }
            let wire = rig::providers::ollama::Chat::new(config, model_id);
            built(Model::new(wire, transport(route)).into(), true, false)
        }
        Backend::Cohere => {
            let config = CohereConfig::new(key).with_base_url(&base_url);
            built(
                Model::new(config.native_completion(model_id), transport(route)).into(),
                true,
                false,
            )
        }
        Backend::Azure => {
            let config = OpenAIConfig::with_key(&openai_wire::AZURE, key)
                .with_base_url(base_url)
                .with_api_version(openai_wire::AZURE_DEFAULT_API_VERSION);
            built(
                Model::new(config.chat(model_id), transport(route)).into(),
                true,
                false,
            )
        }
        Backend::ChatGpt => {
            let context = crate::provider_auth::auth_context(route.backend, route.name).await?;
            let mut config =
                OpenAIConfig::with_key(&chatgpt::DIALECT, context.api_key.expose().to_owned());
            if let Some(account_id) = &context.account_id {
                config = config.with_account_id(account_id);
            }
            if let Some(api_base) = &context.api_base {
                config = config.with_base_url(api_base);
            }
            openai_family(config, &chatgpt::DIALECT, model_id, route, endpoint.clone())
        }
        Backend::Copilot => {
            let context = crate::provider_auth::auth_context(route.backend, route.name).await?;
            let config = OpenAIConfig::with_key(
                &copilot::wire::DIALECT,
                context.api_key.expose().to_owned(),
            )
            .with_base_url(
                context
                    .api_base
                    .unwrap_or_else(|| copilot::wire::DIALECT.base_url.to_string()),
            );
            openai_family(
                config,
                &copilot::wire::DIALECT,
                model_id,
                route,
                endpoint.clone(),
            )
        }
    }
}

/// The transport a provider's requests go through, with its attribution
/// headers.
fn transport(route: &ProviderRoute) -> rig::http_client::DynHttpClient {
    http_transport_for(Attribution::for_provider_type(route.id))
}

/// An OpenAI-dialect model on the configuration's completion route.
fn openai_family(
    config: OpenAIConfig,
    dialect: &Dialect,
    model_id: &str,
    route: &'static ProviderRoute,
    endpoint: ProviderConfig,
) -> Result<ProviderModel, AgentError> {
    let responses = config.completion_route() == Route::Responses;
    // A dialect that picks the route per model (Copilot, OpenCode) may send
    // a model to Chat Completions, which takes no images in tool results.
    let fixed_route = !dialect.quirks.routes_by_catalog && dialect.quirks.hooks.is_none();
    let move_tool_images =
        !(responses && fixed_route) && !dialect.quirks.supports_image_tool_results;
    let client = config.connect(transport(route));
    Ok(ProviderModel {
        model: client.completion(model_id).into(),
        route,
        move_tool_images,
        responses_api: responses && fixed_route,
        // The configured route, so a user's API pick is followed exactly.
        reasoning_wire: Some(if responses {
            ReasoningWire::Responses
        } else {
            ReasoningWire::ChatCompletions
        }),
        endpoint,
    })
}

/// A dialect for an OpenAI-compatible endpoint rig does not know: the
/// gateway contract (`max_tokens`, Chat Completions) under the provider's
/// own name.
fn gateway_dialect(route: &ProviderRoute) -> Dialect {
    Dialect::gateway(route.id, route.default_base_url, "")
}

/// The API surface the user picked, for rows that let them pick one.
fn selected_api_style(provider: &ProviderConfig, route: &ProviderRoute) -> Option<&'static str> {
    let default = route.default_api_style?;
    Some(
        match provider
            .api_style
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("chat_completions") => "chat_completions",
            Some("responses") => "responses",
            _ => default,
        },
    )
}

pub(crate) fn api_key(
    provider: &ProviderConfig,
    route: &ProviderRoute,
) -> Result<String, AgentError> {
    let key = provider
        .api_key
        .as_deref()
        .map(str::trim)
        .filter(|key| !key.is_empty());
    match (route.credential, key) {
        (Credential::ApiKey, None) => Err(AgentError::MissingApiKey(route.name)),
        (Credential::SignIn, _) => Ok(String::new()),
        (_, key) => Ok(key.unwrap_or_default().to_string()),
    }
}

pub(crate) fn base_url(
    provider: &ProviderConfig,
    route: &ProviderRoute,
) -> Result<String, AgentError> {
    let given = provider
        .base_url
        .as_deref()
        .map(str::trim)
        .filter(|url| !url.is_empty());
    let url = given.unwrap_or(route.default_base_url);
    if url.is_empty() && !route.sign_in() {
        return Err(AgentError::InvalidProvider(format!(
            "Base URL is required for {}",
            route.name
        )));
    }
    Ok(url.trim_end_matches('/').to_string())
}

/// `url` for `dialect`: dialects whose paths carry their own `/v1`
/// (Mistral, Together, Hyperbolic, Hugging Face, xAI...) take the bare
/// host, so a `/v1` the user typed is dropped instead of doubled.
pub(crate) fn dialect_base_url(dialect: &Dialect, url: &str) -> String {
    if dialect.quirks.completion_path.starts_with("/v1/") {
        url.strip_suffix("/v1").unwrap_or(url).to_string()
    } else {
        url.to_string()
    }
}

impl ProviderModel {
    /// An agent builder on this model with the request hooks the provider's
    /// wire needs: images moved out of tool results, then an explicit image
    /// detail level ([`crate::image_detail`]). Every host builds its agents
    /// from here.
    pub fn agent_builder(self) -> rig::agent::AgentBuilder {
        let detail = crate::image_detail::required_image_detail(self.route.id);
        let mut builder = rig::agent::AgentBuilder::new(self.model);
        if self.move_tool_images {
            builder = builder.add_hook(crate::tool_images::ToolResultImagesAsUserContent);
        }
        if let Some(detail) = detail {
            builder = builder.add_hook(crate::image_detail::ImageDetailHook(detail));
        }
        builder
    }

    /// `parameters` with this provider's defaults filled in where the
    /// caller left them unset. `has_tools` says whether the agent carries
    /// tools.
    ///
    /// - Anthropic-format: the mandatory `max_tokens`, sized to the model,
    ///   and readable thinking ([`crate::anthropic_models`]).
    /// - OpenAI Responses on a GPT-5 model: `reasoning.effort: medium`.
    /// - OpenRouter: `reasoning.effort: medium` for tool-free agents (a
    ///   streaming upstream may drop the thinking signatures multi-turn
    ///   tool use needs), and image output for image models.
    ///
    /// A reasoning level is written in first ([`crate::reasoning_level`]),
    /// so the defaults above that only fill unset parameters step aside.
    pub fn parameters(
        &self,
        model_id: &str,
        parameters: &SamplingParameters,
        has_tools: bool,
    ) -> Result<SamplingParameters, AgentError> {
        let parameters = &self.with_reasoning_level(model_id, parameters)?;
        if matches!(self.route.backend, Backend::Anthropic(_)) {
            return crate::agent::anthropic_sampling_parameters(model_id, parameters);
        }
        let mut additional = parse_additional(parameters)?;
        let reasoning_default = serde_json::json!({ "reasoning": { "effort": "medium" } });
        match self.route.id {
            "openai" | "custom_openai"
                if self.responses_api && additional.is_none() && model_id.starts_with("gpt-5") =>
            {
                additional = Some(reasoning_default);
            }
            "openrouter" => {
                if additional.is_none() && !has_tools {
                    additional = Some(reasoning_default);
                }
                if model_id.contains("image-preview") || model_id.contains("image-generation") {
                    let mut params = additional.unwrap_or_else(|| serde_json::json!({}));
                    if let Some(object) = params.as_object_mut() {
                        object.insert("modalities".into(), serde_json::json!(["image", "text"]));
                    }
                    additional = Some(params);
                }
            }
            _ => {}
        }
        Ok(SamplingParameters {
            temperature: parameters.temperature,
            max_tokens: parameters.max_tokens,
            additional_params_json: additional.map(|value| value.to_string()),
            reasoning_level: None,
        })
    }

    /// `parameters` with its reasoning level written into the additional
    /// parameters in this wire's shape, and the level cleared.
    fn with_reasoning_level(
        &self,
        model_id: &str,
        parameters: &SamplingParameters,
    ) -> Result<SamplingParameters, AgentError> {
        let Some(level) = parameters.reasoning_level else {
            return Ok(parameters.clone());
        };
        let target = reasoning_level::ReasoningTarget::new(&self.endpoint, model_id, level);
        let additional = reasoning_level::apply(
            parse_additional(parameters)?,
            self.reasoning_wire,
            model_id,
            level,
            reasoning_level::current_step(&target),
        );
        Ok(SamplingParameters {
            additional_params_json: additional.map(|value| value.to_string()),
            reasoning_level: None,
            ..parameters.clone()
        })
    }
}

/// The additional parameters of `parameters`, parsed.
fn parse_additional(
    parameters: &SamplingParameters,
) -> Result<Option<serde_json::Value>, AgentError> {
    parameters
        .additional_params_json
        .as_deref()
        .map(serde_json::from_str::<serde_json::Value>)
        .transpose()
        .map_err(|error| AgentError::InvalidProvider(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reasoning_level::ReasoningLevel;

    fn config(provider_type: &str) -> ProviderConfig {
        ProviderConfig::new(provider_type, Some("key".into()))
    }

    async fn model(provider: ProviderConfig) -> ProviderModel {
        completion_model(&provider, "probe-model").await.unwrap()
    }

    #[tokio::test]
    async fn every_keyed_provider_builds_offline() {
        for route in provider_catalog::PROVIDERS {
            if route.sign_in() {
                continue;
            }
            let mut provider = config(route.id);
            if route.base_url_required() {
                provider.base_url = Some("https://gateway.example/v1".into());
            }
            let built = completion_model(&provider, "probe-model").await;
            assert!(built.is_ok(), "{} failed: {:?}", route.id, built.err());
        }
    }

    #[tokio::test]
    async fn a_missing_key_names_the_provider() {
        let error = completion_model(&ProviderConfig::new("deepseek", None), "m")
            .await
            .err()
            .unwrap();
        assert_eq!(error, AgentError::MissingApiKey("DeepSeek"));
    }

    #[tokio::test]
    async fn an_unknown_provider_type_is_named_in_the_error() {
        let error = completion_model(
            &ProviderConfig::new("does-not-exist", Some("key".into())),
            "m",
        )
        .await
        .err()
        .unwrap();
        assert_eq!(
            error,
            AgentError::InvalidProvider("Unknown provider: does-not-exist".into())
        );
    }

    #[tokio::test]
    async fn local_providers_build_without_a_key() {
        for id in ["ollama", "llamacpp", "lmstudio"] {
            assert!(
                completion_model(&ProviderConfig::new(id, None), "m")
                    .await
                    .is_ok()
            );
        }
    }

    #[tokio::test]
    async fn custom_rows_require_a_base_url() {
        for id in ["custom_openai", "custom_anthropic", "azure"] {
            let error = completion_model(&config(id), "m").await.err().unwrap();
            assert!(matches!(error, AgentError::InvalidProvider(_)), "{id}");
        }
    }

    #[tokio::test]
    async fn the_api_style_picks_the_openai_route() {
        let mut provider = config("custom_openai");
        provider.base_url = Some("https://gateway.example/v1".into());
        assert!(model(provider.clone()).await.responses_api);
        provider.api_style = Some("chat_completions".into());
        let chat = model(provider).await;
        assert!(!chat.responses_api);
        assert!(chat.move_tool_images);
        assert!(model(config("openai")).await.responses_api);
    }

    #[tokio::test]
    async fn chat_style_wires_move_tool_images() {
        for id in [
            "openrouter",
            "deepseek",
            "minimax",
            "galadriel",
            "ollama",
            "cohere",
        ] {
            assert!(model(config(id)).await.move_tool_images, "{id}");
        }
        for id in ["openai", "anthropic", "gemini", "xai", "llamacpp"] {
            assert!(!model(config(id)).await.move_tool_images, "{id}");
        }
    }

    #[test]
    fn bare_host_dialects_drop_a_typed_v1() {
        assert_eq!(
            dialect_base_url(&openai_wire::MISTRAL, "https://api.mistral.ai/v1"),
            "https://api.mistral.ai"
        );
        assert_eq!(
            dialect_base_url(&openai_wire::DEEPSEEK, "https://api.deepseek.com/v1"),
            "https://api.deepseek.com/v1"
        );
    }

    fn params(json: Option<&str>) -> SamplingParameters {
        SamplingParameters {
            additional_params_json: json.map(str::to_string),
            ..SamplingParameters::default()
        }
    }

    fn leveled(json: Option<&str>, level: ReasoningLevel) -> SamplingParameters {
        SamplingParameters {
            reasoning_level: Some(level),
            ..params(json)
        }
    }

    fn additional(parameters: SamplingParameters) -> Option<serde_json::Value> {
        parameters
            .additional_params_json
            .map(|json| serde_json::from_str(&json).unwrap())
    }

    #[tokio::test]
    async fn openrouter_defaults() {
        let openrouter = model(config("openrouter")).await;
        let tool_free = openrouter.parameters("m", &params(None), false).unwrap();
        assert_eq!(
            additional(tool_free).unwrap()["reasoning"]["effort"],
            "medium"
        );
        let with_tools = openrouter.parameters("m", &params(None), true).unwrap();
        assert!(with_tools.additional_params_json.is_none());
        let image = openrouter
            .parameters("g/gemini-image-preview", &params(Some(r#"{"x":1}"#)), true)
            .unwrap();
        let image = additional(image).unwrap();
        assert_eq!(image["x"], 1);
        assert_eq!(image["modalities"], serde_json::json!(["image", "text"]));
    }

    #[tokio::test]
    async fn gpt5_on_responses_reasons_by_default() {
        let openai = model(config("openai")).await;
        let defaulted = openai.parameters("gpt-5.1", &params(None), true).unwrap();
        assert_eq!(
            additional(defaulted).unwrap()["reasoning"]["effort"],
            "medium"
        );
        let user = openai
            .parameters("gpt-5.1", &params(Some(r#"{"a":1}"#)), true)
            .unwrap();
        assert_eq!(additional(user).unwrap(), serde_json::json!({"a": 1}));
        let other = openai.parameters("gpt-4o", &params(None), true).unwrap();
        assert!(other.additional_params_json.is_none());
    }

    #[tokio::test]
    async fn a_reasoning_level_follows_the_wire_and_replaces_the_defaults() {
        use serde_json::json;
        let openai = model(config("openai")).await;
        let sent = openai
            .parameters("gpt-5.1", &leveled(None, ReasoningLevel::High), true)
            .unwrap();
        assert_eq!(sent.reasoning_level, None);
        assert_eq!(
            additional(sent),
            Some(json!({ "reasoning": { "effort": "high" } }))
        );

        let openrouter = model(config("openrouter")).await;
        let sent = openrouter
            .parameters("m", &leveled(None, ReasoningLevel::Off), false)
            .unwrap();
        assert_eq!(
            additional(sent),
            Some(json!({ "reasoning_effort": "none" }))
        );

        let mut chat = config("custom_openai");
        chat.base_url = Some("https://gateway.example/v1".into());
        chat.api_style = Some("chat_completions".into());
        let sent = model(chat)
            .await
            .parameters(
                "m",
                &leveled(Some(r#"{"seed":1}"#), ReasoningLevel::Low),
                true,
            )
            .unwrap();
        assert_eq!(
            additional(sent),
            Some(json!({ "seed": 1, "reasoning_effort": "low" }))
        );
    }

    #[tokio::test]
    async fn anthropic_levels_keep_readable_thinking_unless_off() {
        use serde_json::json;
        let mut provider = config("custom_anthropic");
        provider.base_url = Some("https://gateway.example".into());
        let anthropic = model(provider).await;
        let low = anthropic
            .parameters("claude-opus-5-5", &leveled(None, ReasoningLevel::Low), true)
            .unwrap();
        let low = additional(low).unwrap();
        assert_eq!(low["output_config"], json!({ "effort": "low" }));
        assert_eq!(low["thinking"]["type"], "adaptive");
        let off = anthropic
            .parameters(
                "claude-sonnet-5-5",
                &leveled(None, ReasoningLevel::Off),
                true,
            )
            .unwrap();
        assert_eq!(
            additional(off),
            Some(json!({ "thinking": { "type": "between_tools" } }))
        );
    }

    #[tokio::test]
    async fn providers_without_a_reasoning_control_ignore_the_level() {
        let gemini = model(config("gemini")).await;
        let sent = gemini
            .parameters("gemini-3-pro", &leveled(None, ReasoningLevel::High), true)
            .unwrap();
        assert!(sent.additional_params_json.is_none());
    }

    #[tokio::test]
    async fn anthropic_fills_max_tokens() {
        let mut provider = config("custom_anthropic");
        provider.base_url = Some("https://gateway.example".into());
        let anthropic = model(provider).await;
        let filled = anthropic
            .parameters("claude-sonnet-4-5", &params(None), true)
            .unwrap();
        assert!(filled.max_tokens.is_some());
    }
}
