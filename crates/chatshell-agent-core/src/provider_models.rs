//! Model lists for every provider in [`crate::provider_catalog`], fetched
//! through rig's model listing (OpenRouter's own `/models` for its prices).
//! Shared by desktop, iOS and Android.

use rig::model::ModelList;
use rig::providers::anthropic::AnthropicConfig;
use rig::providers::copilot;
use rig::providers::gemini::GeminiConfig;
use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::wire::{self as openai_wire, Auth, Dialect};
use serde::{Deserialize, Serialize};

use crate::agent::http_transport;
use crate::provider_catalog::{self, Backend, Credential, ModelListing, ProviderRoute};
use crate::provider_model::{api_key, base_url, dialect_base_url};
use crate::types::{AgentError, ProviderConfig};

/// One model a provider offers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct RemoteModel {
    pub id: String,
    /// Display name: the provider's, else derived from the id.
    pub name: String,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub description: Option<String>,
    #[cfg_attr(feature = "ts", ts(optional))]
    pub context_length: Option<u32>,
    /// USD per prompt token, where the provider publishes it.
    #[cfg_attr(feature = "ts", ts(optional))]
    pub prompt_price: Option<f64>,
    /// USD per completion token, where the provider publishes it.
    #[cfg_attr(feature = "ts", ts(optional))]
    pub completion_price: Option<f64>,
}

/// Fetch the chat models `provider` offers. Embedding and rerank models
/// are left out.
pub async fn list_models(provider: &ProviderConfig) -> Result<Vec<RemoteModel>, AgentError> {
    let route = provider_catalog::resolve(&provider.provider_type).ok_or_else(|| {
        AgentError::InvalidProvider(format!("Unknown provider: {}", provider.provider_type))
    })?;
    if route.listing == ModelListing::None {
        return Err(AgentError::InvalidProvider(format!(
            "{} does not list its models",
            route.name
        )));
    }
    let key = api_key(provider, route)?;
    let base_url = base_url(provider, route)?;
    let failed = |error| listing_failed(route, error);

    if route.listing == ModelListing::OpenRouter {
        return openrouter_models(&base_url, &key, route).await;
    }
    let list: ModelList = match route.backend {
        Backend::OpenAi(dialect) => {
            openai_list(dialect, route, &key, &dialect_base_url(dialect, &base_url)).await?
        }
        Backend::Compatible => {
            let dialect = Dialect::gateway(route.id, route.default_base_url, "");
            openai_list(&dialect, route, &key, &base_url).await?
        }
        Backend::Anthropic(dialect) => AnthropicConfig::with_key(dialect, key)
            .with_base_url(&base_url)
            .connect(http_transport())
            .list_models()
            .await
            .map_err(failed)?,
        Backend::Gemini => GeminiConfig::new(key)
            .with_base_url(base_url)
            .connect(http_transport())
            .list_models()
            .await
            .map_err(failed)?,
        // `/api/tags` also reports each model's size, which rig's listing
        // leaves out.
        Backend::Ollama => return ollama_models(&base_url, &key, route).await,
        Backend::Cohere => {
            // Cohere lists its models on its OpenAI Compatibility API.
            OpenAIConfig::with_key(&openai_wire::COHERE, key)
                .connect(http_transport())
                .list_models()
                .await
                .map_err(failed)?
        }
        Backend::ChatGpt => {
            let context = crate::provider_auth::auth_context(route.backend, route.name).await?;
            let slugs = rig::client::chatgpt_models::account_models(&context, &http_transport())
                .await
                .map_err(failed)?;
            ModelList::new(
                slugs
                    .into_iter()
                    .map(rig::model::ModelInfo::from_id)
                    .collect(),
            )
        }
        Backend::Copilot => {
            let context = crate::provider_auth::auth_context(route.backend, route.name).await?;
            OpenAIConfig::with_key(&copilot::wire::DIALECT, context.api_key.expose().to_owned())
                .with_base_url(
                    context
                        .api_base
                        .unwrap_or_else(|| copilot::wire::DIALECT.base_url.to_string()),
                )
                .connect(http_transport())
                .list_models()
                .await
                .map_err(failed)?
        }
        Backend::Azure => unreachable!("Azure lists no models"),
    };
    Ok(list
        .into_iter()
        .filter(|model| !is_embedding_model(&model.id))
        .map(|model| RemoteModel {
            name: model
                .name
                .clone()
                .filter(|name| !name.trim().is_empty())
                .unwrap_or_else(|| format_model_display_name(&model.id)),
            id: model.id,
            description: model.description,
            context_length: model.context_length,
            prompt_price: None,
            completion_price: None,
        })
        .collect())
}

async fn openai_list(
    dialect: &Dialect,
    route: &ProviderRoute,
    key: &str,
    base_url: &str,
) -> Result<ModelList, AgentError> {
    let mut config = OpenAIConfig::with_key(dialect, key.to_string()).with_base_url(base_url);
    if route.credential == Credential::OptionalKey {
        config = config.with_auth(Auth::OptionalBearer);
    }
    config
        .connect(http_transport())
        .list_models()
        .await
        .map_err(|error| listing_failed(route, error))
}

fn listing_failed(route: &ProviderRoute, error: rig::error::ProviderError) -> AgentError {
    AgentError::Provider(format!("Failed to fetch {} models: {error}", route.name))
}

#[derive(Deserialize)]
struct OpenRouterModels {
    data: Vec<OpenRouterModel>,
}

#[derive(Deserialize)]
struct OpenRouterModel {
    id: String,
    name: Option<String>,
    description: Option<String>,
    context_length: Option<u32>,
    pricing: Option<OpenRouterPricing>,
}

#[derive(Deserialize)]
struct OpenRouterPricing {
    prompt: Option<String>,
    completion: Option<String>,
}

async fn openrouter_models(
    base_url: &str,
    key: &str,
    route: &ProviderRoute,
) -> Result<Vec<RemoteModel>, AgentError> {
    let failed = |error: String| {
        AgentError::Provider(format!("Failed to fetch {} models: {error}", route.name))
    };
    let attribution = crate::agent::Attribution::for_provider_type(route.id);
    let response = crate::agent::create_http_client_for(attribution)
        .get(format!("{base_url}/models"))
        .bearer_auth(key)
        .send()
        .await
        .map_err(|error| failed(error.to_string()))?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(failed(format!("[HTTP {}] {body}", status.as_u16())));
    }
    let models: OpenRouterModels = response
        .json()
        .await
        .map_err(|error| failed(error.to_string()))?;
    let price = |value: Option<String>| value.and_then(|value| value.parse::<f64>().ok());
    Ok(models
        .data
        .into_iter()
        .map(|model| {
            let pricing = model.pricing;
            let (prompt_price, completion_price) = match pricing {
                Some(pricing) => (price(pricing.prompt), price(pricing.completion)),
                None => (None, None),
            };
            RemoteModel {
                name: model
                    .name
                    .filter(|name| !name.trim().is_empty())
                    .unwrap_or_else(|| format_model_display_name(&model.id)),
                id: model.id,
                description: model.description,
                context_length: model.context_length,
                prompt_price,
                completion_price,
            }
        })
        .collect())
}

#[derive(Deserialize)]
struct OllamaTags {
    models: Vec<OllamaTag>,
}

#[derive(Deserialize)]
struct OllamaTag {
    name: String,
    size: Option<u64>,
}

async fn ollama_models(
    base_url: &str,
    key: &str,
    route: &ProviderRoute,
) -> Result<Vec<RemoteModel>, AgentError> {
    let failed = |error: String| {
        AgentError::Provider(format!("Failed to fetch {} models: {error}", route.name))
    };
    let mut request = crate::agent::create_http_client().get(format!("{base_url}/api/tags"));
    if !key.is_empty() {
        request = request.bearer_auth(key);
    }
    let response = request
        .send()
        .await
        .map_err(|error| failed(error.to_string()))?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        return Err(failed(format!("[HTTP {}] {body}", status.as_u16())));
    }
    let tags: OllamaTags = response
        .json()
        .await
        .map_err(|error| failed(error.to_string()))?;
    Ok(tags
        .models
        .into_iter()
        .filter(|model| !is_embedding_model(&model.name))
        .map(|model| RemoteModel {
            name: format_model_display_name(&model.name),
            description: model
                .size
                .map(|size| format!("Size: {:.2} GB", size as f64 / 1_073_741_824.0)),
            id: model.name,
            context_length: None,
            prompt_price: None,
            completion_price: None,
        })
        .collect())
}

/// Whether a model id names an embedding or rerank model.
pub fn is_embedding_model(model_id: &str) -> bool {
    let lower = model_id.to_lowercase();
    lower.starts_with("text-")
        || lower.contains("embed")
        || lower.starts_with("bge-")
        || lower.starts_with("e5-")
        || lower.starts_with("uae-")
        || lower.starts_with("gte-")
        || lower.contains("llm2vec")
        || lower.contains("retrieval")
        || lower.contains("jina-clip")
        || lower.contains("jina-embeddings")
        || lower.contains("voyage-")
        || lower.contains("rerank")
}

/// A display name for a model id: `gpt-4o-mini` -> `GPT 4o Mini`,
/// `gpt-5.1-codex-max` -> `GPT 5.1 Codex Max`, `gemma3:4b` -> `Gemma3 4B`.
pub fn format_model_display_name(model_id: &str) -> String {
    let mut parts = model_id.splitn(2, ':');
    let base_name = parts.next().unwrap_or(model_id);
    let suffix = parts.next().map(str::to_uppercase);
    let formatted = base_name
        .split('-')
        .map(|part| {
            let lower = part.to_lowercase();
            if matches!(lower.as_str(), "gpt" | "oss") {
                part.to_uppercase()
            } else if part.chars().all(|c| c.is_ascii_digit()) {
                part.to_string()
            } else if part.chars().next().is_some_and(|c| c.is_ascii_digit()) {
                // Digits mixed with letters, as in a version ("4o", "5.1").
                let mut result = String::new();
                for ch in part.chars() {
                    if ch.is_ascii_digit()
                        && !result.is_empty()
                        && !result.ends_with(' ')
                        && !result.ends_with('.')
                    {
                        result.push(' ');
                    }
                    result.push(ch);
                }
                result
            } else {
                let mut chars = part.chars();
                match chars.next() {
                    None => String::new(),
                    Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ");
    match suffix {
        Some(suffix) => format!("{formatted} {suffix}"),
        None => formatted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// Serve one request with `body`, recording the raw request.
    async fn serve_once(body: &'static str) -> (String, Arc<Mutex<String>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let seen = Arc::new(Mutex::new(String::new()));
        let record = Arc::clone(&seen);
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buffer = vec![0u8; 8192];
            let read = socket.read(&mut buffer).await.unwrap();
            *record.lock().unwrap() = String::from_utf8_lossy(&buffer[..read]).into_owned();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        (format!("http://{address}"), seen)
    }

    fn provider(provider_type: &str, base_url: String) -> ProviderConfig {
        ProviderConfig {
            provider_type: provider_type.into(),
            api_key: Some("sk-test".into()),
            base_url: Some(base_url),
            api_style: None,
        }
    }

    #[tokio::test]
    async fn compatible_providers_list_through_rig_and_drop_embeddings() {
        let (url, seen) = serve_once(
            r#"{"object":"list","data":[{"id":"glm-4.6","object":"model"},{"id":"embedding-3","object":"model"}]}"#,
        )
        .await;
        let models = list_models(&provider("yi", format!("{url}/v1")))
            .await
            .unwrap();
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].id, "glm-4.6");
        let request = seen.lock().unwrap().clone();
        assert!(request.starts_with("GET /v1/models"), "{request}");
        assert!(
            request
                .to_lowercase()
                .contains("authorization: bearer sk-test")
        );
    }

    #[tokio::test]
    async fn openrouter_keeps_prices() {
        let (url, _) = serve_once(
            r#"{"data":[{"id":"a/b","name":"B","context_length":1000,"pricing":{"prompt":"0.000001","completion":"0.000002"}}]}"#,
        )
        .await;
        let models = list_models(&provider("openrouter", url)).await.unwrap();
        assert_eq!(models[0].name, "B");
        assert_eq!(models[0].context_length, Some(1000));
        assert_eq!(models[0].prompt_price, Some(0.000001));
    }

    #[tokio::test]
    async fn ollama_lists_local_models_with_sizes() {
        let (url, seen) = serve_once(
            r#"{"models":[{"name":"llama3.2:3b","size":2019390189},{"name":"nomic-embed-text","size":1},{"name":"qwen3:8b"}]}"#,
        )
        .await;
        let mut ollama = provider("ollama", url);
        ollama.api_key = None;
        let models = list_models(&ollama).await.unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].name, "Llama3.2 3B");
        assert_eq!(models[0].description.as_deref(), Some("Size: 1.88 GB"));
        assert_eq!(models[1].description, None);
        assert!(seen.lock().unwrap().starts_with("GET /api/tags"));
    }

    #[tokio::test]
    async fn anthropic_lists_with_anthropic_headers() {
        let (url, seen) = serve_once(
            r#"{"data":[{"id":"claude-x","display_name":"Claude X","type":"model","created_at":"2026-01-01T00:00:00Z"}],"has_more":false,"first_id":"claude-x","last_id":"claude-x"}"#,
        )
        .await;
        let models = list_models(&provider("anthropic", url)).await.unwrap();
        assert_eq!(models[0].id, "claude-x");
        assert_eq!(models[0].name, "Claude X");
        let request = seen.lock().unwrap().to_lowercase();
        assert!(request.starts_with("get /v1/models"), "{request}");
        assert!(request.contains("x-api-key: sk-test"), "{request}");
        assert!(request.contains("anthropic-version"), "{request}");
    }

    #[tokio::test]
    async fn http_errors_name_the_provider_and_status() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut buffer = vec![0u8; 4096];
            let _ = socket.read(&mut buffer).await;
            let body = r#"{"error":{"message":"bad key"}}"#;
            let response = format!(
                "HTTP/1.1 401 Unauthorized\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });
        let error = list_models(&provider("deepseek", format!("http://{address}")))
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("DeepSeek"), "{error}");
        assert!(error.contains("401"), "{error}");
    }

    #[tokio::test]
    async fn providers_without_listing_say_so() {
        let error = list_models(&provider("azure", "https://x".into()))
            .await
            .unwrap_err();
        assert!(matches!(error, AgentError::InvalidProvider(_)));
    }

    #[test]
    fn display_names() {
        assert_eq!(format_model_display_name("gpt-4"), "GPT 4");
        assert_eq!(format_model_display_name("gpt-4o-mini"), "GPT 4o Mini");
        assert_eq!(format_model_display_name("claude-3-opus"), "Claude 3 Opus");
        assert_eq!(format_model_display_name("gpt-oss:20b"), "GPT OSS 20B");
    }
}
