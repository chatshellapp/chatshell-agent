//! The `read` tool's image questions for the mobile apps, whose `read`
//! runs in the app: one call to the auxiliary vision model with core's
//! prompt (core `tools::image_question`), the call desktop makes.

use super::*;
use chatshell_agent_core as core;

/// Ask `model` of `provider` one `question` about `image` (base64 and its
/// MIME type). Errors when the provider fails or answers nothing.
#[uniffi::export]
pub async fn ask_vision_model(
    provider: ProviderConfig,
    model: String,
    image: ChatMessageImage,
    question: String,
) -> Result<String, AgentError> {
    let bytes = base64::Engine::decode(&base64::engine::general_purpose::STANDARD, &image.base64)
        .map_err(|e| AgentError::InvalidProvider {
        message: format!("the image is not valid base64: {e}"),
    })?;
    let input = core::tools::image_question::ImageInput {
        bytes,
        mime_type: image.media_type,
    };
    let provider: core::ProviderConfig = provider.into();
    let (tx, rx) = tokio::sync::oneshot::channel();
    RUNTIME.spawn(async move {
        let answer =
            core::tools::image_question::ask_vision_model(&provider, &model, input, &question)
                .await;
        let _ = tx.send(answer);
    });
    rx.await
        .unwrap_or_else(|_| Err("runtime dropped".to_string()))
        .map_err(|message| AgentError::Provider { message })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn invalid_base64_is_rejected_before_any_request() {
        let result = ask_vision_model(
            ProviderConfig {
                provider_type: "custom_openai".into(),
                api_key: None,
                base_url: Some("http://127.0.0.1:9".into()),
                api_style: None,
            },
            "m".into(),
            ChatMessageImage {
                base64: "%%%".into(),
                media_type: "image/png".into(),
            },
            "q".into(),
        )
        .await;
        assert!(
            matches!(result, Err(AgentError::InvalidProvider { .. })),
            "{result:?}"
        );
    }
}
