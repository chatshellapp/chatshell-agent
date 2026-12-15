//! OpenAI Chat Completions-compatible completion models.
//!
//! Built on rig's shared Chat wire, which handles streaming,
//! `reasoning_content` deltas (DeepSeek-style), fragmented tool calls,
//! error envelopes, and reads `usage` leniently: MiniMax's abnormal terminal
//! chunk, whose `usage` lacks `prompt_tokens`, leaves that count unreported
//! instead of failing the turn.
//!
//! Behaviors specific to ChatShell's provider fleet:
//! - custom base URLs for arbitrary OpenAI-compatible endpoints;
//! - tool-result images move into the following user content, since
//!   `tool` messages on this wire must be text on strict endpoints
//!   ([`crate::tool_images::ToolResultImagesAsUserContent`], added by the
//!   agent builders).

use rig::Model;
use rig::http_client::DynHttpClient;
use rig::providers::openai::OpenAIConfig;
use rig::providers::openai::wire::Chat;

pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// The Chat Completions model `model` at `base_url`, authenticated with
/// `api_key` (sent as a bearer token), sending through ChatShell's shared
/// HTTP client.
pub fn completion_model(base_url: &str, api_key: &str, model: &str) -> Model<Chat, DynHttpClient> {
    let config = OpenAIConfig::new(api_key.to_string()).with_base_url(base_url);
    Model::new(config.chat(model), crate::agent::http_transport())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_model_sends_to_the_given_endpoint_and_model() {
        let model = completion_model("https://api.minimax.io/v1", "k", "MiniMax-M2");
        assert_eq!(model.wire.provider.base_url, "https://api.minimax.io/v1");
        assert_eq!(model.wire.model, "MiniMax-M2");
    }
}
