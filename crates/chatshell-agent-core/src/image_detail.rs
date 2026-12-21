//! The detail level user images are sent with.
//!
//! Images go out without a detail level, so each wire uses its own default
//! (`auto` on OpenAI-style wires). A provider that rejects that default
//! gets an explicit level from [`ImageDetailHook`], applied to every user
//! image of every completion request, including images moved out of tool
//! results (see [`crate::tool_images::ToolResultImagesAsUserContent`]).

use std::sync::Arc;

use rig::message::{ImageDetail, Message, UserContent};

/// The detail level `provider_type` needs on user images, when its wire
/// default does not work. MiniMax rejects `auto` (error 2013) and takes
/// only `low`, `default` or `high`.
pub fn required_image_detail(provider_type: &str) -> Option<ImageDetail> {
    matches!(provider_type, "minimax" | "minimax_cn").then_some(ImageDetail::High)
}

/// Give every user image without a detail level `detail`, in place.
/// Returns whether anything changed.
pub fn set_image_detail(messages: &mut [Arc<Message>], detail: &ImageDetail) -> bool {
    let mut changed = false;
    for message in messages.iter_mut() {
        let missing = matches!(message.as_ref(), Message::User { content } if content.iter().any(
            |block| matches!(block, UserContent::Image(image) if image.detail.is_none())
        ));
        if !missing {
            continue;
        }
        let Message::User { content } = Arc::make_mut(message) else {
            continue;
        };
        for block in content.iter_mut() {
            if let UserContent::Image(image) = block
                && image.detail.is_none()
            {
                image.detail = Some(detail.clone());
                changed = true;
            }
        }
    }
    changed
}

/// Agent hook for providers that need an explicit detail level: applies
/// [`set_image_detail`] to every completion request before it is sent.
/// Register it after [`crate::tool_images::ToolResultImagesAsUserContent`]
/// so the images that hook moves get the level too.
#[derive(Clone, Debug)]
pub struct ImageDetailHook(pub ImageDetail);

impl rig::agent::AgentHook for ImageDetailHook {
    async fn on_dispatch(
        &self,
        _ctx: &rig::agent::HookContext,
        event: rig::agent::DispatchEvent<'_>,
    ) -> rig::agent::DispatchAction {
        let rig::effect::EffectKind::Completion { request, stream } = event.kind else {
            return rig::agent::DispatchAction::Proceed;
        };
        let mut request = request.as_ref().clone();
        if !set_image_detail(&mut request.chat_history, &self.0) {
            return rig::agent::DispatchAction::Proceed;
        }
        rig::agent::DispatchAction::Patch(rig::effect::EffectKind::Completion {
            request: Arc::new(request),
            stream: *stream,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use rig::message::{DocumentSourceKind, Image, ImageMediaType};

    fn image(detail: Option<ImageDetail>) -> UserContent {
        UserContent::Image(Image {
            data: DocumentSourceKind::Base64("aGk=".into()),
            media_type: Some(ImageMediaType::PNG),
            detail,
            native: None,
        })
    }

    fn details(message: &Message) -> Vec<Option<ImageDetail>> {
        let Message::User { content } = message else {
            panic!("expected a user message");
        };
        content
            .iter()
            .filter_map(|block| match block {
                UserContent::Image(image) => Some(image.detail.clone()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn only_minimax_needs_an_explicit_detail() {
        assert_eq!(required_image_detail("minimax"), Some(ImageDetail::High));
        assert_eq!(required_image_detail("minimax_cn"), Some(ImageDetail::High));
        for id in ["openai", "openrouter", "anthropic", "gemini", "ollama"] {
            assert_eq!(required_image_detail(id), None, "{id}");
        }
    }

    #[test]
    fn images_without_a_detail_get_it_and_others_keep_theirs() {
        let mut messages = vec![Arc::new(Message::User {
            content: vec![
                UserContent::text("look"),
                image(None),
                image(Some(ImageDetail::Low)),
            ],
        })];
        assert!(set_image_detail(&mut messages, &ImageDetail::High));
        assert_eq!(
            details(&messages[0]),
            [Some(ImageDetail::High), Some(ImageDetail::Low)]
        );
        assert!(!set_image_detail(&mut messages, &ImageDetail::High));
    }
}
