//! Conversation title generation for the mobile apps.
//!
//! The prompt, low-signal check, and normalization are the core's
//! ([`core::conversation_title`]), the ones desktop calls directly; this is
//! their FFI surface. The model call stays with the host.

use chatshell_agent_core as core;
use core::conversation_title;

/// System and user prompts for one title-generation call.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct TitlePrompt {
    pub system: String,
    pub user: String,
}

/// Prompts that ask a model to title a conversation from its first user
/// message.
#[uniffi::export]
pub fn conversation_title_prompt(user_message: String) -> TitlePrompt {
    TitlePrompt {
        system: conversation_title::SYSTEM_PROMPT.to_string(),
        user: conversation_title::user_prompt(&user_message),
    }
}

/// True when a user message is too low-signal to title (greetings,
/// acknowledgements, bare numbers); titling should wait for a later message.
#[uniffi::export]
pub fn is_low_signal_title_input(message: String) -> bool {
    conversation_title::is_low_signal_input(&message)
}

/// Turns raw model output into a title, or `None` when the output is unusable
/// and titling should retry on a later message.
#[uniffi::export]
pub fn normalize_conversation_title(raw: String) -> Option<String> {
    conversation_title::normalize(&raw)
}
