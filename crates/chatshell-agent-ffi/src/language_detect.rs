//! Language detection for the mobile translation pages.
//!
//! The detector is the core's ([`core::language_detect`]), the one desktop
//! calls directly; this is its FFI surface.

use chatshell_agent_core as core;
use core::language_detect;

/// What [`detect_language`] found.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct LanguageDetection {
    /// Translation-language code (e.g. `ja`, `zh-Hant`, `pt`), or `None`
    /// when the language is unsupported or nothing could be detected.
    pub language: Option<String>,
    pub confidence: f64,
    /// Whether the result is trustworthy enough to drive the default button.
    pub reliable: bool,
}

impl From<language_detect::LanguageDetection> for LanguageDetection {
    fn from(value: language_detect::LanguageDetection) -> Self {
        Self {
            language: value.language,
            confidence: value.confidence,
            reliable: value.reliable,
        }
    }
}

/// Detects the dominant language of translation input. Runs locally; no
/// network or model involved.
#[uniffi::export]
pub fn detect_language(text: String) -> LanguageDetection {
    language_detect::detect_language(&text).into()
}
