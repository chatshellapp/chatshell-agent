//! The translation page's language rules and prompts for the mobile apps.
//!
//! The catalog, locale mapping, target-slot rules, language-pair and
//! suggestion rules, prompts, and reasoning stripping are the core's
//! ([`core::translation`]); this is their FFI surface. Detection is
//! [`crate::language_detect`].

use chatshell_agent_core as core;
use core::translation as tr;

/// One catalog language: its code and English name (used in prompts).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TranslationLanguage {
    pub code: String,
    pub english_name: String,
}

/// The synced `settings` keys of the translation page.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TranslationSettingKeys {
    pub primary: String,
    pub secondary: String,
    pub recent: String,
    pub last_target: String,
    pub set_by_user: String,
    pub hint_dismissed: String,
    pub dismissed_suggestions: String,
    /// Whether translations fix list and table formatting as Markdown.
    pub format_markdown: String,
}

/// Fixed values of the translation page.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TranslationConstants {
    /// Source code meaning "detect the source language".
    pub auto_language: String,
    pub max_recent_languages: u32,
    pub primary_suggestion_streak: u32,
    pub setting_keys: TranslationSettingKeys,
}

/// Which action-bar button a translation targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum TranslationSlot {
    Primary,
    Secondary,
    Other,
}

impl From<tr::TargetSlot> for TranslationSlot {
    fn from(s: tr::TargetSlot) -> Self {
        match s {
            tr::TargetSlot::Primary => Self::Primary,
            tr::TargetSlot::Secondary => Self::Secondary,
            tr::TargetSlot::Other => Self::Other,
        }
    }
}

impl From<TranslationSlot> for tr::TargetSlot {
    fn from(s: TranslationSlot) -> Self {
        match s {
            TranslationSlot::Primary => Self::Primary,
            TranslationSlot::Secondary => Self::Secondary,
            TranslationSlot::Other => Self::Other,
        }
    }
}

/// The user's two translation languages.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TranslationPair {
    pub primary: String,
    pub secondary: Option<String>,
}

impl From<tr::LanguagePair> for TranslationPair {
    fn from(p: tr::LanguagePair) -> Self {
        Self {
            primary: p.primary,
            secondary: p.secondary,
        }
    }
}

impl From<TranslationPair> for tr::LanguagePair {
    fn from(p: TranslationPair) -> Self {
        tr::LanguagePair::new(p.primary, p.secondary)
    }
}

/// The primary-language suggestion state.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TranslationSuggestion {
    pub streak_language: Option<String>,
    pub streak_count: u32,
    pub dismissed: Vec<String>,
    pub suggestion: Option<String>,
}

impl From<tr::SuggestionTracker> for TranslationSuggestion {
    fn from(t: tr::SuggestionTracker) -> Self {
        let (streak_language, streak_count) = match t.streak {
            Some((language, count)) => (Some(language), count),
            None => (None, 0),
        };
        Self {
            streak_language,
            streak_count,
            dismissed: t.dismissed,
            suggestion: t.suggestion,
        }
    }
}

impl From<TranslationSuggestion> for tr::SuggestionTracker {
    fn from(t: TranslationSuggestion) -> Self {
        Self {
            streak: t.streak_language.map(|l| (l, t.streak_count)),
            dismissed: t.dismissed,
            suggestion: t.suggestion,
        }
    }
}

/// The two languages a fresh install starts with.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct TranslationDefaults {
    pub primary: String,
    pub secondary: Option<String>,
}

/// The language catalog, in picker order.
#[uniffi::export]
pub fn translation_languages() -> Vec<TranslationLanguage> {
    tr::LANGUAGES
        .iter()
        .map(|(code, name)| TranslationLanguage {
            code: (*code).to_string(),
            english_name: (*name).to_string(),
        })
        .collect()
}

/// Fixed values and setting keys of the translation page.
#[uniffi::export]
pub fn translation_constants() -> TranslationConstants {
    use tr::setting_keys as k;
    TranslationConstants {
        auto_language: tr::AUTO_LANGUAGE.to_string(),
        max_recent_languages: tr::MAX_RECENT_LANGUAGES as u32,
        primary_suggestion_streak: tr::PRIMARY_SUGGESTION_STREAK,
        setting_keys: TranslationSettingKeys {
            primary: k::PRIMARY.to_string(),
            secondary: k::SECONDARY.to_string(),
            recent: k::RECENT.to_string(),
            last_target: k::LAST_TARGET.to_string(),
            set_by_user: k::SET_BY_USER.to_string(),
            hint_dismissed: k::HINT_DISMISSED.to_string(),
            dismissed_suggestions: k::DISMISSED_SUGGESTIONS.to_string(),
            format_markdown: k::FORMAT_MARKDOWN.to_string(),
        },
    }
}

/// A locale tag onto the catalog, or `None`.
#[uniffi::export]
pub fn translation_map_locale(tag: String) -> Option<String> {
    tr::map_locale(&tag)
}

/// The starting language pair from the system's preferred languages.
#[uniffi::export]
pub fn translation_default_languages(preferred: Vec<String>) -> TranslationDefaults {
    let (primary, secondary) = tr::default_languages(&preferred);
    TranslationDefaults { primary, secondary }
}

/// The catalog language for a detection, or `None` when uncertain.
#[uniffi::export]
pub fn translation_resolve_detected(
    language: Option<String>,
    reliable: bool,
    user_languages: Vec<String>,
) -> Option<String> {
    tr::resolve_detected(language.as_deref(), reliable, &user_languages)
}

/// The main target button.
#[uniffi::export]
pub fn translation_main_slot(
    source: Option<String>,
    primary: String,
    secondary: Option<String>,
    last_target: TranslationSlot,
    other: Option<String>,
) -> TranslationSlot {
    tr::main_slot(
        source.as_deref(),
        &primary,
        secondary.as_deref(),
        last_target.into(),
        other.as_deref(),
    )
    .into()
}

/// The alternate target button, if any.
#[uniffi::export]
pub fn translation_alternate_slot(
    main: TranslationSlot,
    secondary: Option<String>,
) -> Option<TranslationSlot> {
    tr::alternate_slot(main.into(), secondary.as_deref()).map(Into::into)
}

/// Portuguese variants count as one language, as do exact matches.
#[uniffi::export]
pub fn translation_same_language(a: String, b: String) -> bool {
    tr::same_language(&a, &b)
}

/// A stored language list, catalog codes only.
#[uniffi::export]
pub fn translation_parse_language_list(value: Option<String>) -> Vec<String> {
    tr::parse_language_list(value.as_deref())
}

/// A language list as stored.
#[uniffi::export]
pub fn translation_encode_language_list(list: Vec<String>) -> String {
    tr::encode_language_list(&list)
}

/// A language pair, normalized so it never holds the same language twice.
#[uniffi::export]
pub fn translation_pair(primary: String, secondary: Option<String>) -> TranslationPair {
    tr::LanguagePair::new(primary, secondary).into()
}

/// The pair with a new primary language.
#[uniffi::export]
pub fn translation_pair_set_primary(pair: TranslationPair, code: String) -> TranslationPair {
    tr::LanguagePair::from(pair).with_primary(&code).into()
}

/// The pair with a new secondary language, or `None` when nothing changed.
#[uniffi::export]
pub fn translation_pair_set_secondary(
    pair: TranslationPair,
    code: String,
) -> Option<TranslationPair> {
    tr::LanguagePair::from(pair)
        .with_secondary(&code)
        .map(Into::into)
}

/// The pair with its languages swapped.
#[uniffi::export]
pub fn translation_pair_swapped(pair: TranslationPair) -> TranslationPair {
    tr::LanguagePair::from(pair).swapped().into()
}

/// The suggestion state after one translation.
#[uniffi::export]
pub fn translation_suggestion_record(
    state: TranslationSuggestion,
    source: Option<String>,
    target: String,
    primary: String,
) -> TranslationSuggestion {
    tr::SuggestionTracker::from(state)
        .record(source.as_deref(), &target, &primary)
        .into()
}

/// The suggestion state after the user accepted or dismissed it.
#[uniffi::export]
pub fn translation_suggestion_resolved(
    state: TranslationSuggestion,
    accepted: bool,
) -> TranslationSuggestion {
    tr::SuggestionTracker::from(state).resolved(accepted).into()
}

/// The translation system prompt; `format_markdown` adds the rules that
/// turn list- and table-like text into standard Markdown.
#[uniffi::export]
pub fn translation_system_prompt(source: String, target: String, format_markdown: bool) -> String {
    tr::system_prompt(&source, &target, format_markdown)
}

/// Whether the saved `format_markdown` setting value turns Markdown
/// formatting on (on unless it reads `"false"`).
#[uniffi::export]
pub fn translation_format_markdown_enabled(value: Option<String>) -> bool {
    tr::format_markdown_enabled(value.as_deref())
}

/// The "Continue in chat" system prompt.
#[uniffi::export]
pub fn translation_continuation_prompt(source: String, target: String) -> String {
    tr::continuation_prompt(&source, &target)
}

/// The continued conversation's title.
#[uniffi::export]
pub fn translation_continuation_title(source: String, target: String, input: String) -> String {
    tr::continuation_title(&source, &target, &input)
}

/// The translation with leading reasoning blocks removed.
#[uniffi::export]
pub fn translation_strip_reasoning(text: String, streaming: bool) -> String {
    tr::strip_reasoning(&text, streaming)
}

/// Request fields that reduce a translation model's reasoning on the
/// provider's wire, most reducing first, each as a JSON object to send as
/// the request's additional parameters. Try them in order, moving on when
/// one is rejected ([`translation_rejects_reasoning_control`]); after the
/// last, send none. Empty for wires without a known control.
#[uniffi::export]
pub fn translation_reasoning_controls(
    provider_type: String,
    api_style: Option<String>,
) -> Vec<String> {
    tr::reasoning_controls(&provider_type, api_style.as_deref())
        .iter()
        .map(serde_json::Value::to_string)
        .collect()
}

/// Whether a translation that failed with `error` before any output was
/// refused for a request field, so the next reasoning control is worth
/// trying.
#[uniffi::export]
pub fn translation_rejects_reasoning_control(error: String) -> bool {
    tr::rejects_reasoning_control(&error)
}
