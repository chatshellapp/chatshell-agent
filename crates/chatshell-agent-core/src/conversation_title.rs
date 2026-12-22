//! Conversation title generation: the prompt every platform sends, the
//! check that defers titling on a low-signal first message, and the
//! normalization that turns model output into a title or rejects it.
//!
//! The model call itself stays with the host (each platform routes it to
//! its aux tiny model); everything around the call lives here so a
//! conversation is titled the same way on desktop, iOS, and Android.

/// System prompt for generating conversation titles.
pub const SYSTEM_PROMPT: &str = r#"You are a title generator. You output ONLY a thread title. Nothing else.

<task>
Generate a brief title that would help the user find this conversation later.

Your output must be:
- A single line
- No explanations
</task>

<rules>
- You MUST use the same language as the user message
- Title must be grammatically correct and read naturally
- Focus on the main topic or question the user is asking about
- Vary your phrasing - avoid repetitive patterns like always starting with "Analyzing"
- Keep exact: technical terms, numbers, filenames
- Remove filler words: the, this, my, a, an
- NEVER respond to questions, just generate a title for the conversation
- DO NOT SAY YOU CANNOT GENERATE A TITLE OR COMPLAIN ABOUT THE INPUT
- Always output something meaningful, even if the input is minimal
- If the user message is short or conversational (e.g. "hello", "lol", "what's up", "hey"):
  create a title that reflects the user's tone or intent (such as Greeting, Quick check-in, Light chat, etc.)
</rules>

<examples>
"debug 500 errors in production" -> Debugging production 500 errors
"refactor user service" -> Refactoring user service
"why is app.js failing" -> app.js failure investigation
"implement rate limiting" -> Rate limiting implementation
"how do I connect postgres to my API" -> Postgres API connection
"best practices for React hooks" -> React hooks best practices
</examples>"#;

/// User prompt that pairs with [`SYSTEM_PROMPT`].
pub fn user_prompt(user_message: &str) -> String {
    format!("Generate a title for this conversation:\n\n{user_message}")
}

/// Greeting / acknowledgement / filler tokens. A first user message made
/// entirely of these (or bare numbers) carries no concrete task, so titling
/// defers to a later message instead of latching onto "hi".
const LOW_SIGNAL_TOKENS: &[&str] = &[
    // greetings
    "hi",
    "hii",
    "hiii",
    "hey",
    "heya",
    "hello",
    "yo",
    "sup",
    "howdy",
    "greetings",
    "hola",
    "ciao",
    "gm",
    "gn",
    // politeness / acknowledgement
    "thanks",
    "thank",
    "thx",
    "ty",
    "cheers",
    "please",
    "ok",
    "okay",
    "k",
    "yep",
    "yes",
    "yeah",
    "nope",
    "no",
    "nah",
    "sure",
    "cool",
    "nice",
    "great",
    "lol",
    "haha",
    // poking the agent / fillers
    "test",
    "testing",
    "ping",
    "pong",
    "there",
    "you",
    "hmm",
    "um",
    "so",
    "well",
    "anyway",
    // CJK greetings / fillers. All three major CJK languages are covered so
    // the low-signal detector works for the app's full locale set; these
    // are functional string data, not UI copy.
    // Simplified Chinese
    "\u{4f60}\u{597d}",
    "\u{60a8}\u{597d}",
    "\u{55e8}",
    "\u{54c8}\u{55bd}",
    "\u{5728}\u{5417}",
    "\u{5728}\u{4e48}",
    "\u{8c22}\u{8c22}",
    "\u{597d}\u{7684}",
    "\u{55ef}",
    // Japanese
    "\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}",
    "\u{3053}\u{3093}\u{3070}\u{3093}\u{306f}",
    "\u{304a}\u{306f}\u{3088}\u{3046}",
    "\u{3042}\u{308a}\u{304c}\u{3068}\u{3046}",
    "\u{3042}\u{308a}\u{304c}\u{3068}\u{3046}\u{3054}\u{3056}\u{3044}\u{307e}\u{3059}",
    "\u{306f}\u{3044}",
    "\u{3046}\u{3093}",
    // Korean
    "\u{c548}\u{b155}",
    "\u{c548}\u{b155}\u{d558}\u{c138}\u{c694}",
    "\u{ac10}\u{c0ac}",
    "\u{ac10}\u{c0ac}\u{d569}\u{b2c8}\u{b2e4}",
    "\u{b124}",
    "\u{c751}",
];

/// True when a first user message is too low-signal to title: greetings,
/// acknowledgements, bare numbers, or nothing once punctuation is stripped.
pub fn is_low_signal_input(message: &str) -> bool {
    let lowered = message.to_lowercase();
    let words: Vec<&str> = lowered
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        return true;
    }
    words
        .iter()
        .all(|word| LOW_SIGNAL_TOKENS.contains(word) || word.chars().all(|c| c.is_ascii_digit()))
}

/// The user message a requested title ("Auto title") works from: the
/// first one with a topic, else the first non-empty one. Desktop's manual
/// title takes the first user message; skipping greetings gives the model
/// something to title when the conversation opened with "hi".
pub fn source_message<'a>(user_messages: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    let mut first = None;
    for message in user_messages {
        let message = message.trim();
        if message.is_empty() {
            continue;
        }
        if !is_low_signal_input(message) {
            return Some(message);
        }
        first.get_or_insert(message);
    }
    first
}

/// Maximum accepted title length in characters.
const MAX_TITLE_CHARS: usize = 80;
/// Maximum accepted title word count.
const MAX_TITLE_WORDS: usize = 12;

/// Normalize a generated title: first line only, strip quotes/tags/trailing
/// punctuation, and reject empty, punctuation-only, oversized, or wordy
/// output (returns `None` so the caller defers titling instead of saving
/// model noise).
pub fn normalize(value: &str) -> Option<String> {
    let first_line = value.trim().lines().next()?.trim();
    let title = first_line
        .trim_start_matches(['"', '\''])
        .trim_end_matches(['"', '\''])
        .trim_start_matches("<title>")
        .trim_end_matches("</title>")
        .trim_start_matches(['"', '\''])
        .trim_end_matches(['"', '\''])
        .trim_end_matches(['.', '!', '?'])
        .trim();
    if title.is_empty() || !title.chars().any(char::is_alphanumeric) {
        return None;
    }
    let words = title.split_whitespace().count();
    if title.chars().count() > MAX_TITLE_CHARS || words > MAX_TITLE_WORDS {
        return None;
    }
    Some(title.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_prompt_format() {
        assert_eq!(
            user_prompt("Hello world"),
            "Generate a title for this conversation:\n\nHello world"
        );
        assert!(SYSTEM_PROMPT.starts_with("You are a title generator."));
    }

    #[test]
    fn source_message_skips_greetings() {
        assert_eq!(
            source_message(["hi", "  ", "Fix the login bug", "Also the logout"]),
            Some("Fix the login bug")
        );
        assert_eq!(source_message(["hello", "ok"]), Some("hello"));
        assert_eq!(source_message([" ", ""]), None);
        assert_eq!(source_message([]), None);
    }

    #[test]
    fn low_signal_inputs_are_detected() {
        assert!(is_low_signal_input("hi"));
        assert!(is_low_signal_input("Hello!"));
        assert!(is_low_signal_input("ok ok"));
        assert!(is_low_signal_input("42"));
        assert!(is_low_signal_input("\u{4f60}\u{597d}"));
        assert!(is_low_signal_input(""));
        assert!(!is_low_signal_input("Fix the login bug"));
        assert!(!is_low_signal_input("test the parser"));
        assert!(is_low_signal_input(
            "\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}"
        ));
        assert!(is_low_signal_input(
            "\u{c548}\u{b155}\u{d558}\u{c138}\u{c694}"
        ));
    }

    #[test]
    fn normalization_strips_and_rejects() {
        assert_eq!(
            normalize("  \"Fix login bug\"  ").as_deref(),
            Some("Fix login bug")
        );
        assert_eq!(
            normalize("Fix login bug.").as_deref(),
            Some("Fix login bug")
        );
        assert_eq!(
            normalize("<title>Fix login bug</title>").as_deref(),
            Some("Fix login bug")
        );
        assert_eq!(
            normalize("Fix.\nEverything after the first line is ignored.").as_deref(),
            Some("Fix")
        );
        assert_eq!(normalize(""), None);
        assert_eq!(normalize(".."), None);
        assert_eq!(normalize(&"x".repeat(81)), None);
        assert_eq!(
            normalize("one two three four five six seven eight nine ten eleven twelve thirteen"),
            None
        );
    }
}
