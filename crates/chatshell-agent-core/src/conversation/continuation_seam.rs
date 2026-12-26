//! The seam where a continuation's text meets the cut-off reply it
//! continues.
//!
//! Models asked to carry on often open with an ellipsis ("...the forces"),
//! repeat the reply's last words, or drop the space a new word needs
//! ("stone" + "He"). [`ContinuationSeam`] looks at the start of the
//! continuation's text, against the reply's last text, and fixes the join
//! before anything is shown or saved: it removes a leading ellipsis,
//! removes text that repeats the end of the reply, and adds the space a new
//! word or sentence needs. After the seam it passes text through unchanged.
//!
//! Shown the reply's whole text, a model often leaves out the space a new
//! word needs, and that cannot be told from a word cut mid-way. So the
//! continuation request asks it to start by writing the reply's last words
//! again ([`restated_words`]): the seam removes them, and what follows keeps
//! the model's own spacing.
//!
//! It holds back only while the text so far could still turn out to repeat
//! the reply's end, so most continuations stream without delay.

/// How far back in the reply a repetition may start, in characters.
const OVERLAP_WINDOW_CHARS: usize = 400;

/// The shortest repetition removed, in characters: shorter matches are as
/// likely to be the model starting a new sentence with a common word.
const MIN_OVERLAP_CHARS: usize = 12;

/// The most text held back while it still matches the reply's end, in
/// bytes; past it the text goes out as it is.
const MAX_HELD_BYTES: usize = 1024;

/// How many characters a continuation request asks the model to write
/// again, at least, when the last line has them.
const RESTATED_MIN_CHARS: usize = 20;

/// The most characters it asks for: a longer last word (a URL) is not
/// worth repeating.
const RESTATED_MAX_CHARS: usize = 120;

/// The last words of `text` a continuation request asks the model to
/// write again before it goes on: the seam removes them, and what follows
/// keeps the model's own spacing, which tells a word cut mid-way from one
/// that was finished. The shortest end of the last line from a word start
/// with at least [`RESTATED_MIN_CHARS`] characters, or the whole line when
/// it is shorter, without trailing spaces; empty when the text ends with a
/// line break (nothing to join) or a longer word.
pub fn restated_words(text: &str) -> &str {
    if text.ends_with('\n') {
        return "";
    }
    let line = text[text.rfind('\n').map_or(0, |index| index + 1)..].trim_end();
    let mut previous = None;
    let word_starts: Vec<usize> = line
        .char_indices()
        .filter_map(|(index, c)| {
            let starts = previous.is_none_or(is_boundary) && !c.is_whitespace();
            previous = Some(c);
            starts.then_some(index)
        })
        .collect();
    let words = word_starts
        .iter()
        .rev()
        .map(|&start| &line[start..])
        .find(|words| words.chars().count() >= RESTATED_MIN_CHARS)
        .or_else(|| word_starts.first().map(|&start| &line[start..]))
        .unwrap_or("");
    if words.chars().count() > RESTATED_MAX_CHARS {
        return "";
    }
    words
}

/// Fixes the start of a continuation's text; see the module docs.
#[derive(Debug)]
pub struct ContinuationSeam {
    /// The end of the reply's text, at most [`OVERLAP_WINDOW_CHARS`] long.
    tail: String,
    /// Whether the reply's text ended right after a word start, so the
    /// whole tail counts as a word boundary.
    tail_starts_at_boundary: bool,
    /// The words the request asked the model to write again
    /// ([`restated_words`]); removed at any length.
    restated: String,
    held: String,
    done: bool,
}

impl ContinuationSeam {
    /// A seam after `reply_text`, the text the continued reply ends with.
    /// `None` when it has none: there is nothing to join.
    pub fn after(reply_text: &str) -> Option<Self> {
        if reply_text.trim().is_empty() {
            return None;
        }
        let start = reply_text
            .char_indices()
            .rev()
            .nth(OVERLAP_WINDOW_CHARS - 1)
            .map_or(0, |(index, _)| index);
        let tail_starts_at_boundary = start == 0
            || reply_text[..start]
                .chars()
                .next_back()
                .is_some_and(is_boundary);
        Some(Self {
            tail: reply_text[start..].to_string(),
            tail_starts_at_boundary,
            restated: restated_words(reply_text).to_string(),
            held: String::new(),
            done: false,
        })
    }

    /// The seam is behind: text passes through unchanged.
    pub fn is_done(&self) -> bool {
        self.done
    }

    /// Take the next text delta; returns the text to show and save now
    /// (empty while it is held back).
    pub fn push(&mut self, delta: &str) -> String {
        if self.done {
            return delta.to_string();
        }
        self.held.push_str(delta);
        self.resolve(false).unwrap_or_default()
    }

    /// The text ended or something other than text came next: whatever is
    /// held goes out, fixed as far as it can be.
    pub fn flush(&mut self) -> String {
        if self.done {
            return String::new();
        }
        self.resolve(true).unwrap_or_default()
    }

    /// The fixed text once it is decided, `None` while it must wait.
    fn resolve(&mut self, end: bool) -> Option<String> {
        let end = end || self.held.len() >= MAX_HELD_BYTES;
        let (rest, had_ellipsis) = strip_leading_ellipsis(&self.held);
        if rest.trim().is_empty() && !end {
            return None;
        }
        let trimmed = rest.trim_start();
        let mut repeated = false;
        let mut text = rest;
        let restated = self.restated.as_str();
        if !restated.is_empty() && trimmed.starts_with(restated) {
            text = &trimmed[restated.len()..];
            repeated = true;
        } else if !restated.is_empty() && restated.starts_with(trimmed) && !end {
            return None;
        } else {
            match self.overlap(trimmed) {
                Overlap::Repeats(len) => {
                    text = &trimmed[len..];
                    repeated = true;
                }
                Overlap::MayRepeat if !end => return None,
                Overlap::MayRepeat | Overlap::None => {}
            }
        }
        // A removed repetition with nothing after it yet: what follows
        // still needs its join fixed.
        if repeated && text.trim().is_empty() && !end {
            return None;
        }
        let mut out = String::new();
        if repeated {
            // The model wrote the reply's end again, as its request asks
            // ([`restated_words`]): what follows is spaced as the model
            // spaced it, mid-word or not.
            let text = if self.tail.ends_with(char::is_whitespace) {
                text.trim_start()
            } else {
                text
            };
            out.push_str(text);
            self.done = true;
            self.held.clear();
            return Some(out);
        }
        if needs_space(&self.tail, text, had_ellipsis) {
            out.push(' ');
        }
        out.push_str(if had_ellipsis {
            text.trim_start()
        } else {
            text
        });
        self.done = true;
        self.held.clear();
        Some(out)
    }

    /// Whether `text` repeats the tail's end from some word start on.
    fn overlap(&self, text: &str) -> Overlap {
        if text.is_empty() {
            return Overlap::MayRepeat;
        }
        let mut may_repeat = false;
        for (index, _) in self.tail.char_indices() {
            if !self.word_starts_at(index) {
                continue;
            }
            let suffix = &self.tail[index..];
            if suffix.chars().count() < MIN_OVERLAP_CHARS {
                break;
            }
            if text.starts_with(suffix) {
                // The longest repetition comes first.
                return if may_repeat {
                    Overlap::MayRepeat
                } else {
                    Overlap::Repeats(suffix.len())
                };
            }
            if suffix.starts_with(text) {
                may_repeat = true;
            }
        }
        if may_repeat {
            Overlap::MayRepeat
        } else {
            Overlap::None
        }
    }

    fn word_starts_at(&self, index: usize) -> bool {
        let Some(first) = self.tail[index..].chars().next() else {
            return false;
        };
        if first.is_whitespace() {
            return false;
        }
        match self.tail[..index].chars().next_back() {
            None => self.tail_starts_at_boundary,
            Some(previous) => is_boundary(previous),
        }
    }
}

enum Overlap {
    /// The text starts by repeating this many bytes of the tail's end.
    Repeats(usize),
    /// The text so far matches the start of the tail's end: wait.
    MayRepeat,
    None,
}

/// `text` without a leading "...", ". . ." or "…" and the spaces around
/// it, and whether there was one.
fn strip_leading_ellipsis(text: &str) -> (&str, bool) {
    let trimmed = text.trim_start();
    for ellipsis in ["...", ". . .", "\u{2026}"] {
        if let Some(rest) = trimmed.strip_prefix(ellipsis) {
            return (rest.trim_start_matches('.'), true);
        }
    }
    // A lone "." or ".." may be the start of an ellipsis still on its way.
    if !trimmed.is_empty() && trimmed.chars().all(|c| c == '.' || c == ' ') {
        return ("", true);
    }
    (text, false)
}

/// Whether a space goes between the reply's `tail` and the continuation's
/// `text`. `new_start`: the continuation clearly starts a new piece (it
/// opened with an ellipsis or a repetition that was removed).
fn needs_space(tail: &str, text: &str, new_start: bool) -> bool {
    let (Some(last), Some(first)) = (tail.chars().next_back(), text.trim_start().chars().next())
    else {
        return false;
    };
    if last.is_whitespace() || (!new_start && text.starts_with(char::is_whitespace)) {
        return false;
    }
    if !is_spaced_word_char(first) && !matches!(first, '"' | '\u{201C}' | '(' | '[') {
        return false;
    }
    if matches!(
        last,
        '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']' | '}' | '\u{201D}' | '\u{2019}' | '\u{2026}'
    ) {
        return true;
    }
    if is_spaced_word_char(last) {
        // A word cut mid-way is finished in lower case; a capital starts a
        // new word or sentence.
        return new_start || first.is_uppercase();
    }
    false
}

/// A letter or digit of a script that separates words with spaces: not
/// Chinese characters, kana or full-width forms (Hangul does use spaces).
fn is_spaced_word_char(c: char) -> bool {
    let code = c as u32;
    let unspaced = (0x2E80..=0x9FFF).contains(&code)
        || (0xF900..=0xFAFF).contains(&code)
        || (0xFF00..=0xFFEF).contains(&code)
        || code >= 0x20000;
    c.is_alphanumeric() && !unspaced
}

fn is_boundary(c: char) -> bool {
    !c.is_alphanumeric()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn join(reply: &str, deltas: &[&str]) -> String {
        let mut seam = ContinuationSeam::after(reply).unwrap();
        let mut out = String::new();
        for delta in deltas {
            out.push_str(&seam.push(delta));
        }
        out.push_str(&seam.flush());
        format!("{reply}{out}")
    }

    #[test]
    fn a_leading_ellipsis_is_removed_and_the_space_added() {
        assert_eq!(
            join(
                "It meets the criteria.",
                &["...the forces", " of deep time"]
            ),
            "It meets the criteria. the forces of deep time"
        );
        assert_eq!(join("The sea", &["\u{2026} rose."]), "The sea rose.");
    }

    #[test]
    fn an_ellipsis_arriving_dot_by_dot_is_removed() {
        assert_eq!(
            join("It ended.", &[".", ".", ".", "Then", " it rained."]),
            "It ended. Then it rained."
        );
    }

    #[test]
    fn a_repeated_ending_is_removed() {
        let reply =
            "Kael was an echo, an intelligence born from the necessity of extreme survival.";
        assert_eq!(
            join(
                reply,
                &[
                    "...an intelligence born from ",
                    "the necessity of extreme survival.",
                    " He waited."
                ]
            ),
            format!("{reply} He waited.")
        );
    }

    #[test]
    fn a_partial_repeat_of_the_last_words_is_removed() {
        assert_eq!(
            join(
                "He was carved from the same elements as the stone",
                &["as the stone itself."]
            ),
            "He was carved from the same elements as the stone itself."
        );
    }

    #[test]
    fn text_that_only_shares_a_short_start_goes_through() {
        assert_eq!(
            join("They sailed to the north.", &[" The", " wind rose."]),
            "They sailed to the north. The wind rose."
        );
    }

    #[test]
    fn a_new_sentence_gets_its_space() {
        assert_eq!(
            join("It was late.", &["He slept."]),
            "It was late. He slept."
        );
        assert_eq!(
            join("as the stone", &["He turned."]),
            "as the stone He turned."
        );
    }

    #[test]
    fn a_word_cut_mid_way_is_finished_without_a_space() {
        assert_eq!(join("The mount", &["ains rose."]), "The mountains rose.");
    }

    #[test]
    fn cjk_text_gets_no_space() {
        assert_eq!(
            join("海は静かだった。", &["風が吹いた。"]),
            "海は静かだった。風が吹いた。"
        );
        assert_eq!(
            join("海は静かだった。", &["\u{2026}風が吹いた。"]),
            "海は静かだった。風が吹いた。"
        );
        // Korean separates words with spaces.
        assert_eq!(
            join("바다는 조용했다.", &["...바람이 불었다."]),
            "바다는 조용했다. 바람이 불었다."
        );
    }

    #[test]
    fn text_after_the_seam_is_untouched() {
        let mut seam = ContinuationSeam::after("Done.").unwrap();
        assert_eq!(seam.push(" Next part"), " Next part");
        assert!(seam.is_done());
        assert_eq!(seam.push("...more"), "...more");
    }

    #[test]
    fn a_continuation_that_only_repeats_adds_nothing() {
        let reply = "and so the caravan moved on through the night.";
        assert_eq!(
            join(reply, &["the caravan moved on through the night."]),
            reply
        );
    }

    #[test]
    fn a_reply_without_text_has_no_seam() {
        assert!(ContinuationSeam::after("  \n").is_none());
    }

    #[test]
    fn the_last_words_written_again_keep_the_models_spacing() {
        let reply = "Its light was the only sound that mattered in the";
        // Asked to write them again, the model shows the join itself.
        assert_eq!(
            join(reply, &["mattered in", " the", " vast night."]),
            format!("{reply} vast night.")
        );
        let reply = "Beyond the cliffs rose the distant mount";
        assert_eq!(
            join(reply, &["rose the distant mountains."]),
            "Beyond the cliffs rose the distant mountains."
        );
        let reply = "He waited for the morning tide, ";
        assert_eq!(
            join(reply, &["for the morning tide, then slept."]),
            format!("{reply}then slept.")
        );
    }

    #[test]
    fn short_words_written_again_are_removed_too() {
        let reply = "The storm broke.\n\nThe first";
        assert_eq!(
            join(reply, &["The fi", "rst", " sign was a flare."]),
            format!("{reply} sign was a flare.")
        );
        assert_eq!(
            join("The mount", &["The mountains rose."]),
            "The mountains rose."
        );
        // Another start goes through the usual rules.
        assert_eq!(
            join(reply, &[" light went out."]),
            format!("{reply} light went out.")
        );
    }

    #[test]
    fn the_words_to_write_again_end_the_last_line() {
        assert_eq!(
            restated_words("It was the only sound that mattered in the"),
            "that mattered in the"
        );
        // A short last line is asked for whole.
        assert_eq!(
            restated_words("First line.\n\nThe distant mount"),
            "The distant mount"
        );
        assert_eq!(restated_words("Found the "), "Found the");
        assert_eq!(restated_words("A list:\n"), "", "nothing to join");
        assert_eq!(restated_words(&format!("see {}", "x".repeat(130))), "");
        assert_eq!(
            restated_words("He saw it: the lamp, burning bright"),
            "lamp, burning bright"
        );
    }
}
