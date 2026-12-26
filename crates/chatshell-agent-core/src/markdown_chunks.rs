//! Long Markdown split into runs of whole top-level blocks.
//!
//! A long thought or reply laid out as one document makes the mobile apps
//! parse and measure all of it on every streaming update. The apps instead
//! draw each run from [`split_chunks`] as its own item of a lazy list, so
//! only the runs on screen are laid out and, while streaming, only the last
//! run changes.
//!
//! A run ends only at a blank line outside fenced code and `$$` math, before
//! a line that starts at the margin (an indented line may continue a list
//! item or be indented code), and only once the run reaches the target
//! length in bytes. Each boundary depends only on the text before it, so a
//! streaming document keeps its earlier runs unchanged and only the last one
//! grows. The runs join back to the original text.

use crate::markdown_math::fence_run;

/// The length in bytes a run reaches before it may end.
pub const CHUNK_TARGET_BYTES: usize = 2000;

/// `markdown` as runs of whole top-level blocks of at least `target_len`
/// bytes each (the last may be shorter). Text no longer than `target_len`
/// is one run.
pub fn split_chunks(markdown: &str, target_len: usize) -> Vec<&str> {
    if markdown.len() <= target_len {
        return vec![markdown];
    }
    let mut chunks = Vec::new();
    let mut chunk_start = 0;
    let mut fence: Option<(char, usize)> = None;
    let mut in_math = false;
    let mut after_blank = false;
    let mut line_start = 0;
    for raw in markdown.split_inclusive('\n') {
        let start = line_start;
        line_start += raw.len();
        let line = raw.strip_suffix('\n').unwrap_or(raw);
        if let Some(open) = fence {
            if closes_fence(open, line) {
                fence = None;
            }
        } else if in_math {
            if line.trim().ends_with("$$") {
                in_math = false;
            }
        } else if is_blank(line) {
            after_blank = true;
        } else {
            if after_blank && !line.starts_with([' ', '\t']) && start - chunk_start >= target_len {
                chunks.push(&markdown[chunk_start..start]);
                chunk_start = start;
            }
            after_blank = false;
            if let Some(opened) = opening_fence(line) {
                fence = Some(opened);
            } else {
                let text = line.trim();
                in_math = text.starts_with("$$") && !(text.len() >= 4 && text.ends_with("$$"));
            }
        }
    }
    chunks.push(&markdown[chunk_start..]);
    chunks
}

fn is_blank(line: &str) -> bool {
    line.bytes().all(|b| matches!(b, b' ' | b'\t' | b'\r'))
}

/// The fence `line` opens: a backtick fence's info string cannot hold a
/// backtick.
fn opening_fence(line: &str) -> Option<(char, usize)> {
    let (character, length) = fence_run(line)?;
    let info = &line.trim_start_matches(' ')[length..];
    (character != '`' || !info.contains('`')).then_some((character, length))
}

/// Whether `line` closes `fence`: the same character, at least as long, and
/// nothing after it but whitespace.
fn closes_fence((character, length): (char, usize), line: &str) -> bool {
    fence_run(line).is_some_and(|(c, l)| {
        c == character && l >= length && line.trim_start_matches(' ')[l..].trim().is_empty()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paragraph(index: usize) -> String {
        format!("Paragraph {index} {}\n\n", "word ".repeat(30))
    }

    #[test]
    fn short_text_is_one_chunk() {
        assert_eq!(split_chunks("# Title\n\nBody", 100), ["# Title\n\nBody"]);
    }

    #[test]
    fn chunks_join_back_to_the_text() {
        let text: String = (0..40).map(paragraph).collect();
        let chunks = split_chunks(&text, 500);
        assert!(chunks.len() > 5);
        assert_eq!(chunks.concat(), text);
        for chunk in &chunks[..chunks.len() - 1] {
            assert!(chunk.len() >= 500);
            assert!(chunk.ends_with("\n\n"), "a chunk ends at a blank line");
        }
    }

    #[test]
    fn never_splits_inside_fenced_code() {
        let body: String = (0..30).map(|i| format!("x{i} = {i}\n\n")).collect();
        let text = format!("{}```python\n{body}```\n\n{}", paragraph(0), paragraph(1));
        let chunks = split_chunks(&text, 50);
        assert_eq!(chunks.concat(), text);
        assert!(
            chunks
                .iter()
                .any(|c| c.contains("```python") && c.contains("x29 = 29\n\n```"))
        );
    }

    #[test]
    fn a_shorter_or_different_run_does_not_close_a_fence() {
        let body: String = (0..30).map(|i| format!("x{i}\n\n")).collect();
        let text = format!("````\n{body}```\n\n~~~~\n\n{body}````\n\n{}", paragraph(1));
        let chunks = split_chunks(&text, 50);
        assert!(chunks[0].ends_with("````\n\n"));
    }

    #[test]
    fn never_splits_inside_display_math() {
        let body: String = (0..20).map(|i| format!("a_{i} \\\\\n\n")).collect();
        let text = format!("{}$$\n{body}$$\n\n{}", paragraph(0), paragraph(1));
        let chunks = split_chunks(&text, 50);
        assert!(
            chunks
                .iter()
                .any(|c| c.starts_with("$$\n") && c.contains("a_19 \\\\\n\n$$"))
        );
    }

    #[test]
    fn keeps_indented_continuation_with_its_list_item() {
        let item = format!(
            "1. First item {}\n\n   continued inside the item\n\n",
            "long ".repeat(30)
        );
        let text = format!("{item}2. Second item\n");
        assert_eq!(split_chunks(&text, 50), [item.as_str(), "2. Second item\n"]);
    }

    #[test]
    fn streaming_keeps_earlier_chunks() {
        let text: String = (0..30).map(paragraph).collect();
        let full = split_chunks(&text, 400);
        for cut in (0..text.len()).step_by(97) {
            let partial = split_chunks(&text[..cut], 400);
            assert_eq!(partial[..partial.len() - 1], full[..partial.len() - 1]);
        }
    }

    #[test]
    fn crlf_and_multibyte_text_split_on_char_boundaries() {
        let text = "Absatz über Ärger ひらがな 한국어\r\n\r\n".repeat(40);
        let chunks = split_chunks(&text, 200);
        assert!(chunks.len() > 1);
        assert_eq!(chunks.concat(), text);
    }
}
