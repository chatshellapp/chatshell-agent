//! Conversation-list previews: the beginning of a message as plain text.
//!
//! Messages are Markdown, and a list row shows one line of plain text, so
//! a reply opening with `### Weekly performance` must read "Weekly
//! performance" there. The preview keeps the text a reader sees (headings,
//! list items, link labels, inline code) and drops the syntax around it,
//! joins blocks and lines with single spaces, and stops at
//! [`PREVIEW_CHARS`] characters. Desktop, iOS and Android all read the
//! preview from the store.
//!
//! A content block (code, SVG figure, Mermaid diagram, OpenUI chart or
//! data, table) becomes its title in brackets, the title the mobile apps
//! show above the block: `[Quarterly growth]` for an SVG with that
//! `<title>`, `[rust]` for a Rust code block. A block without a title of
//! its own gets a generic one ("Table", "Diagram", ...), which the preview
//! carries as a [`BlockLabel`] marker for each client to translate (see
//! [`BlockLabel::marker`]).

use std::sync::LazyLock;

use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};
use regex::Regex;

use crate::openui::{OpenUiBlock, parse_openui_block};

/// Characters of the newest message a list row carries. The list refreshes
/// on every write, and a long reply streaming in should not travel whole.
pub const PREVIEW_CHARS: usize = 300;

/// Opens a [`BlockLabel`] marker (a private-use character, never typed).
pub const LABEL_START: char = '\u{E000}';
/// Closes a [`BlockLabel`] marker.
pub const LABEL_END: char = '\u{E001}';

/// Characters of a block's own title kept in its placeholder, as the
/// mobile title rows cut it (the last one becomes "…").
const TITLE_CHARS: usize = 60;

/// The generic title of a block that has none of its own. Clients replace
/// each [`marker`](Self::marker) with their translation of the word the
/// mobile title rows use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockLabel {
    /// A code block with no language: "Code".
    Code,
    /// A Mermaid diagram: "Diagram".
    Diagram,
    /// An SVG figure without a `<title>`: "Figure".
    Figure,
    /// An OpenUI chart without a title: "Chart" (Android: "Data").
    Chart,
    /// An OpenUI stats block: "Data".
    Data,
    /// A table: "Table".
    Table,
}

impl BlockLabel {
    /// The key between the marker characters.
    pub fn key(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Diagram => "diagram",
            Self::Figure => "figure",
            Self::Chart => "chart",
            Self::Data => "data",
            Self::Table => "table",
        }
    }

    /// How the label appears in a preview: [`LABEL_START`], the
    /// [`key`](Self::key), [`LABEL_END`].
    pub fn marker(self) -> String {
        format!("{LABEL_START}{}{LABEL_END}", self.key())
    }
}

/// The first [`PREVIEW_CHARS`] characters of `markdown` as one line of
/// plain text.
pub fn preview(markdown: &str) -> String {
    let mut out = PreviewText::default();
    // Footnote bodies and raw HTML are not part of the visible text flow.
    let mut footnote_depth = 0usize;
    // An open code block: its info string and the body read so far.
    let mut code: Option<(String, String)> = None;
    // Inside a table, whose placeholder is already written.
    let mut in_table = false;
    for event in Parser::new_ext(markdown, options()) {
        if out.is_full() {
            break;
        }
        match event {
            Event::Start(Tag::FootnoteDefinition(_)) => footnote_depth += 1,
            Event::End(TagEnd::FootnoteDefinition) => {
                footnote_depth = footnote_depth.saturating_sub(1);
                out.push_str(" ");
            }
            _ if footnote_depth > 0 => {}
            Event::Start(Tag::CodeBlock(kind)) => {
                let info = match kind {
                    CodeBlockKind::Fenced(info) => info.to_string(),
                    CodeBlockKind::Indented => String::new(),
                };
                code = Some((info, String::new()));
            }
            Event::End(TagEnd::CodeBlock) => {
                if let Some((info, body)) = code.take() {
                    out.push_placeholder(&code_block_title(&info, &body));
                }
            }
            Event::Text(text) if code.is_some() => {
                if let Some((_, body)) = code.as_mut() {
                    body.push_str(&text);
                }
            }
            _ if code.is_some() => {}
            Event::Start(Tag::Table(_)) => {
                in_table = true;
                out.push_placeholder(&BlockLabel::Table.marker());
            }
            Event::End(TagEnd::Table) => in_table = false,
            _ if in_table => {}
            Event::Text(text)
            | Event::Code(text)
            | Event::InlineMath(text)
            | Event::DisplayMath(text) => out.push_str(&text),
            Event::SoftBreak | Event::HardBreak | Event::Rule => out.push_str(" "),
            // A nested list starts inside an item, before that item ends.
            Event::Start(Tag::List(_) | Tag::Item) => out.push_str(" "),
            Event::End(tag) if separates_blocks(tag) => out.push_str(" "),
            _ => {}
        }
    }
    out.finish()
}

/// A code block's title as the mobile apps show it: a figure's or chart's
/// own title, else the generic label of its kind, else its language.
fn code_block_title(info: &str, body: &str) -> String {
    // The first word: info strings may carry attributes after it.
    let language = info.split_whitespace().next().unwrap_or("").to_lowercase();
    match language.as_str() {
        "" => BlockLabel::Code.marker(),
        "mermaid" => BlockLabel::Diagram.marker(),
        "svg" => svg_title(body).unwrap_or_else(|| BlockLabel::Figure.marker()),
        "openui-lang" | "openui" => match parse_openui_block(body) {
            Some(OpenUiBlock::Chart(chart)) if !chart.title.trim().is_empty() => {
                short_title(&chart.title)
            }
            Some(OpenUiBlock::Chart(_)) => BlockLabel::Chart.marker(),
            Some(OpenUiBlock::Stats(_)) => BlockLabel::Data.marker(),
            // Not drawable: the apps show it as code.
            None => short_title(&language),
        },
        _ => short_title(&language),
    }
}

/// The text of an SVG's `<title>`, as the mobile figure views read it.
fn svg_title(svg: &str) -> Option<String> {
    static TITLE: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"(?i)<title[^>]*>([^<]{1,200})</title>").unwrap());
    let title = TITLE.captures(svg)?.get(1)?.as_str().trim();
    (!title.is_empty()).then(|| short_title(title))
}

/// `title` on one line, cut to [`TITLE_CHARS`] characters.
fn short_title(title: &str) -> String {
    let title = title
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .replace([LABEL_START, LABEL_END], "");
    if title.chars().count() <= TITLE_CHARS {
        return title;
    }
    let mut cut: String = title.chars().take(TITLE_CHARS - 1).collect();
    cut.push('…');
    cut
}

fn options() -> Options {
    Options::ENABLE_TABLES
        | Options::ENABLE_STRIKETHROUGH
        | Options::ENABLE_TASKLISTS
        | Options::ENABLE_FOOTNOTES
        | Options::ENABLE_MATH
        | Options::ENABLE_GFM
}

/// Whether text after the end of `tag` belongs to another block, so the two
/// must not run together.
fn separates_blocks(tag: TagEnd) -> bool {
    matches!(
        tag,
        TagEnd::Paragraph
            | TagEnd::Heading(_)
            | TagEnd::BlockQuote(_)
            | TagEnd::Item
            | TagEnd::DefinitionListTitle
            | TagEnd::DefinitionListDefinition
    )
}

/// Collects text with whitespace runs collapsed to one space, up to
/// [`PREVIEW_CHARS`] characters.
#[derive(Default)]
struct PreviewText {
    text: String,
    chars: usize,
    pending_space: bool,
}

impl PreviewText {
    fn is_full(&self) -> bool {
        self.chars >= PREVIEW_CHARS
    }

    /// Message text. Marker characters in it are dropped, so only the
    /// preview's own placeholders carry them.
    fn push_str(&mut self, s: &str) {
        for c in s.chars() {
            if self.is_full() {
                return;
            }
            if c == LABEL_START || c == LABEL_END {
                continue;
            }
            if c.is_whitespace() {
                self.pending_space = true;
                continue;
            }
            self.push_separator();
            if self.is_full() {
                return;
            }
            self.text.push(c);
            self.chars += 1;
        }
    }

    /// `[title]` as its own word, whole or not at all: a cut marker could
    /// not be translated.
    fn push_placeholder(&mut self, title: &str) {
        let placeholder = format!("[{title}]");
        let space = usize::from(self.chars > 0);
        if self.chars + space + placeholder.chars().count() > PREVIEW_CHARS {
            self.chars = PREVIEW_CHARS;
            return;
        }
        self.pending_space = true;
        self.push_separator();
        self.text.push_str(&placeholder);
        self.chars += placeholder.chars().count();
        self.pending_space = true;
    }

    fn push_separator(&mut self) {
        if self.pending_space && self.chars > 0 {
            self.text.push(' ');
            self.chars += 1;
        }
        self.pending_space = false;
    }

    fn finish(self) -> String {
        self.text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn label(label: BlockLabel) -> String {
        format!("[{}]", label.marker())
    }

    #[test]
    fn headings_lose_their_markers() {
        assert_eq!(
            preview("### Last full trading week: Dec 14–18, 2026\n\nStocks rose."),
            "Last full trading week: Dec 14–18, 2026 Stocks rose."
        );
    }

    #[test]
    fn inline_syntax_keeps_only_the_visible_text() {
        assert_eq!(
            preview("**Bold**, _italic_, ~~gone~~, `code` and [a link](https://x.y)."),
            "Bold, italic, gone, code and a link."
        );
        assert_eq!(preview("![chart](c.png) caption"), "chart caption");
    }

    #[test]
    fn lists_and_quotes_read_as_one_line() {
        assert_eq!(preview("- one\n- two\n  1. three"), "one two three");
        assert_eq!(preview("- [x] done\n- [ ] todo"), "done todo");
        assert_eq!(preview("> quoted\n> line"), "quoted line");
    }

    #[test]
    fn tables_become_a_label() {
        assert_eq!(
            preview("Weekly:\n\n| Index | Change |\n|---|---|\n| S&P 500 | +1.2% |\n\nUp."),
            format!("Weekly: {} Up.", label(BlockLabel::Table))
        );
    }

    #[test]
    fn code_blocks_become_their_language() {
        assert_eq!(
            preview("Run this:\n\n```bash\necho hi\nls\n```\nThen check."),
            "Run this: [bash] Then check."
        );
        assert_eq!(
            preview("```Rust title=\"main.rs\"\nfn main() {}\n```"),
            "[rust]"
        );
        assert_eq!(
            preview(&format!("```{}\nx\n```", "a".repeat(70))),
            format!("[{}…]", "a".repeat(59))
        );
        // No language: the generic label, fenced or indented.
        assert_eq!(preview("```\nplain\n```"), label(BlockLabel::Code));
        assert_eq!(
            preview("Code:\n\n    indented\n\nDone."),
            format!("Code: {} Done.", label(BlockLabel::Code))
        );
        // Inline code stays: it is part of the sentence.
        assert_eq!(preview("Call `foo()` first."), "Call foo() first.");
    }

    #[test]
    fn figures_and_diagrams_use_their_titles() {
        assert_eq!(
            preview(
                "Here is the chart:\n\n```svg\n<svg xmlns=\"x\">\n<title>\n  Quarterly growth\n</title></svg>\n```"
            ),
            "Here is the chart: [Quarterly growth]"
        );
        assert_eq!(
            preview("```svg\n<svg xmlns=\"x\"><rect/></svg>\n```"),
            label(BlockLabel::Figure)
        );
        assert_eq!(
            preview("```mermaid\ngraph TD; A-->B\n```"),
            label(BlockLabel::Diagram)
        );
    }

    #[test]
    fn openui_blocks_use_chart_titles() {
        let chart = "```openui-lang\nroot = Chart(\"bar\", \"Revenue by region\", [\"EU\", \"US\"], [Series(\"2026\", [1, 2])])\n```";
        assert_eq!(preview(chart), "[Revenue by region]");
        let untitled =
            "```openui\nroot = Chart(\"bar\", \"\", [\"EU\"], [Series(\"2026\", [1])])\n```";
        assert_eq!(preview(untitled), label(BlockLabel::Chart));
        let stats = "```openui-lang\nroot = Stats([Stat(\"Users\", \"1,204\")])\n```";
        assert_eq!(preview(stats), label(BlockLabel::Data));
        assert_eq!(
            preview("```openui-lang\nnot a program\n```"),
            "[openui-lang]"
        );
    }

    #[test]
    fn typed_marker_characters_are_dropped() {
        let typed = format!("a{LABEL_START}table{LABEL_END}b");
        assert_eq!(preview(&typed), "atableb");
    }

    #[test]
    fn a_label_is_never_cut() {
        let text = format!("{}\n\n```mermaid\nA\n```", "x".repeat(PREVIEW_CHARS - 3));
        let cut = preview(&text);
        assert_eq!(cut, "x".repeat(PREVIEW_CHARS - 3));
        assert!(!cut.contains(LABEL_START));
    }

    #[test]
    fn html_footnotes_and_rules_are_dropped() {
        assert_eq!(
            preview("a <span>b</span>\n\n---\n\n<div>\nhidden\n</div>\n\nc"),
            "a b c"
        );
        assert_eq!(preview("Text[^1].\n\n[^1]: The note."), "Text.");
    }

    #[test]
    fn math_keeps_its_source() {
        assert_eq!(preview("Area $\\pi r^2$."), "Area \\pi r^2.");
    }

    #[test]
    fn plain_text_is_unchanged_apart_from_whitespace() {
        assert_eq!(preview("hello there"), "hello there");
        assert_eq!(preview("  spaced \n\n out  "), "spaced out");
        assert_eq!(preview(""), "");
        assert_eq!(preview("1 < 2 && 3 > 2"), "1 < 2 && 3 > 2");
    }

    #[test]
    fn long_text_is_cut_by_characters() {
        // Multibyte text (Chinese, Japanese, Korean) is cut by characters.
        let long = "结论結論결론".repeat(400);
        let cut = preview(&format!("# {long}"));
        assert_eq!(cut.chars().count(), PREVIEW_CHARS);
        assert!(long.starts_with(&cut));
    }
}
