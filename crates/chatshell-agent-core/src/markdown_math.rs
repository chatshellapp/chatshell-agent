//! LaTeX math in replies, for renderers without a math syntax.
//!
//! Desktop renders `$…$` and `$$…$$` with remark-math and KaTeX. The mobile
//! Markdown renderers have no math syntax, but both draw fenced code blocks
//! and images through hooks the apps own. [`rewrite_math`] turns math into
//! those two forms before parsing:
//!
//! - a `$$` display block becomes a fence named [`MATH_FENCE_LANGUAGE`]
//!   holding the LaTeX;
//! - inline math becomes an image whose URL is [`MATH_URL_SCHEME`]`:` and
//!   the percent-encoded LaTeX ([`math_from_url`] reads it back).
//!
//! Which single dollars are math follows desktop's `escapeNonMathDollars`
//! (Pandoc's rule): an opening `$` is followed by a non-space character, and
//! a closing `$` follows a non-space character and is not followed by a
//! digit, so prices stay text. Inline math pairs within one line and one
//! table cell. Fenced code, inline code and escaped dollars are left as
//! written, and a `$$` block that is not closed yet (a reply still
//! streaming) stays text until it is.

/// The info string of a fence holding display math.
pub const MATH_FENCE_LANGUAGE: &str = "chatshell-math";

/// The URL scheme of an image standing for inline math.
pub const MATH_URL_SCHEME: &str = "chatshell-math";

/// `markdown` with its math rewritten into math fences and math images.
pub fn rewrite_math(markdown: &str) -> String {
    if !markdown.contains('$') {
        return markdown.to_string();
    }
    let lines: Vec<&str> = markdown.split('\n').collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut fence: Option<(char, usize)> = None;
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        if let Some((character, length)) = fence {
            if let Some((c, l)) = fence_run(line)
                && c == character
                && l >= length
                && line.trim().chars().all(|x| x == c)
            {
                fence = None;
            }
            out.push(line.to_string());
            i += 1;
            continue;
        }
        if let Some(run) = fence_run(line) {
            fence = Some(run);
            out.push(line.to_string());
            i += 1;
            continue;
        }

        let trimmed = line.trim_start();
        let indent = &line[..line.len() - trimmed.len()];
        if let Some(opening) = trimmed.strip_prefix("$$") {
            let delimiters = line.matches("$$").count();
            if delimiters % 2 == 1 {
                // A block from here to the next line with an odd number of
                // `$$`; left as text while that line has not arrived.
                if let Some(end) =
                    (i + 1..lines.len()).find(|&j| lines[j].matches("$$").count() % 2 == 1)
                {
                    let mut body: Vec<&str> = Vec::new();
                    let first = opening.trim();
                    if !first.is_empty() {
                        body.push(first);
                    }
                    body.extend(&lines[i + 1..end]);
                    let closing = lines[end];
                    let at = closing.rfind("$$").unwrap_or(0);
                    let last = closing[..at].trim();
                    if !last.is_empty() {
                        body.push(last);
                    }
                    out.push(math_fence(indent, &body.join("\n")));
                    let after = closing[at + 2..].trim();
                    if !after.is_empty() {
                        out.push(format!("{indent}{}", rewrite_line(after)));
                    }
                    i = end + 1;
                    continue;
                }
            } else if delimiters == 2 && trimmed.trim_end().ends_with("$$") {
                // `$$…$$` alone on its line is display math too.
                let body = trimmed.trim_end();
                let body = body[2..body.len() - 2].trim();
                if !body.is_empty() {
                    out.push(math_fence(indent, body));
                    i += 1;
                    continue;
                }
            }
        }
        out.push(if line.contains('$') {
            rewrite_line(line)
        } else {
            line.to_string()
        });
        i += 1;
    }
    out.join("\n")
}

/// The LaTeX an inline math image stands for; `None` for any other URL.
pub fn math_from_url(url: &str) -> Option<String> {
    let encoded = url.strip_prefix(MATH_URL_SCHEME)?.strip_prefix(':')?;
    percent_decode(encoded)
}

/// The opening run of a code fence: up to three spaces, then three or more
/// backticks or tildes.
pub(crate) fn fence_run(line: &str) -> Option<(char, usize)> {
    let rest = line.trim_start_matches(' ');
    if line.len() - rest.len() > 3 {
        return None;
    }
    let character = rest.chars().next().filter(|c| *c == '`' || *c == '~')?;
    let length = rest.chars().take_while(|c| *c == character).count();
    (length >= 3).then_some((character, length))
}

fn math_fence(indent: &str, latex: &str) -> String {
    // A backtick run in the LaTeX must not close the fence early.
    let longest = latex.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let ticks = "`".repeat((longest + 1).max(3));
    let body = latex
        .lines()
        .map(|line| {
            if line.starts_with(indent) {
                line.to_string()
            } else {
                format!("{indent}{line}")
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    format!("{indent}{ticks}{MATH_FENCE_LANGUAGE}\n{body}\n{indent}{ticks}")
}

fn math_image(latex: &str) -> String {
    format!("![]({MATH_URL_SCHEME}:{})", percent_encode(latex))
}

/// One line with its inline math turned into math images.
fn rewrite_line(line: &str) -> String {
    let bytes = line.as_bytes();
    let table_row = line.trim_start().starts_with('|');
    // Spans to replace: (start, end exclusive, LaTeX).
    let mut spans: Vec<(usize, usize, String)> = Vec::new();
    // Single dollars, grouped by table cell.
    let mut groups: Vec<Vec<usize>> = vec![Vec::new()];
    // Dollars that stay text, escaped like desktop's `escapeNonMathDollars`
    // so no renderer with its own `$` math syntax takes them.
    let mut text_dollars: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 1, // An escaped character, including an escaped dollar.
            b'`' => {
                let run = bytes[i..].iter().take_while(|b| **b == b'`').count();
                i = match find_backtick_run(bytes, i + run, run) {
                    Some(close) => close + run - 1,
                    None => i + run - 1,
                };
            }
            b'$' if bytes.get(i + 1) == Some(&b'$') => {
                // Inline `$$…$$`.
                match line[i + 2..].find("$$") {
                    Some(offset) => {
                        let end = i + 2 + offset;
                        let latex = line[i + 2..end].trim();
                        if !latex.is_empty() {
                            spans.push((i, end + 2, latex.to_string()));
                        }
                        i = end + 1;
                    }
                    None => {
                        text_dollars.extend([i, i + 1]);
                        i += 1;
                    }
                }
            }
            b'$' => groups.last_mut().expect("one group").push(i),
            b'|' if table_row => groups.push(Vec::new()),
            _ => {}
        }
        i += 1;
    }
    for dollars in &groups {
        let mut k = 0;
        while k < dollars.len() {
            match dollars.get(k + 1) {
                Some(&next) if can_open(line, dollars[k]) && can_close(line, next) => {
                    spans.push((dollars[k], next + 1, line[dollars[k] + 1..next].to_string()));
                    k += 2;
                }
                _ => {
                    text_dollars.push(dollars[k]);
                    k += 1;
                }
            }
        }
    }
    if spans.is_empty() && text_dollars.is_empty() {
        return line.to_string();
    }
    spans.sort_by_key(|span| span.0);
    text_dollars.sort_unstable();
    let mut out = String::with_capacity(line.len() + 32);
    let mut at = 0;
    for (start, end, latex) in spans {
        if start < at {
            continue;
        }
        push_escaped(&mut out, line, at, start, &text_dollars);
        out.push_str(&math_image(&latex));
        at = end;
    }
    push_escaped(&mut out, line, at, line.len(), &text_dollars);
    out
}

/// `line[from..to]` with a backslash before each dollar in `text_dollars`.
fn push_escaped(out: &mut String, line: &str, from: usize, to: usize, text_dollars: &[usize]) {
    let mut at = from;
    for &dollar in text_dollars.iter().filter(|&&d| d >= from && d < to) {
        out.push_str(&line[at..dollar]);
        out.push('\\');
        at = dollar;
    }
    out.push_str(&line[at..to]);
}

/// Start of the next run of exactly `length` backticks at or after `from`.
fn find_backtick_run(bytes: &[u8], from: usize, length: usize) -> Option<usize> {
    let mut i = from;
    while i < bytes.len() {
        if bytes[i] != b'`' {
            i += 1;
            continue;
        }
        let run = bytes[i..].iter().take_while(|b| **b == b'`').count();
        if run == length {
            return Some(i);
        }
        i += run;
    }
    None
}

fn can_open(line: &str, at: usize) -> bool {
    line[at + 1..]
        .chars()
        .next()
        .is_some_and(|c| !c.is_whitespace())
}

fn can_close(line: &str, at: usize) -> bool {
    let before = line[..at].chars().next_back();
    let after = line[at + 1..].chars().next();
    before.is_some_and(|c| !c.is_whitespace()) && !after.is_some_and(|c| c.is_ascii_digit())
}

fn percent_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 3);
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn percent_decode(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            let hex = text.get(i + 1..i + 3)?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(latex: &str) -> String {
        math_image(latex)
    }

    /// Prices stay text, their dollars escaped as desktop does, so no
    /// renderer with its own `$` math syntax pairs them.
    #[test]
    fn prices_stay_text() {
        for input in [
            "annual salaries run $28,000–$216,856 (median $83,381), hourly $16.34–$62.50 (median $26.08).",
            "Irvine (n=267) medians $100,000; Austin $40,019; Cork $40,000; Versailles $46,953.",
            "| Software Engineering | 74 | $129,552 | $107,250–$154,050 |",
            "Between $5 and $10.",
        ] {
            assert_eq!(rewrite_math(input), input.replace('$', "\\$"), "{input}");
        }
        for input in [
            "Already escaped \\$5 and \\$10.",
            "Code `price = $5` and ``a $ b``.",
            "No dollars at all.",
        ] {
            assert_eq!(rewrite_math(input), input, "{input}");
        }
    }

    #[test]
    fn inline_math_becomes_math_images() {
        assert_eq!(
            rewrite_math("It costs $5, so $x$ dollars."),
            format!("It costs \\$5, so {} dollars.", image("x"))
        );
        assert_eq!(
            rewrite_math("Euler: $e^{i\\pi} + 1 = 0$ and $x_1$, $2^n$."),
            format!(
                "Euler: {} and {}, {}.",
                image("e^{i\\pi} + 1 = 0"),
                image("x_1"),
                image("2^n")
            )
        );
        assert_eq!(
            rewrite_math("Display $$\\sum_{i=1}^n i$$ inline."),
            format!("Display {} inline.", image("\\sum_{i=1}^n i"))
        );
    }

    #[test]
    fn table_cells_pair_their_own_dollars() {
        assert_eq!(
            rewrite_math("| $a$ | $|x|$ costs $5 |"),
            format!("| {} | \\$|x|\\$ costs \\$5 |", image("a"))
        );
        assert_eq!(
            rewrite_math("| $a$ | $b$ |"),
            format!("| {} | {} |", image("a"), image("b"))
        );
    }

    #[test]
    fn display_blocks_become_math_fences() {
        let input = ["Before:", "$$", "a = $5 + b", "$$", "Then $5."].join("\n");
        assert_eq!(
            rewrite_math(&input),
            [
                "Before:",
                "```chatshell-math",
                "a = $5 + b",
                "```",
                "Then \\$5."
            ]
            .join("\n")
        );
        assert_eq!(
            rewrite_math("$$\\frac{a}{b}$$"),
            "```chatshell-math\n\\frac{a}{b}\n```"
        );
        assert_eq!(
            rewrite_math("$$ x = 1\ny = 2 $$"),
            "```chatshell-math\nx = 1\ny = 2\n```"
        );
    }

    #[test]
    fn a_display_block_in_a_list_keeps_its_indent() {
        assert_eq!(
            rewrite_math("1. Sum:\n   $$\n   \\sum i\n   $$"),
            "1. Sum:\n   ```chatshell-math\n   \\sum i\n   ```"
        );
    }

    #[test]
    fn an_unclosed_display_block_stays_text() {
        assert_eq!(
            rewrite_math("Streaming:\n$$\n\\int_0^1"),
            "Streaming:\n\\$\\$\n\\int_0^1"
        );
    }

    #[test]
    fn fenced_code_is_left_alone() {
        let input = ["```bash", "echo $HOME costs $x$", "```", "~~~", "$$", "~~~"].join("\n");
        assert_eq!(rewrite_math(&input), input);
    }

    #[test]
    fn a_backtick_in_latex_lengthens_the_fence() {
        assert_eq!(rewrite_math("$$a```b$$"), "````chatshell-math\na```b\n````");
    }

    #[test]
    fn math_urls_round_trip() {
        for latex in [
            "x",
            "e^{i\\pi} + 1 = 0",
            "\\text{größe} (a) [b] |c|",
            "α → β",
        ] {
            let markdown = image(latex);
            let url = markdown.trim_start_matches("![](").trim_end_matches(')');
            assert!(!url.contains([' ', '(', ')']), "{url}");
            assert_eq!(math_from_url(url).as_deref(), Some(latex));
        }
        assert_eq!(math_from_url("https://example.com/a.png"), None);
        assert_eq!(math_from_url("chatshell-math:%G0"), None);
    }
}
