//! Inline citations for web results.
//!
//! `web_search` gives every result a short id and `web_fetch` gives the page
//! one. The model writes `[cite:id]` right after a statement that relies on
//! a result ([`CITE_INSTRUCTION`], in both tools' descriptions). The apps
//! render a reply through [`link_citations`]: each marker becomes a
//! numbered link to its source, numbered by first appearance; a marker
//! whose id none of the reply's tool calls produced is dropped. The stored
//! reply keeps the raw markers.

use std::collections::HashMap;

use rand::RngCore;

use crate::tools::web::SearchOutput;

/// How the tools ask the model to cite.
pub const CITE_INSTRUCTION: &str = "Cite a statement that relies on a result by writing \
    [cite:id] right after it, with the result's id copied exactly (chain markers for several \
    sources). The app turns markers into numbered links, so do not add a separate sources list.";

/// One source a reply can cite.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CitationSource {
    pub id: String,
    pub title: String,
    pub url: String,
}

/// A fresh citation id: six lowercase hex digits.
pub fn new_citation_id() -> String {
    let mut bytes = [0u8; 3];
    rand::rngs::OsRng.fill_bytes(&mut bytes);
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The `web_fetch` report line that carries the page's citation id.
pub const FETCH_CITATION_LABEL: &str = "**Citation id:** ";

/// The sources one tool call's stored output offers.
pub fn citation_sources(tool_name: &str, output: &str) -> Vec<CitationSource> {
    match tool_name {
        "web_search" => serde_json::from_str::<SearchOutput>(output)
            .map(|parsed| {
                parsed
                    .results
                    .into_iter()
                    .filter(|r| !r.id.is_empty() && !r.url.is_empty())
                    .map(|r| CitationSource {
                        id: r.id,
                        title: r.title,
                        url: r.url,
                    })
                    .collect()
            })
            .unwrap_or_default(),
        "web_fetch" => fetch_source(output).into_iter().collect(),
        _ => Vec::new(),
    }
}

/// The page a `web_fetch` report describes: its header runs up to `---`.
fn fetch_source(output: &str) -> Option<CitationSource> {
    let (mut id, mut title, mut url) = (None, String::new(), None);
    for line in output.lines() {
        if line == "---" {
            break;
        }
        if let Some(rest) = line.strip_prefix("# ") {
            title = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("**URL:** ") {
            url = Some(rest.trim().to_string());
        } else if let Some(rest) = line.strip_prefix(FETCH_CITATION_LABEL) {
            id = Some(rest.trim().to_string());
        }
    }
    Some(CitationSource {
        id: id.filter(|id| !id.is_empty())?,
        title,
        url: url.filter(|url| !url.is_empty())?,
    })
}

/// The id inside a `[cite:id]` marker at the start of `text`, and the
/// marker's length.
fn marker_at(text: &str) -> Option<(&str, usize)> {
    let rest = text.strip_prefix("[cite:")?;
    let end = rest.find(']')?;
    let id = &rest[..end];
    let valid = !id.is_empty()
        && id.len() <= 32
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_');
    valid.then_some((id, "[cite:".len() + end + 1))
}

/// A URL that cannot end a markdown link destination early.
fn link_destination(url: &str) -> String {
    url.replace(' ', "%20")
        .replace('(', "%28")
        .replace(')', "%29")
        .replace('<', "%3C")
        .replace('>', "%3E")
}

/// `content` with each `[cite:id]` marker turned into a numbered markdown
/// link (`[[1]](url)`), numbered by the first appearance of each source URL.
/// Markers with an unknown id are removed; fenced code is left alone.
pub fn link_citations(content: &str, sources: &[CitationSource]) -> String {
    if !content.contains("[cite:") {
        return content.to_string();
    }
    let by_id: HashMap<&str, &CitationSource> =
        sources.iter().map(|s| (s.id.as_str(), s)).collect();
    let mut numbers: HashMap<&str, usize> = HashMap::new();
    let mut output = String::with_capacity(content.len());
    let mut in_fence = false;
    for line in content.split_inclusive('\n') {
        if line.trim_start().starts_with("```") {
            in_fence = !in_fence;
        }
        if in_fence || !line.contains("[cite:") {
            output.push_str(line);
            continue;
        }
        let mut rest = line;
        while let Some(start) = rest.find("[cite:") {
            output.push_str(&rest[..start]);
            let candidate = &rest[start..];
            match marker_at(candidate) {
                Some((id, len)) => {
                    if let Some(source) = by_id.get(id) {
                        let next = numbers.len() + 1;
                        let number = *numbers.entry(source.url.as_str()).or_insert(next);
                        output
                            .push_str(&format!("[[{number}]]({})", link_destination(&source.url)));
                    }
                    rest = &candidate[len..];
                }
                None => {
                    output.push_str("[cite:");
                    rest = &candidate["[cite:".len()..];
                }
            }
        }
        output.push_str(rest);
    }
    output
}

/// The tool calls of one reply, as [`link_citations_for_calls`] reads them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolOutput<'a> {
    pub tool_name: &'a str,
    pub output: &'a str,
}

/// [`link_citations`] with the sources of a reply's tool calls.
pub fn link_citations_for_calls(content: &str, calls: &[ToolOutput<'_>]) -> String {
    if !content.contains("[cite:") {
        return content.to_string();
    }
    let sources: Vec<CitationSource> = calls
        .iter()
        .flat_map(|call| citation_sources(call.tool_name, call.output))
        .collect();
    link_citations(content, &sources)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(id: &str, url: &str) -> CitationSource {
        CitationSource {
            id: id.into(),
            title: format!("Title {id}"),
            url: url.into(),
        }
    }

    #[test]
    fn ids_are_six_hex_digits() {
        let id = new_citation_id();
        assert_eq!(id.len(), 6);
        assert!(id.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn markers_become_links_numbered_by_first_appearance() {
        let sources = [
            source("a1", "https://a.example/"),
            source("b2", "https://b.example/x (y)"),
            // Another part of the same page: same number.
            source("a9", "https://a.example/"),
        ];
        let content = "B says so. [cite:b2] A agrees.[cite:a1][cite:a9] Gone [cite:zz]!";
        assert_eq!(
            link_citations(content, &sources),
            "B says so. [[1]](https://b.example/x%20%28y%29) A agrees.[[2]](https://a.example/)\
             [[2]](https://a.example/) Gone !"
        );
    }

    #[test]
    fn code_and_malformed_markers_are_left_alone() {
        let sources = [source("a1", "https://a.example/")];
        let content = "```\n[cite:a1]\n```\nSee [cite:a1] and [cite:bad id] and [cite:a1";
        assert_eq!(
            link_citations(content, &sources),
            "```\n[cite:a1]\n```\nSee [[1]](https://a.example/) and [cite:bad id] and [cite:a1"
        );
        assert_eq!(link_citations("no markers", &sources), "no markers");
    }

    #[test]
    fn sources_come_from_search_json_and_fetch_reports() {
        let search = r#"{"query": "q", "engine": "Bing", "results": [
            {"id": "a1b2c3", "title": "Rust", "url": "https://rust-lang.org/", "snippet": "s"},
            {"title": "No id", "url": "https://x.example/", "snippet": ""}
        ]}"#;
        assert_eq!(
            citation_sources("web_search", search),
            vec![CitationSource {
                id: "a1b2c3".into(),
                title: "Rust".into(),
                url: "https://rust-lang.org/".into(),
            }]
        );
        let fetch = "# Page\n\n**URL:** https://p.example/\n**Citation id:** d4e5f6\n\n---\n\n\
                     **URL:** https://ignored.example/";
        assert_eq!(
            citation_sources("web_fetch", fetch),
            vec![CitationSource {
                id: "d4e5f6".into(),
                title: "Page".into(),
                url: "https://p.example/".into(),
            }]
        );
        assert!(citation_sources("web_fetch", "**URL:** https://p.example/").is_empty());
        assert!(citation_sources("read", search).is_empty());
        assert!(citation_sources("web_search", "## Search Results for: \"q\"").is_empty());

        let calls = [
            ToolOutput {
                tool_name: "web_search",
                output: search,
            },
            ToolOutput {
                tool_name: "web_fetch",
                output: fetch,
            },
        ];
        assert_eq!(
            link_citations_for_calls("X [cite:d4e5f6], Y [cite:a1b2c3].", &calls),
            "X [[1]](https://p.example/), Y [[2]](https://rust-lang.org/)."
        );
    }
}
