//! SKILL.md documents: the flat frontmatter parser every platform reads a
//! skill with, the renderer that writes one back, and the manifest helpers
//! that give a skill directory its content hash.
//!
//! Desktop's scanner, the iOS and Android skill repositories, and the
//! library editors all go through here, so a SKILL.md written on one device
//! parses to the same row on every other one (a stale parse would make
//! desktop's reconcile rewrite the row after every materialize).

use crate::store::skill_file::SkillFile;

/// The file that holds a skill's frontmatter and instructions.
pub const FILE_NAME: &str = "SKILL.md";

/// Frontmatter fields read from SKILL.md.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Frontmatter {
    /// Stable id (`metadata.id`; the flat parser also accepts a top-level
    /// `id`). Hosts honour it for builtin skills only.
    pub id: Option<String>,
    pub name: Option<String>,
    pub description: Option<String>,
    pub icon: Option<String>,
    pub required_tools: Option<Vec<String>>,
    pub disable_model_invocation: Option<bool>,
    pub disable_user_invocation: Option<bool>,
}

/// The skill row fields a SKILL.md yields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillDocument {
    pub name: String,
    pub description: Option<String>,
    pub icon: Option<String>,
    pub required_tool_ids: Vec<String>,
    pub allow_model_invocation: bool,
    pub allow_user_invocation: bool,
    pub instructions: String,
}

/// Parse a SKILL.md stored in directory `folder`; the name falls back to the
/// folder name.
pub fn parse(content: &str, folder: &str) -> SkillDocument {
    let (fm, instructions) = parse_frontmatter(content);
    SkillDocument {
        name: fm.name.unwrap_or_else(|| folder.to_string()),
        description: fm.description,
        icon: fm.icon,
        required_tool_ids: fm.required_tools.unwrap_or_default(),
        allow_model_invocation: !fm.disable_model_invocation.unwrap_or(false),
        allow_user_invocation: !fm.disable_user_invocation.unwrap_or(false),
        instructions,
    }
}

/// The full SKILL.md for a skill: frontmatter from its metadata, then the
/// instructions body. Every field round-trips through [`parse`] unchanged.
pub fn render(skill: &SkillDocument) -> String {
    let mut lines = vec!["---".to_string()];
    lines.extend(scalar("name", &skill.name));
    if let Some(description) = skill.description.as_deref().filter(|d| !d.is_empty()) {
        lines.extend(scalar("description", description));
    }
    if let Some(icon) = skill.icon.as_deref().filter(|i| !i.is_empty()) {
        lines.extend(scalar("icon", icon));
    }
    if !skill.required_tool_ids.is_empty() {
        lines.push("required_tools:".to_string());
        lines.extend(skill.required_tool_ids.iter().map(|id| format!("  - {id}")));
    }
    if !skill.allow_model_invocation {
        lines.push("disable_model_invocation: true".to_string());
    }
    if !skill.allow_user_invocation {
        lines.push("disable_user_invocation: true".to_string());
    }
    lines.push("---".to_string());
    format!("{}\n\n{}\n", lines.join("\n"), skill.instructions.trim())
}

/// `key: value` as a plain scalar when the parser reads it back verbatim,
/// else a literal block (`key: |`), which keeps quotes, newlines, and
/// `|`/`>` prefixes intact.
fn scalar(key: &str, value: &str) -> Vec<String> {
    let plain_is_safe = !value.is_empty()
        && !value.contains(['\n', '\r', '\u{85}', '\u{2028}', '\u{2029}'])
        && !value.starts_with(['"', '\'', '|', '>'])
        && !value.ends_with(['"', '\''])
        && value == value.trim();
    if plain_is_safe {
        return vec![format!("{key}: {value}")];
    }
    let mut out = vec![format!("{key}: |")];
    out.extend(value.split('\n').map(|line| {
        if line.trim().is_empty() {
            String::new()
        } else {
            format!("  {line}")
        }
    }));
    out
}

/// The SKILL.md a new skill starts from.
pub fn template(name: &str) -> String {
    format!(
        "---\nname: {name}\ndescription: Describe what this skill does and when to use it.\n---\n\n# {name}\n\nWrite the instructions here.\n"
    )
}

/// Folder-name rule for new skills: `^[A-Za-z0-9_-][A-Za-z0-9._-]*$`.
pub fn is_valid_folder_name(name: &str) -> bool {
    let allowed =
        |c: char, dot: bool| c.is_ascii_alphanumeric() || c == '_' || c == '-' || (dot && c == '.');
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if allowed(first, false) => chars.all(|c| allowed(c, true)),
        _ => false,
    }
}

/// Sort a manifest into its canonical order: paths compared bytewise.
pub fn sort_manifest(files: &mut [SkillFile]) {
    files.sort_by(|a, b| a.path.cmp(&b.path));
}

/// Digest of a whole manifest: the skill's content hash. Any added,
/// removed, renamed, edited or chmod-ed file changes it.
pub fn manifest_hash(files: &[SkillFile]) -> String {
    let mut hasher = blake3::Hasher::new();
    for f in files {
        hasher.update(f.path.as_bytes());
        hasher.update(&[0]);
        hasher.update(f.hash.as_bytes());
        hasher.update(&[if f.executable { 1 } else { 0 }]);
        hasher.update(&[0]);
    }
    hasher.finalize().to_hex().to_string()
}

/// Parse YAML frontmatter from markdown content.
/// Frontmatter is delimited by `---` at the start of the file.
///
/// Returns (frontmatter, body_content)
pub fn parse_frontmatter(content: &str) -> (Frontmatter, String) {
    let trimmed = content.trim_start();

    if !trimmed.starts_with("---") {
        return (Frontmatter::default(), content.to_string());
    }

    // Find the closing ---
    let after_opening = &trimmed[3..];
    if let Some(end_pos) = after_opening.find("\n---") {
        let yaml_str = &after_opening[..end_pos].trim();
        let body_start = end_pos + 4; // skip "\n---"
        let body = after_opening[body_start..].trim().to_string();

        let frontmatter = parse_yaml_frontmatter(yaml_str);
        (frontmatter, body)
    } else {
        // No closing ---, treat entire content as body
        (Frontmatter::default(), content.to_string())
    }
}

/// Simple YAML-like frontmatter parser (avoids pulling in a full YAML crate)
fn parse_yaml_frontmatter(yaml: &str) -> Frontmatter {
    let mut fm = Frontmatter::default();
    let lines: Vec<&str> = yaml.lines().collect();
    let mut current_list_key: Option<String> = None;
    let mut list_items: Vec<String> = Vec::new();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();
        let indent = indent_of(line);
        i += 1;

        // List item under the pending list key
        if let Some(item) = trimmed.strip_prefix("- ") {
            list_items.push(unquote(item.trim()).to_string());
            continue;
        }

        // Flush any pending list
        if let Some(key) = current_list_key.take()
            && !list_items.is_empty()
        {
            if key == "required_tools" {
                fm.required_tools = Some(list_items.clone());
            }
            list_items.clear();
        }

        let Some((key, raw)) = split_key(trimmed) else {
            continue;
        };
        let raw = raw.trim();

        let value = if let Some(style) = BlockStyle::parse(raw) {
            // `key: |` / `key: >` (with optional chomping/indent indicators):
            // the value is every following line indented deeper than the key.
            let mut block = Vec::new();
            while i < lines.len() && (lines[i].trim().is_empty() || indent_of(lines[i]) > indent) {
                block.push(lines[i]);
                i += 1;
            }
            style.render(&block)
        } else if raw.is_empty() {
            // Start of a list or of a nested mapping (e.g. `metadata:`;
            // nested keys are read flat on the following lines).
            current_list_key = Some(key.to_string());
            continue;
        } else {
            // Plain or quoted scalar, possibly continued on deeper-indented
            // lines that are not keys themselves (YAML line folding).
            let mut value = raw.to_string();
            while i < lines.len()
                && indent_of(lines[i]) > indent
                && !lines[i].trim().is_empty()
                && split_key(lines[i].trim()).is_none()
                && !lines[i].trim().starts_with("- ")
            {
                value.push(' ');
                value.push_str(lines[i].trim());
                i += 1;
            }
            unquote(&value).to_string()
        };

        match key {
            "id" => fm.id = Some(value),
            "name" => fm.name = Some(value),
            "description" => fm.description = Some(value),
            "icon" => fm.icon = Some(value),
            "disable_model_invocation" => fm.disable_model_invocation = Some(value == "true"),
            "disable_user_invocation" => fm.disable_user_invocation = Some(value == "true"),
            _ => {}
        }
    }

    // Flush any remaining list
    if let Some(key) = current_list_key
        && !list_items.is_empty()
        && key == "required_tools"
    {
        fm.required_tools = Some(list_items)
    }

    fm
}

fn indent_of(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

/// `key: value` where the key is a plain identifier. Prose such as
/// "Triggers on: x" inside a folded value is not a key.
fn split_key(trimmed: &str) -> Option<(&str, &str)> {
    let (key, value) = trimmed.split_once(':')?;
    let key = key.trim();
    let is_ident = !key.is_empty()
        && key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.');
    // `key:value` without a space is a scalar (e.g. a URL), not a mapping.
    let separated = value.is_empty() || value.starts_with([' ', '\t']);
    (is_ident && separated).then_some((key, value))
}

fn unquote(value: &str) -> &str {
    let v = value.trim();
    for q in ['"', '\''] {
        if v.len() >= 2 && v.starts_with(q) && v.ends_with(q) {
            return &v[1..v.len() - 1];
        }
    }
    v
}

/// YAML block scalar header: `|` (literal) or `>` (folded), optionally
/// followed by a chomping (`-`/`+`) and/or indentation indicator.
struct BlockStyle {
    folded: bool,
    keep_trailing: bool,
}

impl BlockStyle {
    fn parse(raw: &str) -> Option<Self> {
        let mut chars = raw.chars();
        let folded = match chars.next()? {
            '|' => false,
            '>' => true,
            _ => return None,
        };
        let rest: String = chars.collect();
        if !rest
            .chars()
            .all(|c| c == '-' || c == '+' || c.is_ascii_digit())
        {
            return None;
        }
        Some(Self {
            folded,
            keep_trailing: rest.contains('+'),
        })
    }

    fn render(&self, block: &[&str]) -> String {
        let base = block
            .iter()
            .filter(|l| !l.trim().is_empty())
            .map(|l| indent_of(l))
            .min()
            .unwrap_or(0);
        let body: Vec<&str> = block
            .iter()
            .map(|l| {
                if l.len() >= base {
                    &l[base..]
                } else {
                    l.trim_start()
                }
            })
            .collect();
        let text = if self.folded {
            // Lines fold into spaces; blank lines become paragraph breaks.
            let mut out = String::new();
            for line in &body {
                if line.trim().is_empty() {
                    out.push('\n');
                } else {
                    if !out.is_empty() && !out.ends_with('\n') {
                        out.push(' ');
                    }
                    out.push_str(line.trim_end());
                }
            }
            out
        } else {
            body.join("\n")
        };
        if self.keep_trailing {
            text
        } else {
            text.trim_end().to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_frontmatter_basic() {
        let content = r#"---
name: Test Skill
description: A test skill
icon: "test-tube"
---

# Instructions

Do something useful."#;

        let (fm, body) = parse_frontmatter(content);
        assert_eq!(fm.name, Some("Test Skill".to_string()));
        assert_eq!(fm.description, Some("A test skill".to_string()));
        assert_eq!(fm.icon, Some("test-tube".to_string()));
        assert!(body.contains("# Instructions"));
        assert!(body.contains("Do something useful."));
    }

    #[test]
    fn test_parse_frontmatter_with_list() {
        let content = r#"---
name: Search Expert
required_tools:
  - builtin-web-search
  - builtin-web-fetch
---

Search the web for information."#;

        let (fm, body) = parse_frontmatter(content);
        assert_eq!(fm.name, Some("Search Expert".to_string()));
        assert_eq!(
            fm.required_tools,
            Some(vec![
                "builtin-web-search".to_string(),
                "builtin-web-fetch".to_string()
            ])
        );
        assert!(body.contains("Search the web"));
    }

    #[test]
    fn test_parse_frontmatter_no_frontmatter() {
        let content = "# Just a regular markdown file\n\nWith content.";
        let (fm, body) = parse_frontmatter(content);
        assert!(fm.name.is_none());
        assert_eq!(body, content);
    }

    #[test]
    fn test_parse_frontmatter_invocation_flags() {
        let content = r#"---
name: Auto Only
disable_user_invocation: true
---

Instructions here."#;

        let (fm, _body) = parse_frontmatter(content);
        assert_eq!(fm.name, Some("Auto Only".to_string()));
        assert_eq!(fm.disable_user_invocation, Some(true));
        assert!(fm.disable_model_invocation.is_none());
    }

    #[test]
    fn parse_yaml_block_scalars() {
        let yaml = "\
name: billing
description: |
  Analyze AWS costs, find savings.
  Triggers on: AWS bill, pricing.
metadata:
  version: \"1\"
";
        let fm = parse_yaml_frontmatter(yaml);
        assert_eq!(
            fm.description.as_deref(),
            Some("Analyze AWS costs, find savings.\nTriggers on: AWS bill, pricing.")
        );
        assert_eq!(fm.name.as_deref(), Some("billing"));

        let folded = parse_yaml_frontmatter("description: >-\n  one\n  two\n\n  three\nname: n\n");
        assert_eq!(folded.description.as_deref(), Some("one two\nthree"));
        assert_eq!(folded.name.as_deref(), Some("n"));
    }

    #[test]
    fn parse_yaml_folds_plain_continuation_lines() {
        let yaml = "\
description: Provisions EC2 workloads
  and Auto Scaling groups. Triggers on: ASG.
icon: x
";
        let fm = parse_yaml_frontmatter(yaml);
        assert_eq!(
            fm.description.as_deref(),
            Some("Provisions EC2 workloads and Auto Scaling groups. Triggers on: ASG.")
        );
        assert_eq!(fm.icon.as_deref(), Some("x"));
    }

    #[test]
    fn parse_yaml_reads_nested_metadata_id_flat() {
        let fm = parse_yaml_frontmatter("name: a\nmetadata:\n  id: 019a\n  author: me\n");
        assert_eq!(fm.id.as_deref(), Some("019a"));
        assert_eq!(fm.name.as_deref(), Some("a"));
    }

    #[test]
    fn parse_frontmatter_unclosed_delimiter_treated_as_body() {
        let content = "---\nname: Ghost\nnever closed";
        let (fm, body) = parse_frontmatter(content);
        assert_eq!(fm.name, None);
        assert_eq!(body, content);
    }

    #[test]
    fn parse_frontmatter_empty_block_and_empty_content() {
        let (fm, body) = parse_frontmatter("---\n---\nbody text");
        assert_eq!(fm.name, None);
        assert_eq!(body, "body text");

        let (fm, body) = parse_frontmatter("");
        assert_eq!(fm.name, None);
        assert_eq!(body, "");

        let (fm, body) = parse_frontmatter("   \n\t\n");
        assert_eq!(fm.name, None);
        assert_eq!(body, "   \n\t\n");
    }

    #[test]
    fn parse_frontmatter_tolerates_leading_whitespace() {
        let content = "\n\n  ---\nname: Indented\n---\n\nbody";
        let (fm, body) = parse_frontmatter(content);
        assert_eq!(fm.name, Some("Indented".to_string()));
        assert_eq!(body, "body");
    }

    #[test]
    fn parse_yaml_quoted_values_and_flags() {
        let yaml = "\
name: 'Single Quoted'
description: \"Double Quoted\"
icon: \"\u{1f9e9}\"
unknown_key: ignored
a line without colon
disable_model_invocation: false
disable_user_invocation: true
";
        let fm = parse_yaml_frontmatter(yaml);
        assert_eq!(fm.name, Some("Single Quoted".to_string()));
        assert_eq!(fm.description, Some("Double Quoted".to_string()));
        assert_eq!(fm.icon, Some("\u{1f9e9}".to_string()));
        assert_eq!(fm.disable_model_invocation, Some(false));
        assert_eq!(fm.disable_user_invocation, Some(true));
        assert!(fm.required_tools.is_none());
    }

    #[test]
    fn parse_yaml_flushes_list_when_next_key_appears() {
        let yaml = "\
required_tools:
  - tool-a
  - \"tool-b\"
name: After List
";
        let fm = parse_yaml_frontmatter(yaml);
        assert_eq!(
            fm.required_tools,
            Some(vec!["tool-a".to_string(), "tool-b".to_string()])
        );
        assert_eq!(fm.name, Some("After List".to_string()));
    }

    #[test]
    fn parse_yaml_ignores_empty_and_foreign_list_keys() {
        let yaml = "\
description:
name: Kept
tags:
  - a
  - b
";
        let fm = parse_yaml_frontmatter(yaml);
        assert_eq!(fm.name, Some("Kept".to_string()));
        assert_eq!(fm.description, None, "empty value without items is no list");
        assert!(
            fm.required_tools.is_none(),
            "lists under other keys must be dropped"
        );
    }

    fn doc(name: &str) -> SkillDocument {
        SkillDocument {
            name: name.to_string(),
            description: None,
            icon: None,
            required_tool_ids: vec![],
            allow_model_invocation: true,
            allow_user_invocation: true,
            instructions: "Do the thing.".to_string(),
        }
    }

    #[test]
    fn render_round_trips_through_parse() {
        let tricky = [
            "plain words",
            "\"starts with a quote",
            "ends with a quote'",
            "| looks like a block",
            "> folded marker",
            "two\nlines",
            "  padded  ",
            "Triggers on: a colon inside",
            "key: value",
            "trailing blank\n\nparagraph",
        ];
        for value in tricky {
            let mut skill = doc("demo");
            skill.description = Some(value.to_string());
            skill.icon = Some(value.to_string());
            skill.required_tool_ids = vec!["builtin-bash".into(), "builtin-web-search".into()];
            skill.allow_model_invocation = false;
            skill.allow_user_invocation = false;
            let parsed = parse(&render(&skill), "folder");
            // Literal blocks keep inner text; outer whitespace is trimmed.
            let expected = value.trim();
            assert_eq!(parsed.description.as_deref(), Some(expected), "{value:?}");
            assert_eq!(parsed.icon, parsed.description, "{value:?}");
            assert_eq!(parsed.required_tool_ids, skill.required_tool_ids);
            assert!(!parsed.allow_model_invocation && !parsed.allow_user_invocation);
            assert_eq!(parsed.instructions, "Do the thing.");
        }
    }

    #[test]
    fn render_omits_defaults_and_name_falls_back_to_folder() {
        let text = render(&doc("demo"));
        assert_eq!(text, "---\nname: demo\n---\n\nDo the thing.\n");
        assert_eq!(parse("no frontmatter", "folder").name, "folder");
    }

    #[test]
    fn template_parses_to_its_name() {
        let parsed = parse(&template("pdf-tools"), "x");
        assert_eq!(parsed.name, "pdf-tools");
        assert_eq!(
            parsed.description.as_deref(),
            Some("Describe what this skill does and when to use it.")
        );
        assert!(parsed.instructions.starts_with("# pdf-tools"));
    }

    #[test]
    fn folder_names() {
        for ok in ["pdf-tools", "a", "_x", "v1.2", "A_b-c"] {
            assert!(is_valid_folder_name(ok), "{ok}");
        }
        for bad in ["", ".hidden", "a/b", "a b", "\u{e9}t\u{e9}"] {
            assert!(!is_valid_folder_name(bad), "{bad}");
        }
        assert!(is_valid_folder_name("-leading-dash"));
    }

    #[test]
    fn manifest_sort_and_hash() {
        let file = |path: &str, exec: bool| SkillFile {
            path: path.to_string(),
            hash: "h".to_string(),
            size: 1,
            executable: exec,
        };
        let mut files = vec![
            file("b.md", false),
            file("SKILL.md", false),
            file("a/x.sh", true),
        ];
        sort_manifest(&mut files);
        let paths: Vec<_> = files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(paths, ["SKILL.md", "a/x.sh", "b.md"]);
        let base = manifest_hash(&files);
        files[1].executable = false;
        assert_ne!(base, manifest_hash(&files));
        assert_eq!(base.len(), 64);
    }
}
