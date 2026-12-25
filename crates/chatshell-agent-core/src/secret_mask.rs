//! Masking of secret values in shell tool output.
//!
//! Commands inherit the user's environment, secrets included, and programs
//! in the sandbox can read project configuration such as `.env`. A secret
//! value a command prints must not reach the model or the stored
//! conversation in readable form (INV-CX-4). Before a tool result leaves
//! the shell tool, every known secret value is replaced by a mask that
//! keeps its first and last two characters.
//!
//! This is defence in depth, not a boundary: an encoded or split value
//! passes through unchanged.

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::Path;

use crate::shell_env;

/// Values shorter than this are never masked (too many false matches).
pub const MIN_SECRET_LEN: usize = 8;

/// Stars between the kept characters. Fixed, so the mask does not reveal
/// the value's length.
const MASK_STARS: &str = "************";

/// The mask of `value`: its first and last two characters around a fixed
/// run of stars.
pub fn mask_value(value: &str) -> String {
    let chars: Vec<char> = value.chars().collect();
    let head: String = chars.iter().take(2).collect();
    let tail: String = chars[chars.len().saturating_sub(2)..].iter().collect();
    format!("{head}{MASK_STARS}{tail}")
}

/// Secret values to mask in a session's output.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MaskSet {
    values: BTreeSet<String>,
}

impl MaskSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Add one value (trimmed; ignored when shorter than
    /// [`MIN_SECRET_LEN`]).
    pub fn insert(&mut self, value: &str) {
        let value = value.trim();
        if value.chars().count() >= MIN_SECRET_LEN {
            self.values.insert(value.to_string());
        }
    }

    pub fn extend(&mut self, other: &MaskSet) {
        self.values.extend(other.values.iter().cloned());
    }

    /// Values of the secret variables of `env` (by name or value shape).
    pub fn from_env(env: &[(String, String)]) -> Self {
        let mut set = Self::new();
        for (name, value) in env {
            if shell_env::is_secret(name, value) {
                set.insert(value);
            }
        }
        set
    }

    /// Replace every known value in `text`, longest first (so a value that
    /// contains another is masked whole). Credential-shaped words that are
    /// not in the set are masked too.
    pub fn apply<'a>(&self, text: &'a str) -> Cow<'a, str> {
        let mut out: Cow<'a, str> = Cow::Borrowed(text);
        let mut values: Vec<&String> = self.values.iter().collect();
        values.sort_by_key(|v| std::cmp::Reverse(v.len()));
        for value in values {
            if out.contains(value.as_str()) {
                out = Cow::Owned(out.replace(value.as_str(), &mask_value(value)));
            }
        }
        match mask_shaped_words(&out) {
            Some(masked) => Cow::Owned(masked),
            None => out,
        }
    }
}

/// Mask words that have the shape of a credential (known token prefixes,
/// AWS key ids, JWTs, URLs with a password). `None` when nothing changed.
fn mask_shaped_words(text: &str) -> Option<String> {
    let mut changed = false;
    let mut out = String::with_capacity(text.len());
    let mut word_start: Option<usize> = None;
    let is_word = |c: char| !(c.is_whitespace() || matches!(c, '"' | '\'' | '`' | ',' | ';' | '='));
    let flush = |out: &mut String, word: &str, changed: &mut bool| {
        if !word.contains(MASK_STARS) && shell_env::is_secret_value(word) {
            out.push_str(&mask_value(word));
            *changed = true;
        } else {
            out.push_str(word);
        }
    };
    for (i, c) in text.char_indices() {
        if is_word(c) {
            if word_start.is_none() {
                word_start = Some(i);
            }
        } else {
            if let Some(start) = word_start.take() {
                flush(&mut out, &text[start..i], &mut changed);
            }
            out.push(c);
        }
    }
    if let Some(start) = word_start {
        flush(&mut out, &text[start..], &mut changed);
    }
    changed.then_some(out)
}

/// Values of a dotenv file (`NAME=value`, optional `export`, quotes
/// removed, comments skipped). Malformed lines contribute nothing.
pub fn dotenv_values(content: &str) -> Vec<String> {
    let mut values = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        if !shell_env::is_valid_name(name.trim()) {
            continue;
        }
        let value = value.trim();
        let value = match value.chars().next() {
            Some(q @ ('"' | '\'')) => value[1..].split(q).next().unwrap_or(""),
            _ => value.split(" #").next().unwrap_or(value).trim(),
        };
        if !value.is_empty() {
            values.push(value.to_string());
        }
    }
    values
}

/// Token values in an npm rc file (`_authToken`, `_auth`, `_password`).
pub fn npmrc_values(content: &str) -> Vec<String> {
    let mut values = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        if key.ends_with("_authToken") || key.ends_with("_auth") || key.ends_with("_password") {
            let value = value.trim().trim_matches('"');
            if !value.is_empty() && !value.starts_with("${") {
                values.push(value.to_string());
            }
        }
    }
    values
}

/// Project secret files read for masking: dotenv files at the root.
fn is_project_dotenv(name: &str) -> bool {
    name == ".env" || name == ".envrc" || (name.starts_with(".env.") && !name.ends_with(".example"))
}

/// Secret values from project configuration under `root` (dotenv files at
/// the root) and from the user's `~/.npmrc`. Unreadable files contribute
/// nothing.
pub fn config_file_values(root: Option<&Path>, home: Option<&Path>) -> MaskSet {
    let mut set = MaskSet::new();
    if let Some(root) = root
        && let Ok(entries) = std::fs::read_dir(root)
    {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(name) = name.to_str() else { continue };
            if !is_project_dotenv(name) || !entry.path().is_file() {
                continue;
            }
            if let Ok(content) = std::fs::read_to_string(entry.path()) {
                for value in dotenv_values(&content) {
                    set.insert(&value);
                }
            }
        }
    }
    if let Some(home) = home
        && let Ok(content) = std::fs::read_to_string(home.join(".npmrc"))
    {
        for value in npmrc_values(&content) {
            set.insert(&value);
        }
    }
    set
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_keeps_two_characters_each_side() {
        assert_eq!(
            mask_value("ghp_abcdefghijklmnopqrstuvwxyz0123456789"),
            "gh************89"
        );
    }

    #[test]
    fn apply_masks_known_values_and_credential_shapes() {
        let mut set = MaskSet::new();
        set.insert("super-secret-value-1");
        set.insert("short");
        assert_eq!(set.len(), 1);
        let out = set.apply("token=super-secret-value-1 and AKIAIOSFODNN7EXAMPLE end");
        assert_eq!(out, "token=su************-1 and AK************LE end");
        let untouched = set.apply("nothing to see here");
        assert!(matches!(untouched, Cow::Borrowed(_)));
    }

    #[test]
    fn longer_values_are_masked_whole() {
        let mut set = MaskSet::new();
        set.insert("abcdefgh");
        set.insert("abcdefgh-and-more");
        assert_eq!(set.apply("x abcdefgh-and-more y"), "x ab************re y");
    }

    #[test]
    fn env_secrets_feed_the_set() {
        let env = vec![
            (
                "GH_TOKEN".to_string(),
                "gho_0123456789abcdefghij".to_string(),
            ),
            (
                "DATABASE_URL".to_string(),
                "postgres://u:pw@h/db".to_string(),
            ),
            ("JAVA_HOME".to_string(), "/opt/jdk-21-home".to_string()),
        ];
        let set = MaskSet::from_env(&env);
        assert_eq!(set.len(), 2);
        let out = set.apply("url=postgres://u:pw@h/db home=/opt/jdk-21-home");
        assert_eq!(out, "url=po************db home=/opt/jdk-21-home");
    }

    #[test]
    fn dotenv_and_npmrc_parsing() {
        let env = "# c\nexport API_KEY=\"abc def 123\"\nPORT=3000\nNAME='x y'\nBAD LINE\nURL=http://h # note\n";
        assert_eq!(
            dotenv_values(env),
            vec!["abc def 123", "3000", "x y", "http://h"]
        );
        let npmrc = "registry=https://r\n//r/:_authToken=npm_abcdefghijklmnop\n//x/:_authToken=${NPM_TOKEN}\n";
        assert_eq!(npmrc_values(npmrc), vec!["npm_abcdefghijklmnop"]);
    }

    #[test]
    fn config_files_are_read_from_root_and_home() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join(".env"), "SECRET=project-secret-1\n").unwrap();
        std::fs::write(dir.path().join(".env.example"), "SECRET=example-value-x\n").unwrap();
        std::fs::write(
            dir.path().join(".npmrc"),
            "//r/:_authToken=npm_tokenvalue1234\n",
        )
        .unwrap();
        let set = config_file_values(Some(dir.path()), Some(dir.path()));
        let out = set.apply("project-secret-1 example-value-x npm_tokenvalue1234");
        assert!(
            out.starts_with("pr************-1 example-value-x "),
            "{out}"
        );
        assert!(!out.contains("npm_tokenvalue1234"));
    }
}
