//! What a shell tool call declares it needs beyond the sandbox.
//!
//! The bash tool (and its PowerShell form) takes four optional arguments
//! next to `command`: `network: true` (the command needs network),
//! `sandbox: "outside"` (it must run outside the sandbox), a one-sentence
//! `justification` shown to the user or the classifier, and a
//! `suggested_rule` prefix the user may save.
//!
//! A declaration is a request, never an authorization: the gate decides
//! every escape the same way (card in `ask`, classifier in `auto`). The
//! justification is written by the model and is treated as an untrusted
//! claim wherever it is shown.
//!
//! A command **needs network** when the model declared it or egress
//! detection finds a known client contacting a non-loopback host
//! ([`network_need`]); a jail network denial after the run is the third
//! input and goes through the escalation path.

use crate::shell_dialect::{self, ShellDialect};
use serde_json::Value;

/// Argument name: the command needs network.
pub const NETWORK_ARG: &str = "network";
/// Argument name: `"outside"` runs the command outside the sandbox.
pub const SANDBOX_ARG: &str = "sandbox";
/// Argument name: one sentence about why the command needs more.
pub const JUSTIFICATION_ARG: &str = "justification";
/// Argument name: a command prefix the model proposes saving as a rule.
pub const SUGGESTED_RULE_ARG: &str = "suggested_rule";

/// The `sandbox` value that asks to run outside the sandbox.
pub const SANDBOX_OUTSIDE: &str = "outside";

/// Longest justification kept (characters); longer text is cut.
pub const MAX_JUSTIFICATION_CHARS: usize = 300;
/// Most words kept from a suggested rule.
const MAX_RULE_WORDS: usize = 8;
/// Longest word kept in a suggested rule (characters).
const MAX_RULE_WORD_CHARS: usize = 64;

/// What one call declares.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeclaredRequest {
    pub network: bool,
    pub outside: bool,
    pub justification: Option<String>,
    pub suggested_rule: Vec<String>,
}

impl DeclaredRequest {
    /// Read the declaration from tool-call arguments. Lenient about types
    /// (models send `"true"` for `true`, a string for an array), strict
    /// about content: control characters are dropped and long values cut.
    pub fn from_args(args: &Value) -> Self {
        let network = match args.get(NETWORK_ARG) {
            Some(Value::Bool(flag)) => *flag,
            Some(Value::String(text)) => text.trim().eq_ignore_ascii_case("true"),
            _ => false,
        };
        let outside = args
            .get(SANDBOX_ARG)
            .and_then(Value::as_str)
            .is_some_and(|value| value.trim().eq_ignore_ascii_case(SANDBOX_OUTSIDE));
        let justification = args
            .get(JUSTIFICATION_ARG)
            .and_then(Value::as_str)
            .map(clean_text)
            .filter(|text| !text.is_empty());
        let suggested_rule = match args.get(SUGGESTED_RULE_ARG) {
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(Value::as_str)
                .flat_map(str::split_whitespace)
                .map(str::to_string)
                .collect(),
            Some(Value::String(text)) => text.split_whitespace().map(str::to_string).collect(),
            _ => Vec::new(),
        };
        let suggested_rule = suggested_rule
            .into_iter()
            .map(|word| clean_text(&word))
            .filter(|word| !word.is_empty() && word.chars().count() <= MAX_RULE_WORD_CHARS)
            .take(MAX_RULE_WORDS)
            .collect();
        DeclaredRequest {
            network,
            outside,
            justification,
            suggested_rule,
        }
    }

    /// Whether the call declares anything at all.
    pub fn is_empty(&self) -> bool {
        !self.network
            && !self.outside
            && self.justification.is_none()
            && self.suggested_rule.is_empty()
    }
}

/// One line of model-written text: control characters (newlines included)
/// become spaces, runs of whitespace collapse, and the result is cut to
/// [`MAX_JUSTIFICATION_CHARS`].
fn clean_text(text: &str) -> String {
    let flat: String = text
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let joined = flat.split_whitespace().collect::<Vec<_>>().join(" ");
    match joined.char_indices().nth(MAX_JUSTIFICATION_CHARS) {
        Some((cut, _)) => format!("{}…", &joined[..cut]),
        None => joined,
    }
}

/// Why a shell call needs network before it runs, as the detail a card or
/// the classifier shows: the detected egress (`curl -> example.com`) when
/// a known client contacts a non-loopback host, else the model's
/// declaration. `None` when neither holds (a jail denial after the run is
/// handled by the escalation path).
pub fn network_need(dialect: ShellDialect, args: &Value) -> Option<String> {
    let command = args.get("command").and_then(Value::as_str)?;
    if let Some(egress) = shell_dialect::detect_egress(dialect, command) {
        return Some(egress);
    }
    let declared = DeclaredRequest::from_args(args);
    declared.network.then(|| match &declared.justification {
        Some(justification) => format!("Network requested by the agent: {justification}"),
        None => "Network requested by the agent".to_string(),
    })
}

/// The detail of an outside-the-sandbox card: the justification, or a
/// plain statement when the model gave none.
pub fn outside_detail(declared: &DeclaredRequest) -> String {
    match &declared.justification {
        Some(justification) => format!("Run outside the sandbox: {justification}"),
        None => "The agent asked to run this command outside the sandbox".to_string(),
    }
}

/// Model guidance for a jailed shell tool: what the sandbox allows, what
/// a sandbox failure looks like, and how to ask for more (Codex and
/// Claude Code wording, adapted).
pub fn sandbox_guidance(network_allowed: bool) -> String {
    let network = if network_allowed {
        "Network access is allowed for this conversation."
    } else {
        "Network access is off unless a command is approved for it; connections to localhost \
         work."
    };
    let keychain = if cfg!(target_os = "macos") {
        " The login keychain opens only with network: a CLI tool that keeps its login there \
         (credential helpers, cloud and vendor CLIs) needs `network: true` even for a local \
         check such as its auth status, and without it may report the login as missing or \
         invalid."
    } else if cfg!(windows) {
        " The Windows Credential Manager stays closed inside the sandbox: a CLI tool that keeps \
         its login there needs `sandbox: \"outside\"` even for a local check such as its auth \
         status, and inside may report the login as missing or \"Access is denied\"."
    } else {
        ""
    };
    format!(
        "Sandbox: commands run in an OS sandbox. They can read most files, write only inside the \
         workspace and the scratch directory, and a short list of private locations (SSH and GPG \
         keys, password stores, browser data, shell history) stays closed. {network}{keychain}\n\
         Signs that the sandbox blocked a command: \"Operation not permitted\", \"Permission \
         denied\" or \"Read-only file system\" on paths outside the workspace; DNS or connection \
         failures such as \"Could not resolve host\", \"no such host\", \"getaddrinfo \
         ENOTFOUND\", \"Temporary failure in name resolution\" or \"Could not connect to the \
         endpoint URL\".\n\
         How to ask for more: when a command needs network (package installs, git fetch or push \
         over HTTPS, cloud and vendor CLIs, API calls), set `network: true`. When it can only work \
         outside the sandbox (GUI apps, system settings, programs that cannot start inside it), \
         set `sandbox: \"outside\"`. Add a one-sentence `justification` the user will read, and \
         optionally a `suggested_rule` prefix such as [\"gh\", \"pr\"] the user may save. If a \
         command fails with one of the signs above, rerun it at once with the matching flag and \
         a justification instead of asking in the chat first. Treat each command separately.\n\
         Never suggest rules for shells, interpreters, package runners or destructive commands, \
         and never ask for access to SSH keys, shell startup files or credential stores."
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_every_declared_field() {
        let declared = DeclaredRequest::from_args(&json!({
            "command": "gh pr list",
            "network": true,
            "sandbox": "outside",
            "justification": "Fetch the PR list\nfrom GitHub",
            "suggested_rule": ["gh", "pr"],
        }));
        assert!(declared.network);
        assert!(declared.outside);
        assert_eq!(
            declared.justification.as_deref(),
            Some("Fetch the PR list from GitHub")
        );
        assert_eq!(declared.suggested_rule, vec!["gh", "pr"]);
    }

    #[test]
    fn tolerates_loose_types() {
        let declared = DeclaredRequest::from_args(&json!({
            "network": "true",
            "sandbox": "Outside",
            "suggested_rule": "npm install",
        }));
        assert!(declared.network);
        assert!(declared.outside);
        assert_eq!(declared.suggested_rule, vec!["npm", "install"]);
        let none = DeclaredRequest::from_args(&json!({ "network": "no", "sandbox": "inside" }));
        assert!(none.is_empty());
    }

    #[test]
    fn cuts_long_justifications_and_rule_words() {
        let long = "x".repeat(MAX_JUSTIFICATION_CHARS + 50);
        let declared = DeclaredRequest::from_args(&json!({
            "justification": long,
            "suggested_rule": vec!["a"; 20],
        }));
        let text = declared.justification.unwrap();
        assert_eq!(text.chars().count(), MAX_JUSTIFICATION_CHARS + 1);
        assert!(text.ends_with('…'));
        assert_eq!(declared.suggested_rule.len(), MAX_RULE_WORDS);
    }

    #[test]
    fn network_need_prefers_detected_egress() {
        let detected = network_need(
            ShellDialect::Bash,
            &json!({ "command": "curl https://example.com", "network": true }),
        )
        .unwrap();
        assert!(detected.contains("example.com"), "{detected}");
    }

    #[test]
    fn network_need_covers_any_declared_program() {
        let args = json!({
            "command": "sometool sync",
            "network": true,
            "justification": "Sync the project with the service",
        });
        assert_eq!(
            network_need(ShellDialect::Bash, &args).as_deref(),
            Some("Network requested by the agent: Sync the project with the service")
        );
        assert_eq!(
            network_need(ShellDialect::Bash, &json!({ "command": "sometool sync" })),
            None
        );
    }

    #[test]
    fn loopback_without_a_declaration_needs_nothing() {
        assert_eq!(
            network_need(
                ShellDialect::Bash,
                &json!({ "command": "curl http://localhost:3000" })
            ),
            None
        );
    }
}
