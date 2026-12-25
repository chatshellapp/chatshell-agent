//! Measurement harness for the bash analyzer's warnings inside the jail.
//!
//! Replays a corpus of agent commands through
//! [`bash_security::classify_command`] and reports, per warning, how often
//! it fires without a sandbox and how often it still interrupts inside the
//! jail, under two absorption policies:
//!
//! - **redirects only**: redirect absorption alone (contained output
//!   redirects, heredocs written to files, literal input files), as
//!   before the jail-scoped absorption of contained structure;
//! - **jail-scoped**: the current policy, where [`WarningKind::Contained`]
//!   structure is absorbed too, so only unanalysable commands and the
//!   jail's escapes interrupt.
//!
//! The harness checks the result; it does not gate it. Run it with
//! `cargo run -p chatshell-agent-core --example warn_harness [corpus]`.
//!
//! Corpus format: one command per line; `\n` inside a line is a newline;
//! blank lines and lines starting with `#` are skipped.

use std::collections::BTreeMap;
use std::path::Path;

use crate::bash_security::{
    self, AbsorbScope, BashCwd, ClassifiedWarning, CommandClassification, SecurityVerdict,
    WarningKind,
};

/// The bundled corpus of representative agent commands.
pub const BUNDLED_CORPUS: &str = include_str!("../tests/fixtures/agent_commands.txt");

/// Parse a corpus file's text into commands.
pub fn parse_corpus(text: &str) -> Vec<String> {
    text.lines()
        .map(str::trim_end)
        .filter(|line| !line.trim().is_empty() && !line.trim_start().starts_with('#'))
        .map(|line| line.replace("\\n", "\n"))
        .collect()
}

/// Fire counts of one warning message.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WarningCounts {
    /// Commands the warning fires on (no sandbox: every one interrupts).
    pub fires: usize,
    /// Of those, commands where it still interrupts in the jail when only
    /// redirects are absorbed.
    pub jail_redirects_only: usize,
    /// Of those, commands where it still interrupts in the jail now.
    pub jail_scoped: usize,
}

/// The harness result for one corpus.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HarnessReport {
    pub commands: usize,
    /// Commands the catastrophic blocklist denies (not judged, any mode).
    pub blocked: usize,
    /// Commands with at least one warning (no sandbox).
    pub warned: usize,
    /// Commands that still interrupt in the jail, redirects only.
    pub interrupt_redirects_only: usize,
    /// Commands that still interrupt in the jail, jail-scoped.
    pub interrupt_jail_scoped: usize,
    /// Per warning message.
    pub warnings: BTreeMap<String, WarningCounts>,
}

/// Replay `commands` with the jail rooted at `workspace` (the call's cwd).
pub fn measure(commands: &[String], workspace: &Path) -> HarnessReport {
    let scope = AbsorbScope {
        sandboxed: true,
        roots: vec![workspace.to_path_buf()],
        cwd: BashCwd {
            path: Some(workspace.to_path_buf()),
            trusted: true,
        },
    };
    let mut report = HarnessReport {
        commands: commands.len(),
        ..HarnessReport::default()
    };
    for command in commands {
        let classification = bash_security::classify_command(command);
        match classification.verdict {
            SecurityVerdict::Block(_) => {
                report.blocked += 1;
                continue;
            }
            SecurityVerdict::Allow => continue,
            SecurityVerdict::Warn(_) => report.warned += 1,
        }
        let before = redirects_only(&classification);
        let after_left = stays(command, &classification, &scope);
        let before_left = stays(command, &before, &scope);
        report.interrupt_redirects_only += usize::from(!before_left.is_empty());
        report.interrupt_jail_scoped += usize::from(!after_left.is_empty());
        for warning in &classification.warnings {
            let counts = report.warnings.entry(warning.message.clone()).or_default();
            counts.fires += 1;
            counts.jail_redirects_only += usize::from(before_left.contains(&warning.message));
            counts.jail_scoped += usize::from(after_left.contains(&warning.message));
        }
    }
    report
}

/// The classification as the redirects-only policy saw it: contained
/// structure was never absorbed.
fn redirects_only(classification: &CommandClassification) -> CommandClassification {
    let mut before = classification.clone();
    for warning in &mut before.warnings {
        if warning.kind == WarningKind::Contained {
            warning.kind = WarningKind::Other;
        }
    }
    before
}

/// Messages that still interrupt in the jail.
fn stays(
    command: &str,
    classification: &CommandClassification,
    scope: &AbsorbScope,
) -> Vec<String> {
    let all = || classification.warnings.iter().collect::<Vec<_>>();
    bash_security::remaining_warnings(command, classification, scope)
        .unwrap_or_else(all)
        .into_iter()
        .map(|warning: &ClassifiedWarning| warning.message.clone())
        .collect()
}

/// Share of `part` in `whole` as a percentage string.
fn share(part: usize, whole: usize) -> String {
    if whole == 0 {
        "-".to_string()
    } else {
        format!("{:.0}%", part as f64 * 100.0 / whole as f64)
    }
}

impl HarnessReport {
    /// A Markdown report: totals, then one row per warning, most frequent
    /// first.
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Commands: {} (blocked {}, warned without a sandbox {})\n\n",
            self.commands, self.blocked, self.warned
        ));
        out.push_str(&format!(
            "Interrupting in the jail: redirects only {} ({}), jail-scoped {} ({})\n\n",
            self.interrupt_redirects_only,
            share(self.interrupt_redirects_only, self.warned),
            self.interrupt_jail_scoped,
            share(self.interrupt_jail_scoped, self.warned),
        ));
        out.push_str("| Warning | Fires | Jail, redirects only | Jail-scoped |\n");
        out.push_str("|---|---:|---:|---:|\n");
        let mut rows: Vec<_> = self.warnings.iter().collect();
        rows.sort_by(|a, b| b.1.fires.cmp(&a.1.fires).then(a.0.cmp(b.0)));
        for (message, counts) in rows {
            let message = message.trim_start_matches("[security notice] ");
            out.push_str(&format!(
                "| {} | {} | {} ({}) | {} ({}) |\n",
                message.replace('|', "\\|"),
                counts.fires,
                counts.jail_redirects_only,
                share(counts.jail_redirects_only, counts.fires),
                counts.jail_scoped,
                share(counts.jail_scoped, counts.fires),
            ));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_jail_scoped_policy_never_interrupts_more_than_redirects_only() {
        let ws = tempfile::tempdir().unwrap();
        let report = measure(&parse_corpus(BUNDLED_CORPUS), ws.path());
        assert!(
            report.commands >= 50,
            "corpus too small: {}",
            report.commands
        );
        assert!(report.interrupt_jail_scoped <= report.interrupt_redirects_only);
        assert!(report.interrupt_jail_scoped < report.interrupt_redirects_only);
        for (message, counts) in &report.warnings {
            assert!(
                counts.jail_scoped <= counts.jail_redirects_only,
                "{message}"
            );
        }
        // Unanalysable commands still interrupt.
        let eval = report
            .warnings
            .iter()
            .find(|(message, _)| message.contains("eval"))
            .expect("the corpus has an eval");
        assert_eq!(eval.1.jail_scoped, eval.1.fires);
        assert!(report.render().contains("| Warning |"));
    }

    #[test]
    fn corpus_lines_parse_with_escaped_newlines() {
        let commands = parse_corpus("# comment\n\nls\ncat > f <<'EOF'\\nx\\nEOF\n");
        assert_eq!(
            commands,
            vec!["ls".to_string(), "cat > f <<'EOF'\nx\nEOF".to_string()]
        );
    }
}
