//! Shell dialects and the analysis dispatch (ADR 11 Decision 4).
//!
//! The bash tool runs bash on macOS and Linux and PowerShell on Windows.
//! Every gate analysis takes the dialect explicitly — it is decided by the
//! platform's shell resolver and never inferred from command text
//! (INV-PS-1) — and dispatches to the analyzer of that dialect:
//! [`bash_security`] or [`powershell_security`]. Both analyzers are always
//! compiled in, so a dialect can never be selected without its analyzer
//! (INV-PS-2, PS-8).

use std::path::{Path, PathBuf};

use crate::bash_security::{self, AbsorbScope, CommandClassification};
use crate::path_policy::WriteBlock;
use crate::{grant_keys, net_policy, powershell_security};

/// Which PowerShell: aliases and syntax differ between them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PsEdition {
    /// Windows PowerShell 5.1 (`powershell.exe`): `curl` / `wget` are
    /// `Invoke-WebRequest`, `sc` / `ac` are `Set-Content` / `Add-Content`,
    /// and there are no `&&` / `||` pipeline chains.
    Desktop,
    /// PowerShell 7+ (`pwsh`): `curl`, `wget`, `sc` are native programs.
    Core,
}

/// The language the bash tool's `command` is written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ShellDialect {
    #[default]
    Bash,
    /// zsh (`zsh -f`): the bash analyzer, plus zsh-only constructs the
    /// analysis does not model, which are never silent
    /// ([`bash_security::zsh_warnings`]).
    Zsh,
    PowerShell(PsEdition),
}

impl ShellDialect {
    pub fn is_powershell(self) -> bool {
        matches!(self, ShellDialect::PowerShell(_))
    }
}

/// Security classification of `command` (memoized per dialect).
pub fn classify_command(dialect: ShellDialect, command: &str) -> CommandClassification {
    match dialect {
        ShellDialect::Bash => bash_security::classify_command(command),
        ShellDialect::Zsh => bash_security::classify_zsh_command(command),
        ShellDialect::PowerShell(edition) => {
            powershell_security::classify_command(command, edition)
        }
    }
}

/// The blocklist check of every write target (see
/// [`bash_security::check_write_targets`]).
pub fn check_write_targets(
    dialect: ShellDialect,
    command: &str,
    cwds: &[PathBuf],
) -> Result<(), String> {
    match dialect {
        ShellDialect::Bash | ShellDialect::Zsh => bash_security::check_write_targets(command, cwds),
        ShellDialect::PowerShell(edition) => {
            powershell_security::check_write_targets(command, edition, cwds)
        }
    }
}

/// The first write target that hits a write ask-tier group.
pub fn write_ask_target(
    dialect: ShellDialect,
    command: &str,
    cwd: Option<&str>,
) -> Option<WriteBlock> {
    match dialect {
        ShellDialect::Bash | ShellDialect::Zsh => bash_security::write_ask_target(command, cwd),
        ShellDialect::PowerShell(edition) => {
            powershell_security::write_ask_target(command, edition, cwd)
        }
    }
}

/// Operands of the command's deletions, as spelled.
pub fn extract_deletion_targets(dialect: ShellDialect, command: &str) -> Vec<String> {
    match dialect {
        ShellDialect::Bash | ShellDialect::Zsh => bash_security::extract_deletion_targets(command),
        ShellDialect::PowerShell(edition) => {
            powershell_security::extract_deletion_targets(command, edition)
        }
    }
}

/// The first existing path outside the workspace a deletion would remove.
pub fn outside_deletion_target(
    dialect: ShellDialect,
    command: &str,
    workspace: Option<&Path>,
    cwd: Option<&str>,
    extra_roots: &[PathBuf],
) -> Option<PathBuf> {
    match dialect {
        ShellDialect::Bash | ShellDialect::Zsh => {
            bash_security::outside_deletion_target(command, workspace, cwd, extra_roots)
        }
        ShellDialect::PowerShell(edition) => powershell_security::outside_deletion_target(
            command,
            edition,
            workspace,
            cwd,
            extra_roots,
        ),
    }
}

/// Write targets that land outside the workspace and extra roots.
pub fn outside_write_targets(
    dialect: ShellDialect,
    command: &str,
    workspace: Option<&Path>,
    cwd: Option<&str>,
    extra_roots: &[PathBuf],
) -> Vec<PathBuf> {
    match dialect {
        ShellDialect::Bash | ShellDialect::Zsh => {
            bash_security::outside_write_targets(command, workspace, cwd, extra_roots)
        }
        ShellDialect::PowerShell(edition) => powershell_security::outside_write_targets(
            command,
            edition,
            workspace,
            cwd,
            extra_roots,
        ),
    }
}

/// Whether the command may change its working directory.
pub fn changes_directory(dialect: ShellDialect, command: &str) -> bool {
    match dialect {
        ShellDialect::Bash | ShellDialect::Zsh => bash_security::changes_directory(command),
        ShellDialect::PowerShell(edition) => {
            powershell_security::changes_directory(command, edition)
        }
    }
}

/// The classifier warning that still applies under `scope` (ADR 09 §1
/// absorption, the same rules for both dialects).
pub fn effective_warning(
    dialect: ShellDialect,
    command: &str,
    classification: &CommandClassification,
    scope: &AbsorbScope,
) -> Option<String> {
    match dialect {
        ShellDialect::Bash | ShellDialect::Zsh => {
            bash_security::effective_warning(command, classification, scope)
        }
        ShellDialect::PowerShell(edition) => {
            powershell_security::effective_warning(command, edition, classification, scope)
        }
    }
}

/// Network clients in the command that contact a non-loopback host.
pub fn detect_egress(dialect: ShellDialect, command: &str) -> Option<String> {
    match dialect {
        ShellDialect::Bash | ShellDialect::Zsh => net_policy::detect_egress(command),
        ShellDialect::PowerShell(edition) => powershell_security::detect_egress(command, edition),
    }
}

/// The words of every command segment, for matching saved rules (see
/// [`crate::cli_rules`]); `None` when the command cannot be read as plain
/// words.
pub fn segment_words(dialect: ShellDialect, command: &str) -> Option<Vec<Vec<String>>> {
    match dialect {
        ShellDialect::Bash | ShellDialect::Zsh => crate::cli_rules::bash_segment_words(command),
        ShellDialect::PowerShell(edition) => powershell_security::segment_words(command, edition),
    }
}

/// Grant keys of the command (without the `bash:` prefix); `None` when it
/// cannot be keyed.
pub fn grant_keys(dialect: ShellDialect, command: &str) -> Option<Vec<String>> {
    match dialect {
        ShellDialect::Bash | ShellDialect::Zsh => grant_keys::bash_grant_keys(command),
        ShellDialect::PowerShell(edition) => powershell_security::grant_keys(command, edition),
    }
}
