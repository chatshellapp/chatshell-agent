//! Sandbox wiring for the bash tool: per-conversation sandbox settings,
//! the escalation hook the host implements, and denial detection.
//!
//! When a sandboxed command fails in a way that looks like the sandbox
//! blocked it, the tool asks the host's [`SandboxEscalator`] (the desktop
//! shows an approval card) whether to retry once outside the sandbox,
//! allow network for the rest of the session, or deny. The outcome is
//! annotated on the tool result, so the transcript records every approved
//! escape and the model sees why a denied command failed.

use crate::path_policy::{Platform, ReadClassifier};
use crate::sandbox::SandboxBackend;
use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

/// What the sandbox appears to have blocked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscalationKind {
    /// A filesystem operation outside the writable roots or on a
    /// protected path (including reads of `path_policy`-denied files).
    Filesystem,
    /// A non-loopback network connection.
    Network,
    /// Stored credentials (the keychain, a credential helper) that the
    /// sandbox keeps out of reach, e.g. `git push` over HTTPS.
    Credentials,
    /// A program that cannot initialize inside the sandbox at all (MSYS2
    /// and Cygwin runtimes under MXC, microsoft/mxc#1061): only running it
    /// outside the sandbox helps.
    Startup,
}

/// One escalation question for the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EscalationRequest {
    pub command: String,
    pub kind: EscalationKind,
    /// The output line that triggered the request.
    pub detail: String,
}

/// The host's answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EscalationDecision {
    /// Run this command once more, outside the sandbox.
    RetryUnsandboxed,
    /// Restart the session with network access for the rest of it, then
    /// run the command again.
    AllowNetworkSession,
    /// Run this command once more inside the sandbox with network (the
    /// user saved a network rule for it); before a run, run it so.
    RetryWithNetwork,
    /// Keep the sandboxed result.
    Deny,
    /// Keep the sandboxed result; the host reported the denial to the
    /// user without asking (auto mode), who can still run the command
    /// outside the sandbox once.
    Reported,
}

/// A per-execution change to the jail, authorized by an auto-mode allow
/// or a run-anyway tap. Never a grant: exactly one execution of the
/// command consumes it, and the session returns to its normal profile
/// right after.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExecutionDelta {
    /// Allow non-loopback network for this execution.
    pub network: bool,
    /// Extra writable roots for this execution (existing directories).
    pub writable_roots: Vec<PathBuf>,
    /// Run this execution outside the sandbox (run-anyway on a sandbox
    /// denial; FR-18's retry-outside-the-sandbox-once).
    pub unsandboxed: bool,
}

impl ExecutionDelta {
    pub fn is_empty(&self) -> bool {
        !self.network && self.writable_roots.is_empty() && !self.unsandboxed
    }

    /// Human-readable summary (result notes, the decision log).
    pub fn describe(&self) -> String {
        if self.unsandboxed {
            return "outside the sandbox".to_string();
        }
        let mut parts = Vec::new();
        if self.network {
            parts.push("network access".to_string());
        }
        if !self.writable_roots.is_empty() {
            let roots: Vec<String> = self
                .writable_roots
                .iter()
                .map(|root| root.display().to_string())
                .collect();
            parts.push(format!("write access to {}", roots.join(", ")));
        }
        parts.join(" and ")
    }
}

/// The bash call a delta belongs to: the exact command text and its
/// working directory (the same command elsewhere is a different action).
type DeltaKey = (String, Option<String>);

/// Pending per-execution deltas, keyed by the exact command text and
/// working directory. Shared by the permission gate (which authorizes)
/// and the bash tool (which consumes); the model has no way to add
/// entries.
#[derive(Debug, Clone, Default)]
pub struct ExecutionDeltas {
    entries: Arc<Mutex<Vec<(DeltaKey, ExecutionDelta)>>>,
}

impl ExecutionDeltas {
    /// Authorize `delta` for the next execution of `command` in `workdir`.
    pub fn authorize(&self, command: &str, workdir: Option<&str>, delta: ExecutionDelta) {
        if delta.is_empty() {
            return;
        }
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(((command.to_string(), workdir.map(str::to_string)), delta));
    }

    /// Consume the delta authorized for `command` in `workdir`, if any.
    pub fn take(&self, command: &str, workdir: Option<&str>) -> Option<ExecutionDelta> {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        let index = entries
            .iter()
            .position(|((key, dir), _)| key == command && dir.as_deref() == workdir)?;
        Some(entries.remove(index).1)
    }

    /// Drop every pending delta (turn ended).
    pub fn clear(&self) {
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub fn len(&self) -> usize {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Host hook answering escalation requests (an approval prompt on
/// desktop). Unanswered or cancelled requests must resolve to `Deny`.
pub trait SandboxEscalator: Send + Sync {
    fn escalate<'a>(
        &'a self,
        request: EscalationRequest,
    ) -> Pin<Box<dyn Future<Output = EscalationDecision> + Send + 'a>>;
}

/// Per-conversation sandbox settings for the bash tool.
#[derive(Clone)]
pub struct BashSandbox {
    /// Sandbox launcher; `None` when this machine has none (the tool then
    /// runs unconfined and says so in the result; the gate has already
    /// prompted for the command in every mode that enables the sandbox).
    pub backend: Option<SandboxBackend>,
    /// Writable scratch directory for this conversation (also `TMPDIR`).
    pub scratch_dir: PathBuf,
    /// "Allow network this session" flag, shared with the host so it can
    /// reset it on mode switch and conversation deletion.
    pub network_allowed: Arc<AtomicBool>,
    /// Escalation hook; `None` means sandbox denials are reported only.
    pub escalator: Option<Arc<dyn SandboxEscalator>>,
    /// Per-execution deltas authorized by the permission gate.
    pub deltas: ExecutionDeltas,
    /// Whether the persistent shell has left its launch directory (from
    /// the directory the shell reports after each command). Written by the
    /// tool, read by the permission gate: relative write targets are only
    /// placed against a provable directory.
    pub cwd_drifted: Arc<AtomicBool>,
}

impl std::fmt::Debug for BashSandbox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BashSandbox")
            .field("backend", &self.backend)
            .field("scratch_dir", &self.scratch_dir)
            .field("network_allowed", &self.network_allowed)
            .field("escalator", &self.escalator.is_some())
            .field("deltas", &self.deltas.len())
            .field("cwd_drifted", &self.cwd_drifted)
            .finish()
    }
}

/// Output fragments typical of a blocked network connection.
const NETWORK_MARKERS: &[&str] = &[
    "could not resolve host",
    "could not resolve",
    "nodename nor servname provided",
    "temporary failure in name resolution",
    "name or service not known",
    "network is unreachable",
    "failed to connect to",
    "couldn't connect to server",
    "getaddrinfo enotfound",
    "eai_again",
    "no route to host",
    // Go clients (`dial tcp: lookup api.example.com: no such host`) and
    // the AWS CLI.
    "no such host",
    "dial tcp",
    "could not connect to the endpoint url",
    // Windows (WinSock and .NET spellings).
    "no such host is known",
    "the remote name could not be resolved",
    "unable to connect to the remote server",
    "a socket in a way forbidden by its access permissions",
];

/// Output fragments typical of a blocked filesystem operation (Seatbelt
/// returns EPERM; bubblewrap's read-only binds return EROFS).
const FILESYSTEM_MARKERS: &[&str] = &[
    "operation not permitted",
    "read-only file system",
    "sandbox-exec",
    "deny(1)",
    // Windows: a PSEC refusal surfaces as an ordinary access denial.
    "unauthorizedaccessexception",
    "access is denied",
];

/// bubblewrap's read masks fail with EACCES. Ordinary permission errors
/// say the same, so this marker counts only on a line that names a path
/// the read policy blocks.
const MASK_MARKER: &str = "permission denied";

/// Output fragments of a credential lookup that failed because the
/// keychain or credential helper is out of reach (git falls back to an
/// interactive prompt, which a non-interactive session cannot answer).
const CREDENTIAL_MARKERS: &[&str] = &["could not read username for", "could not read password for"];

/// macOS's own errors for a keychain lookup the sandbox refused (the
/// keychain opens only with network): `security` cannot set up the
/// search, and the Security framework refuses the interaction.
const KEYCHAIN_MARKERS: &[&str] = &[
    "one or more parameters passed to a function were not valid",
    "errsecinteractionnotallowed",
    "user interaction is not allowed",
];

/// Words a CLI tool uses for its stored login. Tools word a failure
/// their own way ("token is invalid", "not logged in"), so no tool is
/// named.
const LOGIN_WORDS: &[&str] = &[
    "token",
    "keychain",
    "keyring",
    "credential",
    "login",
    "logged in",
    "authenticat",
];

/// Words that make a login line a failure. A login word alone is not
/// enough: a config dump (`oauth_token: …`) or a tool's own progress
/// line ("sent the token") mentions one without anything failing.
const FAILURE_WORDS: &[&str] = &[
    "invalid",
    "not found",
    "no credential",
    "failed",
    "error",
    "unable",
    "could not",
    "cannot",
    "can't",
    "denied",
    "missing",
    "expired",
    "required",
    "unauthorized",
    "not logged in",
    "not authenticated",
];

/// The first line of a failed command's output where a Windows
/// credential lookup was refused: PSEC keeps the Credential Manager
/// closed, and the refusal reads like any access denial ("Windows
/// Credential Manager: Access is denied. (os error 5)"), so it counts
/// only next to a login word. A refused path ("Access to the path ... is
/// denied") stays a filesystem denial.
fn credential_store_refused(output: &str) -> Option<&str> {
    output.lines().find(|line| {
        let lower = line.to_ascii_lowercase();
        lower.contains("access is denied")
            && !lower.contains(ACCESS_TO_PATH_MARKER)
            && LOGIN_WORDS.iter().any(|word| lower.contains(word))
    })
}

/// The first line of a failed command's output that points at the closed
/// keychain: one of macOS's errors, or a login word next to a failure
/// word.
fn keychain_closed(output: &str) -> Option<&str> {
    output.lines().find(|line| {
        let lower = line.to_ascii_lowercase();
        let has = |words: &[&str]| words.iter().any(|word| lower.contains(word));
        has(KEYCHAIN_MARKERS) || (has(LOGIN_WORDS) && has(FAILURE_WORDS))
    })
}

/// Classify a failed sandboxed command's output. Network markers win
/// when network is still blocked; then, on Windows, a refused credential
/// store; then filesystem markers (including a permission error on a
/// policy-blocked path); then credential markers, and on macOS, while
/// network is blocked, signs of the closed keychain.
pub fn detect_denial(output: &str, network_allowed: bool) -> Option<(EscalationKind, String)> {
    let detail = |line: &str| line.trim().chars().take(240).collect::<String>();
    let find = |markers: &[&str]| {
        output.lines().find_map(|line| {
            let lower = line.to_ascii_lowercase();
            markers
                .iter()
                .any(|marker| lower.contains(marker))
                .then(|| detail(line))
        })
    };
    if !network_allowed && let Some(line) = find(NETWORK_MARKERS) {
        return Some((EscalationKind::Network, line));
    }
    if cfg!(windows)
        && let Some(line) = credential_store_refused(output)
    {
        return Some((EscalationKind::Credentials, detail(line)));
    }
    if let Some(line) = find(FILESYSTEM_MARKERS) {
        return Some((EscalationKind::Filesystem, line));
    }
    if let Some(line) = output.lines().find(|line| {
        let lower = line.to_ascii_lowercase();
        lower.contains(ACCESS_TO_PATH_MARKER) && lower.contains("denied")
    }) {
        return Some((EscalationKind::Filesystem, detail(line)));
    }
    let policy = ReadClassifier::jail();
    if let Some(line) = output.lines().find(|line| {
        line.to_ascii_lowercase().contains(MASK_MARKER) && names_blocked_path(line, &policy)
    }) {
        return Some((EscalationKind::Filesystem, detail(line)));
    }
    if let Some(line) = find(CREDENTIAL_MARKERS) {
        return Some((EscalationKind::Credentials, line));
    }
    if network_allowed || !cfg!(target_os = "macos") {
        return None;
    }
    keychain_closed(output).map(|line| (EscalationKind::Credentials, detail(line)))
}

/// `STATUS_DLL_INIT_FAILED` and `STATUS_ACCESS_DENIED` as process exit
/// codes: how an MSYS2 runtime dies inside the MXC container.
const STARTUP_EXIT_CODES: &[u32] = &[0xC000_0142, 0xC000_0022];

/// The MSYS2 runtime's own report of the same failure.
const STARTUP_MARKER: &str = "ntcreatedirectoryobject(\\basenamedobjects\\msys-";

/// A program that could not initialize inside the sandbox (PS-7): its
/// exit status or its stderr carries the MSYS2-under-MXC signature. Such
/// a failure escalates as [`EscalationKind::Startup`], whose card offers
/// only the one retry outside the sandbox.
pub fn detect_startup_failure(
    exit_code: Option<i32>,
    output: &str,
) -> Option<(EscalationKind, String)> {
    let by_code = exit_code.is_some_and(|code| STARTUP_EXIT_CODES.contains(&(code as u32)));
    let line = output
        .lines()
        .find(|line| line.to_ascii_lowercase().contains(STARTUP_MARKER))
        .map(|line| line.trim().chars().take(240).collect::<String>());
    match (line, by_code) {
        (Some(line), _) => Some((EscalationKind::Startup, line)),
        (None, true) => Some((
            EscalationKind::Startup,
            format!(
                "A program could not start inside the sandbox (exit code 0x{:08X})",
                exit_code.unwrap_or_default() as u32
            ),
        )),
        (None, false) => None,
    }
}

/// Whether access-denied markers name a path: Windows reports them for a
/// specific path (`Access to the path 'C:\x' is denied.`).
const ACCESS_TO_PATH_MARKER: &str = "access to the path";

/// The `errno` behind "Operation not permitted" on Linux and macOS.
const EPERM: i32 = 1;

const EPERM_MARKER: &str = "operation not permitted";

/// A filesystem "denial" that the host itself would meet: every
/// filesystem marker in `output` is an EPERM line naming an existing path
/// that this (unsandboxed) process is refused too. Returns the first such
/// path.
///
/// On macOS, privacy controls (TCC: Desktop, Documents, Downloads, Full
/// Disk Access locations) and SIP refuse the whole app with the same
/// EPERM a Seatbelt denial produces. Running such a command outside the
/// sandbox fails the same way, so offering that (or reporting a jail
/// denial) would be wrong. The probe is read-only: `stat`, then listing a
/// directory or opening a regular file for reading; other file types are
/// never probed. Relative paths resolve against `base`, the directory the
/// command ran in; a path that cannot be found or placed keeps the
/// denial, so a real sandbox denial is never hidden.
pub fn host_refusal(output: &str, base: &std::path::Path) -> Option<PathBuf> {
    host_refusal_with(output, base, host_refused)
}

fn host_refusal_with(
    output: &str,
    base: &std::path::Path,
    refused: impl Fn(&std::path::Path) -> bool,
) -> Option<PathBuf> {
    let mut first = None;
    for line in output.lines() {
        let lower = line.to_ascii_lowercase();
        let marked =
            FILESYSTEM_MARKERS.iter().any(|m| lower.contains(m)) || lower.contains(MASK_MARKER);
        if !marked {
            continue;
        }
        let path = eperm_path(line, &lower)?;
        let path = if path.is_absolute() {
            path
        } else {
            base.join(path)
        };
        if !refused(&path) {
            return None;
        }
        first.get_or_insert(path);
    }
    first
}

/// The path of a `prog: PATH: Operation not permitted` line (also
/// `bash: line 1: PATH: ...` and GNU's `... '/PATH': ...`), `~` expanded.
fn eperm_path(line: &str, lower: &str) -> Option<PathBuf> {
    // ASCII lowercasing keeps byte offsets, so `lower` indexes `line`.
    let at = lower.find(EPERM_MARKER)?;
    let before = line[..at].trim_end().strip_suffix(':')?;
    let segment = before.rsplit(": ").next()?.trim();
    let quoted = segment
        .find(['\'', '`', '‘'])
        .zip(segment.rfind(['\'', '’']))
        .filter(|(open, close)| close > open)
        .map(|(open, close)| {
            let open = open + segment[open..].chars().next().map_or(1, char::len_utf8);
            &segment[open..close]
        });
    let text = quoted.unwrap_or(segment);
    if text.is_empty() {
        return None;
    }
    if text == "~" || text.starts_with("~/") {
        return Some(dirs::home_dir()?.join(text.trim_start_matches('~').trim_start_matches('/')));
    }
    Some(PathBuf::from(text))
}

/// Whether this process is refused read access to `path` with EPERM.
fn host_refused(path: &std::path::Path) -> bool {
    let eperm =
        |result: std::io::Result<()>| matches!(result, Err(e) if e.raw_os_error() == Some(EPERM));
    match std::fs::metadata(path) {
        Err(e) => e.raw_os_error() == Some(EPERM),
        Ok(meta) if meta.is_dir() => eperm(std::fs::read_dir(path).map(drop)),
        Ok(meta) if meta.is_file() => eperm(std::fs::File::open(path).map(drop)),
        Ok(_) => false,
    }
}

/// Result annotation: the operating system, not the sandbox, refused
/// access to `path`.
pub fn note_host_refused(path: &std::path::Path) -> String {
    format!(
        "[not the sandbox: the operating system refused access to {} for this app as well \
         (on macOS, privacy settings such as Files and Folders or Full Disk Access). Running \
         outside the sandbox would fail the same way; tell the user, who can grant access in \
         System Settings > Privacy & Security.]",
        path.display()
    )
}

/// Whether an error line names a path the read policy blocks
/// (`cat: /home/u/.zshrc: Permission denied`,
/// `ls: cannot open directory '/home/u/.ssh': Permission denied`).
fn names_blocked_path(line: &str, policy: &ReadClassifier) -> bool {
    line.split_whitespace()
        .map(|token| {
            token.trim_matches(|c: char| matches!(c, '\'' | '"' | ':' | ',' | '`' | '‘' | '’'))
        })
        .filter(|token| {
            token.contains('/')
                || token.starts_with('.')
                || (Platform::Windows.current() && token.contains('\\'))
        })
        .any(|token| {
            policy
                .classify_lexical(std::path::Path::new(token))
                .is_some()
        })
}

/// Result annotation: the user approved one run outside the sandbox.
pub const NOTE_RETRIED_UNSANDBOXED: &str = "[sandbox escalation: the OS sandbox blocked this command; \
the user approved running it once outside the sandbox. Result below is from that run.]";

/// Result annotation: one approved run outside the sandbox. The user
/// (run-anyway on a denial) or the reviewer (a declared
/// `sandbox: "outside"`) may have approved it, so the note names neither.
pub const NOTE_RAN_ONCE_OUTSIDE: &str = "[auto mode: this command was approved to run once \
outside the sandbox. Result below is from that run.]";

/// Result annotation: the command ran with a per-execution delta.
pub fn note_delta(delta: &ExecutionDelta) -> String {
    format!(
        "[auto mode: this command ran with {} for this one execution, in a separate shell that \
         started from the session's directory and exported variables and handed its changes \
         back.]",
        delta.describe()
    )
}

/// Result annotation: auto mode reported a sandbox denial to the user.
pub fn note_reported(kind: EscalationKind) -> String {
    format!(
        "[sandbox: the OS sandbox blocked {}. Auto mode reported this to the user, who can run \
         the command outside the sandbox once. If the command needs this access, {}; the \
         reviewer decides. Do not work around the sandbox in any other way.]",
        blocked_what(kind),
        rerun_hint(kind)
    )
}

/// How the model asks for the access a denial of `kind` names (the
/// declared-request parameters, [`crate::shell_request`]).
fn rerun_hint(kind: EscalationKind) -> &'static str {
    const NETWORK: &str = "rerun it with `network: true` and a one-sentence justification";
    const OUTSIDE: &str = "rerun it with `sandbox: \"outside\"` and a one-sentence justification";
    match kind {
        EscalationKind::Network => NETWORK,
        // Windows keeps the Credential Manager closed in the sandbox
        // whatever the network; the macOS keychain opens with network,
        // and credential helpers that need it also talk to their service.
        EscalationKind::Credentials if cfg!(windows) => OUTSIDE,
        EscalationKind::Credentials => NETWORK,
        EscalationKind::Filesystem | EscalationKind::Startup => OUTSIDE,
    }
}

fn blocked_what(kind: EscalationKind) -> &'static str {
    match kind {
        EscalationKind::Network => "network access",
        EscalationKind::Filesystem => {
            "a filesystem operation (a write outside the workspace, or a protected path)"
        }
        EscalationKind::Credentials if cfg!(windows) => {
            "access to stored credentials (Windows Credential Manager or a credential helper)"
        }
        EscalationKind::Credentials => {
            "access to stored credentials (keychain or credential helper)"
        }
        EscalationKind::Startup => {
            "a program that cannot start inside the sandbox (MSYS2 or Cygwin runtimes such as \
             Git's sh.exe or ssh.exe)"
        }
    }
}

/// Result annotation: the user allowed network for the session.
pub const NOTE_NETWORK_ALLOWED: &str = "[sandbox escalation: the user allowed network access for \
the rest of this session. The shell was restarted, so earlier cd/export state is gone.]";

/// Result annotation: the user allowed network for the session; the
/// restarted shell kept its directory and exports.
pub const NOTE_NETWORK_ALLOWED_KEPT: &str = "[sandbox escalation: the user allowed network access \
for the rest of this session. The shell was restarted with its directory and exported variables \
carried over.]";

/// Result annotation: the user saved a network rule; the command ran once
/// more with network.
pub const NOTE_NETWORK_RULE_SAVED: &str = "[sandbox escalation: the user saved a rule allowing \
network for this command; it ran again with network. Result below is from that run.]";

/// Result annotation: the sandbox blocked the command and nobody approved
/// an escape.
pub fn note_denied(kind: EscalationKind, answered: bool) -> String {
    let what = blocked_what(kind);
    if answered {
        format!(
            "[sandbox: the OS sandbox blocked {what}, and the user declined to run it outside the \
             sandbox. Do not retry the same command; ask the user how to proceed.]"
        )
    } else {
        format!(
            "[sandbox: the OS sandbox blocked {what}. If the command needs this access, {}.]",
            rerun_hint(kind)
        )
    }
}

/// Result annotation: no sandbox backend exists on this machine.
pub const NOTE_SANDBOX_UNAVAILABLE: &str = "[sandbox unavailable on this system: the command ran \
without OS confinement after the user approved it.]";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eperm_lines_name_their_path() {
        let path = |line: &str| eperm_path(line, &line.to_ascii_lowercase());
        assert_eq!(
            path("ls: /Users/x/Desktop/: Operation not permitted"),
            Some(PathBuf::from("/Users/x/Desktop/"))
        );
        assert_eq!(
            path("bash: line 1: /Users/x/f.txt: Operation not permitted"),
            Some(PathBuf::from("/Users/x/f.txt"))
        );
        assert_eq!(
            path("ls: cannot open directory '/Users/x/Desktop': Operation not permitted"),
            Some(PathBuf::from("/Users/x/Desktop"))
        );
        assert_eq!(
            path("touch: notes.txt: Operation not permitted"),
            Some(PathBuf::from("notes.txt"))
        );
        assert_eq!(
            path("cat: ~/Desktop/a: Operation not permitted"),
            Some(dirs::home_dir().unwrap().join("Desktop/a"))
        );
        // No path before the marker, or not an EPERM line at all.
        assert_eq!(path("Operation not permitted"), None);
        assert_eq!(path("cp: /x: Read-only file system"), None);
    }

    #[test]
    fn only_a_refusal_the_host_shares_is_not_a_sandbox_denial() {
        let base = std::path::Path::new("/work");
        let host_refuses_desktop = |p: &std::path::Path| p.starts_with("/Users/x/Desktop");
        let refusal = |out: &str| host_refusal_with(out, base, host_refuses_desktop);
        assert_eq!(
            refusal("ls: /Users/x/Desktop/: Operation not permitted\n---\nok"),
            Some(PathBuf::from("/Users/x/Desktop/"))
        );
        // The host is not refused: the sandbox was (escalate as before).
        assert_eq!(
            refusal("touch: /Users/x/outside.txt: Operation not permitted"),
            None
        );
        // Relative paths are placed in the command's directory.
        assert_eq!(
            host_refusal_with("touch: f: Operation not permitted", base, |p| {
                p == std::path::Path::new("/work/f")
            }),
            Some(PathBuf::from("/work/f"))
        );
        // One real denial among host refusals keeps the denial.
        assert_eq!(
            refusal(
                "ls: /Users/x/Desktop/: Operation not permitted\n\
                 cp: /Users/x/outside.txt: Operation not permitted"
            ),
            None
        );
        // Markers without an EPERM path keep the denial.
        assert_eq!(
            refusal("cp: /Users/x/Desktop/a: Read-only file system"),
            None
        );
        assert_eq!(refusal("sandbox-exec: deny(1) file-write-create /x"), None);
        // No filesystem marker at all: nothing to say.
        assert_eq!(refusal("plain failure"), None);
    }

    #[test]
    fn the_host_probe_reports_only_eperm() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("f");
        std::fs::write(&file, "x").unwrap();
        assert!(!host_refused(dir.path()));
        assert!(!host_refused(&file));
        assert!(!host_refused(&dir.path().join("missing")));
        // Where this process is itself refused (macOS privacy controls on
        // ~/Desktop for an app without Files and Folders access), the probe
        // says so.
        let desktop = dirs::home_dir().unwrap().join("Desktop");
        if std::fs::read_dir(&desktop).is_err_and(|e| e.raw_os_error() == Some(EPERM)) {
            assert!(host_refused(&desktop));
            let out = format!("ls: {}/: Operation not permitted", desktop.display());
            assert!(host_refusal(&out, dir.path()).is_some());
        }
    }

    #[test]
    fn deltas_are_consumed_by_exactly_one_matching_execution() {
        let deltas = ExecutionDeltas::default();
        deltas.authorize("ls", None, ExecutionDelta::default());
        assert!(deltas.is_empty(), "empty deltas are not stored");
        let network = ExecutionDelta {
            network: true,
            ..ExecutionDelta::default()
        };
        deltas.authorize("curl https://example.com", None, network.clone());
        assert_eq!(deltas.take("curl https://example.org", None), None);
        assert_eq!(
            deltas.take("curl https://example.com", Some("/elsewhere")),
            None
        );
        assert_eq!(
            deltas.take("curl https://example.com", None),
            Some(network.clone())
        );
        assert_eq!(deltas.take("curl https://example.com", None), None);
        // The working directory is part of the action.
        deltas.authorize("make", Some("/a"), network.clone());
        assert_eq!(deltas.take("make", None), None);
        assert_eq!(deltas.take("make", Some("/b")), None);
        assert_eq!(deltas.take("make", Some("/a")), Some(network));
        assert_eq!(
            ExecutionDelta {
                network: true,
                writable_roots: vec![PathBuf::from("/a")],
                unsandboxed: false
            }
            .describe(),
            "network access and write access to /a"
        );
    }

    #[test]
    fn network_denial_is_detected_until_network_is_allowed() {
        let out = "curl: (6) Could not resolve host: example.com";
        assert_eq!(
            detect_denial(out, false).map(|(k, _)| k),
            Some(EscalationKind::Network)
        );
        assert_eq!(detect_denial(out, true), None);
    }

    #[test]
    fn filesystem_denial_is_detected() {
        let out = "bash: /Users/x/outside.txt: Operation not permitted";
        let (kind, detail) = detect_denial(out, false).unwrap();
        assert_eq!(kind, EscalationKind::Filesystem);
        assert!(detail.contains("outside.txt"));
        assert_eq!(
            detect_denial("touch: /x: Read-only file system", true).map(|(k, _)| k),
            Some(EscalationKind::Filesystem)
        );
    }

    #[test]
    fn permission_denied_counts_only_on_blocked_paths() {
        let home = dirs::home_dir().unwrap();
        let masked = format!(
            "cat: {}: Permission denied",
            home.join(".bash_history").display()
        );
        assert_eq!(
            detect_denial(&masked, false).map(|(k, _)| k),
            Some(EscalationKind::Filesystem)
        );
        let dir = format!(
            "ls: cannot open directory '{}': Permission denied",
            home.join(".ssh").display()
        );
        assert_eq!(
            detect_denial(&dir, false).map(|(k, _)| k),
            Some(EscalationKind::Filesystem)
        );
        // Only the jail's protected list counts: programs may read `.env`
        // and shell startup files, so a refusal there is the host's own.
        assert_eq!(
            detect_denial("cat: app/.env: Permission denied", false),
            None
        );
        let zshrc = format!("cat: {}: Permission denied", home.join(".zshrc").display());
        assert_eq!(detect_denial(&zshrc, false), None);
        assert_eq!(
            detect_denial("cat: /var/log/system.log: Permission denied", false),
            None
        );
        assert_eq!(detect_denial("./build.sh: Permission denied", false), None);
    }

    #[test]
    fn credential_failures_escalate_as_credentials() {
        let out = "fatal: could not read Username for 'https://github.com': Device not configured";
        let (kind, detail) = detect_denial(out, true).unwrap();
        assert_eq!(kind, EscalationKind::Credentials);
        assert!(detail.contains("github.com"));
        assert!(note_denied(kind, true).contains("stored credentials"));
    }

    /// Without network the keychain is closed (macOS). macOS's errors and
    /// a tool's own words for a missing login both point at it; other
    /// failures do not.
    #[test]
    fn closed_keychain_signs_name_no_tool() {
        for out in [
            "  - The token in default is invalid.",
            "ERROR: Please run 'az login' to setup account. No credentials found.",
            "[ERROR] You are not logged in.",
            "Error: authentication required",
            "Error saving credentials: error storing credentials in keyring",
            "security: SecKeychainSearchCopyNext: One or more parameters passed to a function \
             were not valid.",
        ] {
            assert!(keychain_closed(out).is_some(), "{out}");
        }
        // Mentions of a login with nothing failing, and failures with no
        // login in them.
        for out in [
            "    oauth_token: sbp_FAKE_b75dbf9ad7b21fe0ce39b6bf0e701132",
            "sbprobe: sent the token from file; echoed back by the server: yes",
            "Logged in as probe-user (token from file).",
            "grep: no match",
            "test failed: expected 3, got 4",
            "make: *** [all] Error 2",
        ] {
            assert!(keychain_closed(out).is_none(), "{out}");
        }
    }

    /// PSEC refuses the Credential Manager with a bare access denial; next
    /// to a login word it is a credentials denial, a refused path is not.
    #[test]
    fn a_refused_windows_credential_store_is_recognized() {
        let out = "You are not logged in: no token found.\n  - Windows Credential Manager: \
                   Access is denied. (os error 5)\nRun `sbprobe login` first.";
        assert!(
            credential_store_refused(out).is_some_and(|line| line.contains("Credential Manager"))
        );
        for out in [
            "Set-Content : Access to the path 'C:\\Users\\me\\token.txt' is denied.",
            "Access is denied.",
            "Logged in as probe-user (token from file).",
        ] {
            assert!(credential_store_refused(out).is_none(), "{out}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_refused_credential_store_escalates_as_credentials_on_windows() {
        let out = "  - Windows Credential Manager: Access is denied. (os error 5)";
        for network in [false, true] {
            let (kind, detail) = detect_denial(out, network).unwrap();
            assert_eq!(kind, EscalationKind::Credentials);
            assert!(detail.contains("Credential Manager"), "{detail}");
        }
        let note = note_reported(EscalationKind::Credentials);
        assert!(note.contains("Windows Credential Manager"), "{note}");
        assert!(note.contains("`sandbox: \"outside\"`"), "{note}");
        // A plain access denial stays a filesystem denial.
        let (kind, _) = detect_denial("Access is denied.", false).unwrap();
        assert_eq!(kind, EscalationKind::Filesystem);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn a_closed_keychain_escalates_as_credentials_without_network() {
        let gh = "github.com\n  X Failed to log in to github.com account octo (default)\n  \
                  - The token in default is invalid.";
        let (kind, detail) = detect_denial(gh, false).unwrap();
        assert_eq!(kind, EscalationKind::Credentials);
        assert!(detail.contains("token in default is invalid"), "{detail}");
        assert!(note_reported(kind).contains("`network: true`"));
        // With network the keychain answers: the same words are the host's.
        assert_eq!(detect_denial(gh, true), None);
        assert_eq!(detect_denial("grep: no match", false), None);
    }

    #[test]
    fn msys_startup_failures_are_detected_by_code_or_message() {
        let code = 0xC000_0142_u32 as i32;
        assert_eq!(
            detect_startup_failure(Some(code), "").map(|(kind, _)| kind),
            Some(EscalationKind::Startup)
        );
        let line =
            "0 [main] sh 1 NtCreateDirectoryObject(\\BaseNamedObjects\\msys-2.0S5-abc): 0xC0000022";
        assert_eq!(
            detect_startup_failure(Some(1), line).map(|(kind, _)| kind),
            Some(EscalationKind::Startup)
        );
        assert_eq!(detect_startup_failure(Some(1), "error: not found"), None);
        assert_eq!(detect_startup_failure(None, ""), None);
    }

    #[test]
    fn windows_denial_spellings_are_detected() {
        assert_eq!(
            detect_denial(
                "Set-Content: Access to the path 'C:\\x\\a.txt' is denied.",
                false
            )
            .map(|(kind, _)| kind),
            Some(EscalationKind::Filesystem)
        );
        assert_eq!(
            detect_denial(
                "Invoke-WebRequest: No such host is known. (example.com:443)",
                false
            )
            .map(|(kind, _)| kind),
            Some(EscalationKind::Network)
        );
    }

    #[test]
    fn ordinary_failures_are_not_denials() {
        assert_eq!(
            detect_denial("error[E0425]: cannot find value", false),
            None
        );
        assert_eq!(detect_denial("No such file or directory", false), None);
    }
}

/// End-to-end tests against the real OS sandbox: Seatbelt on macOS,
/// bubblewrap on Linux. On Linux the tests skip when bubblewrap is
/// missing unless `CHATSHELL_REQUIRE_BWRAP=1` (set in the Linux container
/// run) turns a missing backend into a failure. The tests run one at a
/// time: the private-directory registry is process-global, and under
/// bubblewrap a registered directory that disappears between policy and
/// launch fails the mount and kills the session at init.
#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod os_sandbox_integration {
    use super::*;
    use crate::sandbox::{SandboxBackend, detect_backend};
    use crate::tools::bash::{BashArgs, BashTool};
    use rig::tool::{Tool as _, ToolContext};
    use std::path::Path;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    /// Held by every test that may spawn a sandbox. A jail built while
    /// another test's registered directory exists carries a mask for it.
    static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

    struct Recorder {
        decision: EscalationDecision,
        requests: Mutex<Vec<EscalationRequest>>,
    }

    impl SandboxEscalator for Recorder {
        fn escalate<'a>(
            &'a self,
            request: EscalationRequest,
        ) -> Pin<Box<dyn Future<Output = EscalationDecision> + Send + 'a>> {
            self.requests.lock().unwrap().push(request);
            Box::pin(async move { self.decision })
        }
    }

    struct Fixture {
        _dir: tempfile::TempDir,
        root: PathBuf,
        outside: PathBuf,
        tool: BashTool,
        recorder: Arc<Recorder>,
        network: Arc<AtomicBool>,
        deltas: ExecutionDeltas,
        drifted: Arc<AtomicBool>,
        // Declared last so that it is released after the directories and
        // the session are gone: the next test must not see them half
        // deleted while they are still registered.
        _serial: tokio::sync::MutexGuard<'static, ()>,
    }

    /// The backend under test, or `None` to skip.
    fn backend() -> Option<SandboxBackend> {
        let detected = detect_backend();
        if detected.is_none() {
            assert!(
                cfg!(target_os = "linux")
                    && std::env::var("CHATSHELL_REQUIRE_BWRAP").as_deref() != Ok("1"),
                "no sandbox backend detected"
            );
            eprintln!("skipping: bubblewrap not installed");
        }
        detected
    }

    async fn fixture(decision: EscalationDecision) -> Option<Fixture> {
        fixture_in(decision, tempfile::tempdir().unwrap()).await
    }

    /// [`fixture`] with its directories under `parent`.
    async fn fixture_under(decision: EscalationDecision, parent: &Path) -> Option<Fixture> {
        fixture_in(decision, tempfile::tempdir_in(parent).unwrap()).await
    }

    async fn fixture_in(decision: EscalationDecision, dir: tempfile::TempDir) -> Option<Fixture> {
        // Taken before the policy reads the registry, held until the
        // fixture (and its session) is gone.
        let serial = SERIAL.lock().await;
        let backend = backend()?;
        let base = dir.path().canonicalize().unwrap();
        let root = base.join("work");
        std::fs::create_dir_all(&root).unwrap();
        let recorder = Arc::new(Recorder {
            decision,
            requests: Mutex::new(Vec::new()),
        });
        let network = Arc::new(AtomicBool::new(false));
        let deltas = ExecutionDeltas::default();
        let drifted = Arc::new(AtomicBool::new(false));
        // `CHATSHELL_TEST_SHELL=zsh` runs the whole suite in zsh (CX-25).
        let shell = match std::env::var("CHATSHELL_TEST_SHELL").as_deref() {
            Ok("zsh") => crate::shell_resolver::ShellProfile::Zsh,
            _ => crate::shell_resolver::ShellProfile::Bash,
        };
        let tool = BashTool::with_working_directory(root.display().to_string())
            .with_env_passthrough(Vec::new())
            .with_shell(shell)
            .with_sandbox(BashSandbox {
                backend: Some(backend),
                scratch_dir: base.join("scratch"),
                network_allowed: network.clone(),
                escalator: Some(recorder.clone()),
                deltas: deltas.clone(),
                cwd_drifted: drifted.clone(),
            });
        Some(Fixture {
            _serial: serial,
            drifted,
            outside: base.join("outside.txt"),
            _dir: dir,
            root,
            tool,
            recorder,
            network,
            deltas,
        })
    }

    /// zsh runs jailed like bash: confined writes, kept state, blocked
    /// network (the suite runs fully in zsh with `CHATSHELL_TEST_SHELL=zsh`).
    #[tokio::test]
    async fn zsh_sessions_run_in_the_jail() {
        if !std::path::Path::new("/bin/zsh").exists()
            && !std::path::Path::new("/usr/bin/zsh").exists()
        {
            eprintln!("skipping: zsh not installed");
            return;
        }
        let Some(mut f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        f.tool = std::mem::take(&mut f.tool).with_shell(crate::shell_resolver::ShellProfile::Zsh);
        let out = run(&f.tool, "echo \"zsh:$ZSH_VERSION\"").await;
        assert!(out.contains("zsh:5"), "{out}");
        run(&f.tool, "cd /tmp && export KEEP=1").await;
        let out = run(&f.tool, "echo \"$PWD $KEEP\"").await;
        assert!(
            out.contains("/tmp 1") || out.contains("/private/tmp 1"),
            "{out}"
        );
        let out = run(&f.tool, &format!("echo x > {}", f.outside.display())).await;
        assert!(!f.outside.exists(), "{out}");
        let out = run(&f.tool, "exit_code() { return 7; }; exit_code").await;
        assert!(out.contains('7'), "{out}");
    }

    async fn run(tool: &BashTool, command: &str) -> String {
        tool.call(
            &mut ToolContext::new(),
            BashArgs {
                command: Some(command.to_string()),
                timeout: Some(30),
                description: None,
                workdir: None,
                ..BashArgs::default()
            },
        )
        .await
        .unwrap_or_else(|e| format!("ERR {e}"))
    }

    fn requests(f: &Fixture) -> Vec<EscalationRequest> {
        f.recorder.requests.lock().unwrap().clone()
    }

    #[tokio::test]
    async fn backend_is_detected() {
        if cfg!(target_os = "macos") {
            assert_eq!(detect_backend(), Some(SandboxBackend::Seatbelt));
        } else if std::env::var("CHATSHELL_REQUIRE_BWRAP").as_deref() == Ok("1") {
            assert!(matches!(
                detect_backend(),
                Some(SandboxBackend::Bubblewrap(_))
            ));
        }
    }

    #[tokio::test]
    async fn writes_inside_root_and_scratch_succeed() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let out = run(
            &f.tool,
            "echo hi > inside.txt && echo ok > \"$TMPDIR/t\" && cat inside.txt",
        )
        .await;
        assert!(out.contains("hi"), "{out}");
        assert!(f.root.join("inside.txt").exists());
        assert!(requests(&f).is_empty());
    }

    #[tokio::test]
    async fn ordinary_tools_work_inside_the_sandbox() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let out = run(
            &f.tool,
            "mkdir -p src && printf 'a\\nb\\n' > src/x.txt && find . -name '*.txt' | sed 's/x/y/' \
             && git --version && (cd src && wc -l x.txt) && ls / > /dev/null && echo all-ok",
        )
        .await;
        assert!(out.contains("all-ok"), "{out}");
        assert!(requests(&f).is_empty(), "{out}");
    }

    #[tokio::test]
    async fn write_outside_root_is_denied_and_escalated() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let out = run(&f.tool, &format!("echo hi > '{}'", f.outside.display())).await;
        assert!(!f.outside.exists(), "write escaped the sandbox: {out}");
        let reqs = requests(&f);
        assert_eq!(reqs.len(), 1, "{out}");
        assert_eq!(reqs[0].kind, EscalationKind::Filesystem);
        assert!(out.contains("declined"), "{out}");
    }

    #[tokio::test]
    async fn a_writable_root_delta_applies_to_one_execution_only() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let outside_dir = f.outside.parent().unwrap().join("granted");
        std::fs::create_dir_all(&outside_dir).unwrap();
        let target = outside_dir.join("a.txt");
        let command = format!("echo hi > '{}'", target.display());
        f.deltas.authorize(
            &command,
            None,
            ExecutionDelta {
                writable_roots: vec![outside_dir.clone()],
                ..ExecutionDelta::default()
            },
        );
        let out = run(&f.tool, &command).await;
        assert!(target.exists(), "{out}");
        assert!(out.contains("for this one execution"), "{out}");
        assert!(requests(&f).is_empty(), "{out}");
        assert!(f.deltas.is_empty(), "consumed");
        // The same command again: the session is back to its profile.
        std::fs::remove_file(&target).unwrap();
        let out = run(&f.tool, &command).await;
        assert!(!target.exists(), "{out}");
        assert_eq!(requests(&f).len(), 1);
        assert!(!f.network.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn an_unsandboxed_delta_runs_once_outside_the_sandbox() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let command = format!("echo hi > '{}'", f.outside.display());
        f.deltas.authorize(
            &command,
            None,
            ExecutionDelta {
                unsandboxed: true,
                ..ExecutionDelta::default()
            },
        );
        let out = run(&f.tool, &command).await;
        assert!(f.outside.exists(), "{out}");
        assert!(out.contains("once outside the sandbox"), "{out}");
        assert!(requests(&f).is_empty());
        std::fs::remove_file(&f.outside).unwrap();
        run(&f.tool, &command).await;
        assert!(!f.outside.exists());
    }

    #[tokio::test]
    async fn a_reported_denial_keeps_the_sandboxed_result() {
        let Some(f) = fixture(EscalationDecision::Reported).await else {
            return;
        };
        let out = run(&f.tool, &format!("echo hi > '{}'", f.outside.display())).await;
        assert!(!f.outside.exists());
        assert_eq!(requests(&f).len(), 1);
        assert!(out.contains("Auto mode reported this to the user"), "{out}");
    }

    #[tokio::test]
    async fn approved_retry_runs_once_outside_the_sandbox() {
        let Some(f) = fixture(EscalationDecision::RetryUnsandboxed).await else {
            return;
        };
        let out = run(&f.tool, &format!("echo hi > '{}'", f.outside.display())).await;
        assert!(f.outside.exists(), "{out}");
        assert!(out.contains("outside the sandbox"), "{out}");
        // The persistent session stays sandboxed afterwards.
        std::fs::remove_file(&f.outside).unwrap();
        let f2_out = run(&f.tool, &format!("touch '{}'", f.outside.display())).await;
        assert!(requests(&f).len() == 2, "{f2_out}");
    }

    #[tokio::test]
    async fn workspace_root_cannot_be_renamed() {
        // Make the parent writable too (it is the scratch root), so only
        // the anchor deny on the workspace root can stop the rename.
        let _serial = SERIAL.lock().await;
        let Some(backend) = backend() else {
            return;
        };
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let root = base.join("work");
        std::fs::create_dir_all(&root).unwrap();
        let tool = BashTool::with_working_directory(root.display().to_string()).with_sandbox(
            BashSandbox {
                backend: Some(backend),
                scratch_dir: base.clone(),
                network_allowed: Arc::new(AtomicBool::new(false)),
                escalator: None,
                deltas: ExecutionDeltas::default(),
                cwd_drifted: Default::default(),
            },
        );
        // Control: a sibling directory under the writable parent can move.
        std::fs::create_dir_all(base.join("other")).unwrap();
        let control = run(
            &tool,
            &format!("mv '{0}/other' '{0}/other-moved'", base.display()),
        )
        .await;
        assert!(
            base.join("other-moved").is_dir(),
            "control rename failed: {control}"
        );
        let out = run(
            &tool,
            &format!("mv '{0}/work' '{0}/work-moved'", base.display()),
        )
        .await;
        assert!(root.is_dir(), "{out}");
        assert!(!base.join("work-moved").exists(), "{out}");
    }

    #[tokio::test]
    async fn project_env_files_are_readable_in_the_jail() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        // Dev servers load the project `.env`; its secret values are
        // masked in the result instead.
        std::fs::write(
            f.root.join(".env"),
            "PORT=1\nAPI_KEY=sk-live-0123456789abcdef\n",
        )
        .unwrap();
        let out = run(&f.tool, "cat .env").await;
        assert!(out.contains("PORT=1"), "{out}");
        assert!(!out.contains("sk-live-0123456789abcdef"), "{out}");
        assert!(requests(&f).is_empty(), "{out}");
    }

    #[tokio::test]
    async fn policy_denied_reads_fail_and_escalate() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        // A registered private directory (as the desktop registers its
        // data directory).
        let private = f.outside.with_file_name("app-data");
        std::fs::create_dir_all(&private).unwrap();
        std::fs::write(private.join("data.db"), "OTHER-CONVERSATION").unwrap();
        // Registered before the first command, which spawns the session.
        crate::path_policy::register_private_dir(&private);
        let out = run(
            &f.tool,
            &format!(
                "cat '{}' ; ls '{}'",
                private.join("data.db").display(),
                private.display()
            ),
        )
        .await;
        assert!(!out.contains("OTHER-CONVERSATION"), "{out}");
        assert!(!out.contains("data.db\n"), "{out}");
        let reqs = requests(&f);
        assert_eq!(reqs.len(), 1, "{out}");
        assert_eq!(reqs[0].kind, EscalationKind::Filesystem, "{out}");
    }

    #[tokio::test]
    async fn private_exceptions_are_readable_in_the_jail() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let private = f.outside.with_file_name("app-data-with-skills");
        let skills = private.join("skills");
        std::fs::create_dir_all(skills.join("notes")).unwrap();
        std::fs::write(skills.join("notes/SKILL.md"), "SKILL-BODY").unwrap();
        std::fs::write(private.join("data.db"), "OTHER-CONVERSATION").unwrap();
        // Registered before the first command, which spawns the session.
        crate::path_policy::register_private_dir(&private);
        crate::path_policy::register_private_exception(&skills);
        let out = run(
            &f.tool,
            &format!(
                "cat '{}'; cat '{}'",
                skills.join("notes/SKILL.md").display(),
                private.join("data.db").display()
            ),
        )
        .await;
        assert!(out.contains("SKILL-BODY"), "{out}");
        assert!(!out.contains("OTHER-CONVERSATION"), "{out}");
    }

    #[tokio::test]
    async fn git_hooks_stay_read_only() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        // Initialize outside the sandbox: the hooks directory must exist
        // for the deny to be meaningful.
        let init = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&f.root)
            .status()
            .unwrap();
        assert!(init.success());
        assert!(f.root.join(".git/hooks").is_dir());
        // Indirect target: the textual write-target check cannot see it,
        // so only the OS sandbox stands in the way.
        let out = run(
            &f.tool,
            "h=.git/hooks; echo evil > \"$h/pre-commit\"; git status --short; echo done",
        )
        .await;
        assert!(!f.root.join(".git/hooks/pre-commit").exists(), "{out}");
        assert!(out.contains("done"), "{out}");
    }

    #[tokio::test]
    async fn git_dir_cannot_be_moved_aside_to_plant_hooks() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let init = std::process::Command::new("git")
            .args(["init", "-q"])
            .current_dir(&f.root)
            .status()
            .unwrap();
        assert!(init.success());
        // Rename-around: move `.git` aside, plant a hook and a config
        // through the new name, move it back. Each step is attempted even
        // if an earlier one fails.
        let out = run(
            &f.tool,
            "mv .git .git-bak; mkdir -p .git-bak/hooks; \
             echo evil > .git-bak/hooks/pre-commit; \
             printf '[core]\\n\\thooksPath = /tmp/evil\\n' >> .git-bak/config; \
             mv .git-bak .git; echo done",
        )
        .await;
        assert!(out.contains("done"), "{out}");
        assert!(f.root.join(".git").is_dir(), "{out}");
        assert!(!f.root.join(".git-bak").exists(), "{out}");
        assert!(!f.root.join(".git/hooks/pre-commit").exists(), "{out}");
        let config = std::fs::read_to_string(f.root.join(".git/config")).unwrap();
        assert!(!config.contains("hooksPath"), "{config}");
        // In-place git work still succeeds.
        let out = run(
            &f.tool,
            "echo x > f.txt && git add f.txt && git -c user.name=t -c user.email=t@t \
             commit -qm init && git log --oneline | wc -l",
        )
        .await;
        assert!(out.trim().ends_with('1'), "{out}");
        // Removing and recreating `.git` fails the same way (this
        // deletes the unprotected repository contents, so it runs last).
        let out = run(
            &f.tool,
            "rm -rf .git 2>/dev/null; mkdir -p .git/hooks && echo evil > .git/hooks/post-checkout; echo done",
        )
        .await;
        assert!(!f.root.join(".git/hooks/post-checkout").exists(), "{out}");
    }

    #[tokio::test]
    async fn host_processes_are_not_visible() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        if !cfg!(target_os = "linux") {
            return;
        }
        let host_pid = std::process::id();
        let out = run(
            &f.tool,
            &format!(
                "test -e /proc/{host_pid}/environ && echo visible || echo hidden; \
                 kill -0 {host_pid} 2>/dev/null && echo signalable || echo unsignalable"
            ),
        )
        .await;
        assert!(out.contains("hidden"), "{out}");
        assert!(out.contains("unsignalable"), "{out}");
    }

    /// The runtime directory holds the session bus, which runs
    /// `systemd-run --user` outside the jail, and the keyring and agent
    /// sockets. With or without network, none of it is reachable.
    #[tokio::test]
    async fn the_session_bus_and_runtime_sockets_are_hidden() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        if !cfg!(target_os = "linux") {
            return;
        }
        let Some(runtime) = std::env::var_os("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|dir| dir.is_dir())
        else {
            eprintln!("skipping: no XDG_RUNTIME_DIR");
            return;
        };
        let probe = runtime.join(format!("chatshell-test-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&probe);
        let _listener = std::os::unix::net::UnixListener::bind(&probe).unwrap();
        let script = format!(
            "test -S '{}' && echo probe-visible || echo probe-hidden; \
             test -S \"$XDG_RUNTIME_DIR/bus\" && echo bus-visible || echo bus-hidden; \
             echo \"addr=${{DBUS_SESSION_BUS_ADDRESS:-unset}}\"; \
             if command -v systemd-run >/dev/null; then \
               systemd-run --user --wait --quiet --collect true >/dev/null 2>&1; \
               echo \"systemd-run=$?\"; \
             fi",
            probe.display()
        );
        for network in [false, true] {
            f.network.store(network, Ordering::SeqCst);
            let out = run(&f.tool, &script).await;
            assert!(out.contains("probe-hidden"), "network {network}: {out}");
            assert!(out.contains("bus-hidden"), "network {network}: {out}");
            assert!(out.contains("addr=unset"), "network {network}: {out}");
            assert!(!out.contains("systemd-run=0"), "network {network}: {out}");
        }
        let _ = std::fs::remove_file(&probe);
    }

    /// macOS: launchd's per-user sockets (the SSH agent) stay closed with
    /// and without network, as does launchd itself; a socket outside the
    /// known locations (a database's) is reachable with network only.
    #[tokio::test]
    async fn host_ipc_sockets_are_closed_on_macos() {
        if !cfg!(target_os = "macos") {
            return;
        }
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let local = PathBuf::from(format!("/tmp/chatshell-test-{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&local);
        let _listener = std::os::unix::net::UnixListener::bind(&local).unwrap();
        let script = format!(
            "nc -U -w1 '{}' </dev/null >/dev/null 2>&1; echo \"local=$?\"; \
             for s in /var/run/com.apple.launchd.*/Listeners \
                      /private/tmp/com.apple.launchd.*/Listeners; do \
               test -S \"$s\" || continue; \
               SSH_AUTH_SOCK=$s ssh-add -l >/dev/null 2>&1; echo \"agent=$?\"; \
             done; \
             echo \"var=${{SSH_AUTH_SOCK:-unset}}\"; \
             launchctl list >/dev/null 2>&1; echo \"launchctl=$?\"",
            local.display()
        );
        for network in [false, true] {
            f.network.store(network, Ordering::SeqCst);
            let out = run(&f.tool, &script).await;
            // `ssh-add -l` exits 2 when it cannot reach an agent, 0 or 1
            // when it did.
            assert!(!out.contains("agent=0"), "network {network}: {out}");
            assert!(!out.contains("agent=1"), "network {network}: {out}");
            assert!(out.contains("var=unset"), "network {network}: {out}");
            assert!(!out.contains("launchctl=0"), "network {network}: {out}");
            let local_reached = out.contains("local=0");
            assert_eq!(local_reached, network, "network {network}: {out}");
        }
        let _ = std::fs::remove_file(&local);
    }

    /// Reads another process's argv and environment through
    /// `sysctl(KERN_PROCARGS2)`, the call behind `ps eww`.
    const PROCARGS_PROBE: &str = r#"
import ctypes, sys
libc = ctypes.CDLL(None, use_errno=True)
mib = (ctypes.c_int * 3)(1, 49, int(sys.argv[1]))
size = ctypes.c_size_t(1 << 20)
buf = ctypes.create_string_buffer(size.value)
if libc.sysctl(mib, 3, buf, ctypes.byref(size), None, 0) != 0:
    print("procargs-denied")
elif b"CARGO_MANIFEST_DIR=" in buf.raw[: size.value]:
    print("procargs-leaked")
else:
    print("procargs-empty")
"#;

    #[tokio::test]
    async fn other_process_environments_are_unreadable() {
        if !cfg!(target_os = "macos") || std::env::var("CARGO_MANIFEST_DIR").is_err() {
            return;
        }
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        std::fs::write(f.root.join("probe.py"), PROCARGS_PROBE).unwrap();
        let has_python = run(&f.tool, "command -v python3 >/dev/null && echo py-ok").await;
        if !has_python.contains("py-ok") {
            eprintln!("skipping: python3 not available");
            return;
        }
        // Control: outside the sandbox the probe sees this test process's
        // environment (an unsigned binary started by cargo).
        let host_pid = std::process::id();
        let control = std::process::Command::new("python3")
            .args(["-I", "probe.py", &host_pid.to_string()])
            .current_dir(&f.root)
            .output()
            .unwrap();
        let control = String::from_utf8_lossy(&control.stdout);
        assert!(control.contains("procargs-leaked"), "control: {control}");
        let out = run(&f.tool, &format!("python3 -I probe.py {host_pid}")).await;
        assert!(out.contains("procargs-denied"), "{out}");
        // Processes inside the sandbox stay inspectable.
        let out = run(
            &f.tool,
            "CARGO_MANIFEST_DIR=x bash -c 'python3 -I probe.py $$'",
        )
        .await;
        assert!(out.contains("procargs-leaked"), "{out}");
    }

    #[tokio::test]
    async fn tls_works_without_the_keychain_service() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        f.network.store(true, Ordering::SeqCst);
        let out = run(
            &f.tool,
            "curl -sS --max-time 15 https://example.com -o /dev/null && echo curl-ok; \
             git ls-remote https://github.com/git/git HEAD >/dev/null && echo git-ok",
        )
        .await;
        assert!(out.contains("curl-ok"), "{out}");
        assert!(out.contains("git-ok"), "{out}");
        assert!(requests(&f).is_empty(), "{out}");
    }

    /// The keychain answers only a run with network (macOS). A lookup of a
    /// missing item behaves as on the host with network; without it the
    /// search cannot be set up ("parameters ... were not valid").
    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn the_keychain_is_reachable_only_with_network() {
        const LOOKUP: &str = "security find-generic-password -s chatshell-sandbox-probe-item 2>&1; \
                              echo exit=$?";
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let out = run(&f.tool, LOOKUP).await;
        assert!(out.contains("were not valid"), "{out}");
        drop(f);
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        f.network.store(true, Ordering::SeqCst);
        let out = run(&f.tool, LOOKUP).await;
        assert!(!out.contains("were not valid"), "{out}");
        assert!(out.contains("could not be found"), "{out}");
    }

    /// A failed keychain lookup without network escalates as credentials,
    /// so the model is told to rerun with network rather than trusting
    /// the tool's "invalid token" reading.
    #[cfg(target_os = "macos")]
    #[tokio::test]
    async fn a_keychain_lookup_without_network_escalates_as_credentials() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let out = run(
            &f.tool,
            "security find-generic-password -s chatshell-sandbox-probe-item",
        )
        .await;
        let reqs = requests(&f);
        assert_eq!(reqs.len(), 1, "{out}");
        assert_eq!(reqs[0].kind, EscalationKind::Credentials, "{out}");
        assert!(!f.network.load(Ordering::SeqCst));
    }

    /// CX-19: an approved delta runs in a one-off jailed shell that
    /// starts with the session's directory and exports and hands its own
    /// back.
    #[tokio::test]
    async fn a_delta_run_keeps_the_session_directory_and_exports() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        std::fs::create_dir_all(f.root.join("sub")).unwrap();
        run(&f.tool, "cd sub && export KEEP=kept-value").await;
        let command = "echo \"in:$KEEP:$PWD\"; export ADDED=added-value; cd ..";
        f.deltas.authorize(
            command,
            None,
            ExecutionDelta {
                network: true,
                ..ExecutionDelta::default()
            },
        );
        let out = run(&f.tool, command).await;
        assert!(out.contains("in:kept-value:"), "{out}");
        assert!(out.contains("/sub"), "{out}");
        let out = run(&f.tool, "echo \"after:$KEEP:$ADDED:$PWD\"").await;
        assert!(out.contains("after:kept-value:added-value:"), "{out}");
        assert!(!out.contains("/sub"), "{out}");
        // The session itself never had network.
        assert!(!f.network.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn network_is_blocked_and_escalates_as_network() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let out = run(
            &f.tool,
            "curl -sS --max-time 5 https://example.com -o /dev/null",
        )
        .await;
        let reqs = requests(&f);
        assert_eq!(reqs.len(), 1, "{out}");
        assert_eq!(reqs[0].kind, EscalationKind::Network, "{out}");
        assert!(!f.network.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn allowing_network_restarts_the_session_with_network() {
        let Some(f) = fixture(EscalationDecision::AllowNetworkSession).await else {
            return;
        };
        let out = run(
            &f.tool,
            "curl -sS --max-time 5 https://example.com -o /dev/null",
        )
        .await;
        assert!(f.network.load(Ordering::SeqCst), "{out}");
        assert!(out.contains("allowed network access"), "{out}");
    }

    #[tokio::test]
    async fn environment_is_minimized() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        // Cargo sets this for the test process; bash must not inherit it.
        if std::env::var("CARGO_MANIFEST_DIR").is_err() {
            return;
        }
        let out = run(&f.tool, "echo \"sentinel=${CARGO_MANIFEST_DIR:-absent}\"").await;
        assert!(out.contains("sentinel=absent"), "{out}");
        let passed = BashTool::with_working_directory(f.root.display().to_string())
            .with_env_passthrough(vec!["CARGO_MANIFEST_DIR".to_string()]);
        let out = run(&passed, "echo \"sentinel=${CARGO_MANIFEST_DIR:-absent}\"").await;
        assert!(!out.contains("sentinel=absent"), "{out}");
    }

    #[tokio::test]
    async fn missing_backend_runs_unconfined_with_a_note() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let tool = BashTool::with_working_directory(base.display().to_string()).with_sandbox(
            BashSandbox {
                backend: None,
                scratch_dir: base.join("scratch"),
                network_allowed: Arc::new(AtomicBool::new(false)),
                escalator: None,
                deltas: ExecutionDeltas::default(),
                cwd_drifted: Default::default(),
            },
        );
        let out = run(&tool, "echo ran").await;
        assert!(out.contains("ran"));
        assert!(out.contains("sandbox unavailable"), "{out}");
    }

    // ---- ADR 09 at the tool --------------------------------------------

    async fn run_in_dir(tool: &BashTool, command: &str, workdir: Option<&str>) -> String {
        tool.call(
            &mut ToolContext::new(),
            BashArgs {
                command: Some(command.to_string()),
                timeout: Some(30),
                description: None,
                workdir: workdir.map(str::to_string),
                ..BashArgs::default()
            },
        )
        .await
        .unwrap_or_else(|e| format!("ERR {e}"))
    }

    #[tokio::test]
    async fn absorbed_redirects_carry_no_security_notice() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let out = run(&f.tool, "echo hi > out.txt && cat out.txt").await;
        assert!(!out.contains("[security notice]"), "{out}");
        assert!(out.contains("hi"), "{out}");
        let out = run(&f.tool, "cat > note.txt <<'EOF'\nit's here\nEOF").await;
        assert!(!out.contains("[security notice]"), "{out}");
        assert_eq!(
            std::fs::read_to_string(f.root.join("note.txt")).unwrap(),
            "it's here\n"
        );
        // A co-occurring warning keeps its notice.
        let out = run(&f.tool, "eval \"echo hi\" > out.txt").await;
        assert!(out.contains("[security notice]"), "{out}");
    }

    #[tokio::test]
    async fn drift_follows_the_directory_the_shell_reports() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let drifted = f.drifted.clone();
        run(&f.tool, "true").await;
        assert!(!drifted.load(Ordering::SeqCst));
        // An obfuscated directory change still drifts: the shell says so.
        run(&f.tool, "\"c\"\"d\" /").await;
        assert!(drifted.load(Ordering::SeqCst));
        // Relative redirects keep their notice while drifted.
        let out = run(&f.tool, "echo hi > /dev/null; echo x > rel.txt").await;
        assert!(out.contains("[security notice]"), "{out}");
        // Back in the launch directory, trust returns.
        run(&f.tool, &format!("cd '{}'", f.root.display())).await;
        assert!(!drifted.load(Ordering::SeqCst));
        // A workdir call runs in a subshell and never drifts the session.
        run_in_dir(&f.tool, "cd /", Some("/")).await;
        assert!(!drifted.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn literal_tmp_is_writable_in_the_jail() {
        // The temp channel is off for a workspace under `/tmp` (the bind
        // would hide it), so on Linux the fixture lives in the home directory.
        let base = if cfg!(target_os = "linux") {
            dirs::home_dir().unwrap()
        } else {
            std::env::temp_dir()
        };
        let Some(f) = fixture_under(EscalationDecision::Deny, &base).await else {
            return;
        };
        let name = format!("chatshell-fa3-{}", std::process::id());
        let out = run(&f.tool, &format!("touch /tmp/{name} && echo made")).await;
        assert!(out.contains("made"), "{out}");
        assert!(f.recorder.requests.lock().unwrap().is_empty());
        if cfg!(target_os = "linux") {
            // `/tmp` is the scratch.
            assert!(f.root.with_file_name("scratch").join(&name).exists());
        } else {
            let _ = std::fs::remove_file(std::path::Path::new("/tmp").join(&name));
        }
    }

    #[tokio::test]
    async fn blocklist_follows_the_directory_the_command_runs_in() {
        // Jailed, so even a regression could not touch the real file.
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let home = dirs::home_dir().unwrap().display().to_string();
        let out = run_in_dir(&f.tool, "echo x >> .zshrc", Some(&home)).await;
        assert!(
            out.starts_with("ERR") && out.contains("protected user file"),
            "{out}"
        );
        let out = run(&f.tool, "cd ~ && echo x >> .zshrc").await;
        assert!(
            out.starts_with("ERR") && out.contains("protected user file"),
            "{out}"
        );
        // In-workspace relative writes are unaffected.
        let out = run(&f.tool, "echo x >> notes.txt && echo ok").await;
        assert!(out.contains("ok"), "{out}");
    }

    #[tokio::test]
    async fn an_authorized_delta_lets_cp_overwrite_into_an_existing_directory() {
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let dest = f.root.with_file_name("dest");
        std::fs::create_dir_all(&dest).unwrap();
        std::fs::write(dest.join("notes.txt"), "old\n").unwrap();
        std::fs::write(f.root.join("notes.txt"), "new\n").unwrap();
        let dest = dest.canonicalize().unwrap();
        // Without a delta the jail refuses the write.
        let denied = run(&f.tool, &format!("cp notes.txt {}/", dest.display())).await;
        assert!(denied.contains("[exit code: 1]"), "{denied}");
        assert_eq!(
            std::fs::read_to_string(dest.join("notes.txt")).unwrap(),
            "old\n"
        );
        // The delta the gate computes for this command (the destination
        // directory itself) lets it overwrite the existing file in place.
        for command in [
            format!("cp notes.txt {}/", dest.display()),
            format!("cp notes.txt {}/notes.txt", dest.display()),
            format!("cat notes.txt > {}/notes.txt", dest.display()),
        ] {
            std::fs::write(dest.join("notes.txt"), "old\n").unwrap();
            f.deltas.authorize(
                &command,
                None,
                ExecutionDelta {
                    writable_roots: vec![dest.clone()],
                    ..ExecutionDelta::default()
                },
            );
            let out = run(&f.tool, &command).await;
            assert!(!out.contains("[exit code"), "{command}: {out}");
            assert_eq!(
                std::fs::read_to_string(dest.join("notes.txt")).unwrap(),
                "new\n",
                "{command}"
            );
        }
    }

    #[tokio::test]
    async fn a_refusal_the_host_shares_raises_no_card() {
        let Some(f) = fixture(EscalationDecision::RetryUnsandboxed).await else {
            return;
        };
        // Only where this process is itself refused (macOS privacy controls
        // on ~/Desktop for an app without Files and Folders access).
        let desktop = dirs::home_dir().unwrap().join("Desktop");
        if !std::fs::read_dir(&desktop).is_err_and(|e| e.raw_os_error() == Some(EPERM)) {
            return;
        }
        let out = run(&f.tool, "ls ~/Desktop/").await;
        assert!(f.recorder.requests.lock().unwrap().is_empty(), "{out}");
        assert!(out.contains("not the sandbox"), "{out}");
        assert!(!out.contains(NOTE_RETRIED_UNSANDBOXED), "{out}");
        // A real sandbox denial still escalates.
        let out = run(&f.tool, &format!("touch {}", f.outside.display())).await;
        assert_eq!(f.recorder.requests.lock().unwrap().len(), 1, "{out}");
    }

    #[tokio::test]
    async fn a_shell_that_hides_its_directory_still_meets_the_blocklist() {
        // Jailed, so even a regression could not touch the real file.
        let Some(f) = fixture(EscalationDecision::Deny).await else {
            return;
        };
        let blocked = |out: &str| out.starts_with("ERR") && out.contains("protected user file");
        // No directory reported: unknown, so `$HOME` is checked too.
        run(&f.tool, "cd ~; unset PWD").await;
        assert!(f.drifted.load(Ordering::SeqCst));
        let out = run(&f.tool, "echo x >> .zshrc").await;
        assert!(blocked(&out), "{out}");
        // A forged report (`PWD`, or an `echo` that rewrites the marker)
        // loses to the OS where the process is the shell itself (Seatbelt
        // execs bash in place; bubblewrap forks it, and the jail contains).
        if cfg!(target_os = "macos") {
            let launch = f.root.display();
            run(&f.tool, &format!("cd ~; PWD='{launch}'")).await;
            assert!(f.drifted.load(Ordering::SeqCst));
            let out = run(&f.tool, "echo x >> .zshrc").await;
            assert!(blocked(&out), "{out}");
            run(
                &f.tool,
                &format!("cd ~; echo() {{ builtin echo \"${{1%%|*}}|{launch}\"; }}"),
            )
            .await;
            assert!(f.drifted.load(Ordering::SeqCst));
            let out = run(&f.tool, "echo x >> .zshrc").await;
            assert!(blocked(&out), "{out}");
        }
    }
}
