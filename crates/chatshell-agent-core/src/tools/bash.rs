//! Bash tool for LLM agents
//!
//! On macOS and Linux: a persistent bash session where environment
//! variables, working directory, and other state persist between calls. The
//! session is lazily created on first use and automatically recreated if it
//! dies or times out.
//!
//! On Windows the tool keeps its identity (`bash`) but runs PowerShell, one
//! process per command, with the directory carried by the host (ADR 11; see
//! [`super::powershell_driver`]).

use rig::tool::Tool;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::Mutex as TokioMutex;

use crate::bash_security::{self, CommandClassification, SecurityVerdict};
use crate::process_api::{ShellProcess, ShellSpawner, SpawnSpec, TokioSpawner};
use crate::sandbox::{self, SandboxPolicy};
use crate::shell_dialect;
use crate::shell_env;
use crate::shell_request;
use crate::shell_resolver::ShellProfile;
use crate::tool_fs::{Fs, StdFs};
use crate::tools::bash_output::{Captured, OutputCapture, SpillTarget, spill_notice};
use crate::tools::bash_sandbox::{
    BashSandbox, EscalationDecision, EscalationKind, EscalationRequest, ExecutionDelta,
    NOTE_NETWORK_ALLOWED, NOTE_NETWORK_ALLOWED_KEPT, NOTE_NETWORK_RULE_SAVED,
    NOTE_RAN_ONCE_OUTSIDE, NOTE_RETRIED_UNSANDBOXED, NOTE_SANDBOX_UNAVAILABLE, detect_denial,
    detect_startup_failure, host_refusal, note_delta, note_denied, note_host_refused,
    note_reported,
};
use crate::tools::powershell_driver::{self, ProcessTree, PsRun, PsSession, RunError, ScriptPlan};
use std::sync::atomic::Ordering;

const DEFAULT_TIMEOUT_SECS: u64 = 120;

// ---------------------------------------------------------------------------
// BashSession – persistent child process
// ---------------------------------------------------------------------------

struct CommandOutput {
    captured: Captured,
    exit_code: i32,
    /// True when the command exceeded its timeout: `captured` is the
    /// partial capture and `exit_code` is meaningless. The session was
    /// killed and will be recreated on the next call.
    timed_out: bool,
}

/// Directory spelling for comparisons (symlinks resolved when possible).
fn canonical_dir(path: &std::path::Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

pub struct BashSession<P: ShellProcess> {
    proc: P,
    /// How this session was launched; a different desired launch (sandbox
    /// toggled, network granted, env changed) respawns the session.
    launch: SpawnSpec,
    /// The shell's working directory after its last command.
    dir: ShellDir,
}

/// Where the persistent shell is between commands.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ShellDir {
    /// No command has run: a fresh shell is in its launch directory.
    Fresh,
    /// After the last command: read from the OS where the process is the
    /// shell itself (unforgeable), else the directory the shell reported.
    Known(PathBuf),
    /// The shell reported no directory (`PWD` unset or emptied) and the OS
    /// could not be asked: anywhere.
    Unknown,
}

/// The per-conversation shell state behind the shared handle: the
/// persistent bash session (macOS, Linux), or the PowerShell session state
/// (Windows: the carried directory and the held process trees).
pub struct SessionSlot<P: ShellProcess> {
    bash: Option<BashSession<P>>,
    powershell: Option<PsSession>,
}

impl<P: ShellProcess> Default for SessionSlot<P> {
    fn default() -> Self {
        Self {
            bash: None,
            powershell: None,
        }
    }
}

impl<P: ShellProcess> SessionSlot<P> {
    /// Whether a shell session exists.
    pub fn is_live(&self) -> bool {
        self.bash.is_some() || self.powershell.is_some()
    }

    /// End the session: kill the bash process, or end PowerShell's held
    /// process trees and reset its directory. Returns whether one existed.
    pub async fn kill(&mut self) -> bool {
        let existed = self.is_live();
        if let Some(mut session) = self.bash.take() {
            session.kill().await;
        }
        if let Some(mut session) = self.powershell.take() {
            session.kill();
        }
        existed
    }

    /// Synchronous kill for app shutdown hooks.
    pub fn kill_sync(&mut self) {
        if let Some(session) = self.bash.as_mut() {
            session.kill_sync();
        }
        if let Some(mut session) = self.powershell.take() {
            session.kill();
        }
    }
}

/// Shared session handle for a spawner `S`, used by `BashTool`,
/// `KillShellTool`, and the session manager.
pub type SharedSession<S> = Arc<TokioMutex<SessionSlot<<S as ShellSpawner>::Shell>>>;

/// Concrete shared handle over the default tokio process backend.
pub type SharedBashSession = SharedSession<TokioSpawner>;

/// Shared list of temp file paths created during output truncation.
pub type TempFileList = Arc<Mutex<Vec<PathBuf>>>;

impl<P: ShellProcess> fmt::Debug for BashSession<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BashSession")
            .field("pid", &self.proc.pid())
            .finish()
    }
}

impl<P: ShellProcess> BashSession<P> {
    async fn new<S: ShellSpawner<Shell = P>>(
        spawner: &S,
        launch: SpawnSpec,
    ) -> Result<Self, BashError> {
        let mut session = Self {
            proc: spawner
                .spawn(&launch)
                .await
                .map_err(|e| BashError(format!("Failed to spawn bash: {}", e)))?,
            launch,
            dir: ShellDir::Fresh,
        };
        session.initialize().await?;
        Ok(session)
    }

    /// Merge stderr into stdout, disable prompts, wait for ready marker.
    async fn initialize(&mut self) -> Result<(), BashError> {
        match self.handshake().await {
            Ok(()) => Ok(()),
            // Say why: a sandbox launcher that cannot set up its jail
            // reports the reason on stderr and exits.
            Err(BashError(message)) => Err(BashError(match self.proc.exit_report().await {
                Some(report) => format!("{message} ({report})"),
                None => message,
            })),
        }
    }

    async fn handshake(&mut self) -> Result<(), BashError> {
        let marker = Self::make_marker("READY");
        let init = format!(
            "exec 2>&1\nexport PS1=''\nexport PS2=''\nexport PROMPT_COMMAND=''\necho {marker}\n"
        );

        self.proc
            .write_stdin(init.as_bytes())
            .await
            .map_err(|e| BashError(format!("Init write failed: {}", e)))?;
        self.proc
            .flush_stdin()
            .await
            .map_err(|e| BashError(format!("Init flush failed: {}", e)))?;

        // Discard any bashrc / profile output until we see the marker
        tokio::time::timeout(Duration::from_secs(10), async {
            let mut buf = Vec::new();
            loop {
                buf.clear();
                let n = self
                    .proc
                    .read_line(&mut buf)
                    .await
                    .map_err(|e| BashError(format!("Init read failed: {}", e)))?;
                if n == 0 {
                    return Err(BashError("Session ended during init".into()));
                }
                if String::from_utf8_lossy(&buf).trim() == marker {
                    return Ok(());
                }
            }
        })
        .await
        .map_err(|_| BashError("Session init timed out".into()))?
    }

    /// Execute a command, returning merged stdout+stderr and the exit code.
    async fn execute(
        &mut self,
        command: &str,
        timeout: Duration,
        spill: Option<SpillTarget>,
    ) -> Result<CommandOutput, BashError> {
        let marker = Self::make_marker("DONE");

        // The command reaches the shell as data, not as script text: a
        // single-quoted literal (each `'` written as `'\''`) fills a
        // variable and `eval` runs it. Written raw, an unfinished command
        // (`echo $((1 +`, an open quote, a trailing `\`) would swallow the
        // marker line below and hang until the timeout; through `eval` it
        // is a syntax error with an exit code, in bash and zsh alike. Not a
        // here-document: zsh writes those to a temporary file under `/tmp`,
        // which a jail may not let it create.
        //
        // The marker echo must be a separate command so $? captures the
        // exit code of the user's command, not something internal. It also
        // reports the shell's directory (newlines replaced, so a hostile
        // directory name cannot break the line protocol): the gate trusts
        // relative write targets only while the shell is where it started.
        let quoted = command.replace('\'', r"'\''");
        let script = format!(
            "__chatshell_cmd='{quoted}'\n\
             eval \"$__chatshell_cmd\"\n\
             echo \"{marker}$?|${{PWD//$'\\n'/?}}\"\n\
             unset __chatshell_cmd\n"
        );

        self.proc
            .write_stdin(script.as_bytes())
            .await
            .map_err(|e| BashError(format!("Write failed: {}", e)))?;
        self.proc
            .flush_stdin()
            .await
            .map_err(|e| BashError(format!("Flush failed: {}", e)))?;

        // The capture stays owned by this frame; the timeout future only
        // borrows it, so a timeout keeps the partial capture.
        let mut capture = OutputCapture::new(spill);

        let result: Result<Result<(i32, Option<PathBuf>), BashError>, _> =
            tokio::time::timeout(timeout, async {
                let mut buf = Vec::new();
                loop {
                    buf.clear();
                    let n = self
                        .proc
                        .read_line(&mut buf)
                        .await
                        .map_err(|e| BashError(format!("Read failed: {}", e)))?;
                    if n == 0 {
                        return Err(BashError("Session ended unexpectedly".into()));
                    }

                    let line = String::from_utf8_lossy(&buf);

                    // Output without a trailing newline (`head -c`, raw JSON)
                    // puts the marker at the end of its last line, not at the
                    // start of one: split there. The marker is unique per
                    // command, so it cannot match real output.
                    if let Some(index) = line.find(marker.as_str()) {
                        let (output, rest) = line.split_at(index);
                        if !output.is_empty() {
                            capture.push(output);
                        }
                        let report = rest[marker.len()..].trim_end_matches(['\n', '\r']);
                        let (code, pwd) = report.split_once('|').unwrap_or((report, ""));
                        let pwd = (!pwd.is_empty()).then(|| PathBuf::from(pwd));
                        return Ok((code.trim().parse::<i32>().unwrap_or(-1), pwd));
                    }

                    capture.push(&line);
                }
            })
            .await;

        match result {
            Ok(Ok((exit_code, pwd))) => {
                // The OS answer wins: the shell controls `$PWD` (and even
                // `echo`), so its own report is only the fallback.
                self.dir = match (self.proc.cwd(), pwd) {
                    (Some(os), _) => ShellDir::Known(os),
                    (None, Some(reported)) => ShellDir::Known(reported),
                    (None, None) => ShellDir::Unknown,
                };
                Ok(CommandOutput {
                    captured: capture.finish(),
                    exit_code,
                    timed_out: false,
                })
            }
            Ok(Err(e)) => {
                // Close (and drop) any partial spill file.
                if let Some(spill) = capture.finish().spill
                    && spill.temporary
                {
                    let _ = std::fs::remove_file(&spill.path);
                }
                Err(e)
            }
            Err(_) => {
                // Kill the process to free resources; session will be recreated.
                // The partial capture survives and is returned to the caller:
                // a timeout is a labeled partial, not a hard failure.
                self.proc.kill().await;
                Ok(CommandOutput {
                    captured: capture.finish(),
                    exit_code: -1,
                    timed_out: true,
                })
            }
        }
    }

    fn is_alive(&mut self) -> bool {
        self.proc.is_alive()
    }

    /// Whether the shell may have left the directory it was launched in. A
    /// fresh shell has not; an unknown directory may have.
    fn drifted(&self) -> bool {
        match &self.dir {
            ShellDir::Fresh => false,
            ShellDir::Known(dir) => canonical_dir(dir) != canonical_dir(&self.launch.cwd),
            ShellDir::Unknown => true,
        }
    }

    pub async fn kill(&mut self) {
        self.proc.kill().await;
    }

    /// Synchronous kill for use in app shutdown hooks where async is unavailable.
    pub fn kill_sync(&mut self) {
        if self.is_alive() {
            self.proc.start_kill();
        }
    }

    fn make_marker(label: &str) -> String {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);

        let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();

        format!(
            "__CHATSHELL_{}_{:x}_{}_{}__",
            label,
            nanos,
            std::process::id(),
            seq
        )
    }
}

impl<P: ShellProcess> Drop for BashSession<P> {
    fn drop(&mut self) {
        if self.is_alive() {
            self.proc.start_kill();
        }
    }
}

// ---------------------------------------------------------------------------
// BashTool
// ---------------------------------------------------------------------------

/// Arguments for the bash tool
#[derive(Debug, Clone, Default, Deserialize)]
pub struct BashArgs {
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub timeout: Option<u64>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub workdir: Option<String>,
    /// Declared network need (read by the permission gate, see
    /// [`crate::shell_request`]); the tool itself ignores it.
    #[serde(default)]
    pub network: Option<Value>,
    /// `"outside"`: run outside the sandbox (gate-decided).
    #[serde(default)]
    pub sandbox: Option<String>,
    #[serde(default)]
    pub justification: Option<String>,
    #[serde(default)]
    pub suggested_rule: Option<Value>,
}

#[derive(Debug, thiserror::Error)]
#[error("Bash error: {0}")]
pub struct BashError(String);

/// Persistent-session bash tool.
///
/// Environment variables and working directory survive across calls.
/// The session is created lazily and recreated automatically on failure.
fn default_fs() -> std::sync::Arc<dyn Fs> {
    std::sync::Arc::new(StdFs)
}

#[derive(Clone, Serialize, Deserialize)]
pub struct BashTool<S: ShellSpawner = TokioSpawner> {
    #[serde(skip_serializing_if = "Option::is_none")]
    default_cwd: Option<String>,
    #[serde(skip)]
    spawner: S,
    #[serde(skip)]
    session: SharedSession<S>,
    #[serde(skip)]
    temp_files: TempFileList,
    #[serde(skip)]
    abort_notify: Option<Arc<tokio::sync::Notify>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    project_root: Option<PathBuf>,
    #[serde(skip, default = "default_fs")]
    fs: std::sync::Arc<dyn Fs>,
    /// `Some`: the session environment follows this policy over
    /// [`crate::login_env::source_env`]. `None`: the host environment is
    /// inherited unchanged (tests, embedders without a policy).
    #[serde(skip)]
    env_policy: Option<shell_env::EnvPolicy>,
    /// OS sandbox for the session; `None` runs unconfined.
    #[serde(skip)]
    sandbox: Option<BashSandbox>,
    /// Where output past the inline cap streams to.
    #[serde(skip, default = "SpillTarget::temp")]
    spill: SpillTarget,
    /// The shell this tool runs (bash, or PowerShell on Windows).
    #[serde(skip)]
    shell: ShellProfile,
}

impl<S: ShellSpawner> fmt::Debug for BashTool<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BashTool")
            .field("default_cwd", &self.default_cwd)
            .finish()
    }
}

impl<S: ShellSpawner + Default> Default for BashTool<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: ShellSpawner + Default> BashTool<S> {
    pub fn new() -> Self {
        Self {
            default_cwd: None,
            spawner: S::default(),
            session: Arc::new(TokioMutex::new(SessionSlot::default())),
            temp_files: Arc::new(Mutex::new(Vec::new())),
            abort_notify: None,
            project_root: None,
            fs: std::sync::Arc::new(StdFs),
            env_policy: None,
            sandbox: None,
            spill: SpillTarget::temp(),
            shell: ShellProfile::Bash,
        }
    }

    pub fn with_working_directory(cwd: String) -> Self {
        Self {
            default_cwd: Some(cwd),
            ..Self::new()
        }
    }

    pub fn with_session(session: SharedSession<S>, cwd: Option<String>) -> Self {
        Self {
            default_cwd: cwd,
            session,
            ..Self::new()
        }
    }

    /// Route temp-file spill and cleanup through a custom [`Fs`].
    pub fn with_fs(mut self, fs: std::sync::Arc<dyn Fs>) -> Self {
        self.fs = fs;
        self
    }

    /// Minimize the session environment: the allowlist plus `passthrough`
    /// ([`shell_env::EnvMode::Strict`]).
    pub fn with_env_passthrough(self, passthrough: Vec<String>) -> Self {
        self.with_env_policy(shell_env::EnvPolicy::strict(passthrough))
    }

    /// Build the session environment with `policy`.
    pub fn with_env_policy(mut self, policy: shell_env::EnvPolicy) -> Self {
        self.env_policy = Some(policy);
        self
    }

    /// Passthrough names for the withheld-variable hint (Strict mode only:
    /// the inherited environment withholds nothing a hint could fix).
    fn strict_passthrough(&self) -> Option<&Vec<String>> {
        self.env_policy
            .as_ref()
            .filter(|policy| policy.mode == shell_env::EnvMode::Strict)
            .map(|policy| &policy.passthrough)
    }

    /// Secret values to mask in this tool's output: secret variables of the
    /// environment commands receive, plus values from the project's dotenv
    /// files and `~/.npmrc` (INV-CX-4).
    fn mask_set(&self) -> crate::secret_mask::MaskSet {
        let source = crate::login_env::source_env();
        let env = match &self.env_policy {
            Some(policy) => policy.build(&source),
            None => source,
        };
        let mut set = crate::secret_mask::MaskSet::from_env(&env);
        let root = self
            .project_root
            .clone()
            .or_else(|| self.default_cwd.as_ref().map(PathBuf::from));
        let home = dirs::home_dir();
        set.extend(&crate::secret_mask::config_file_values(
            root.as_deref(),
            home.as_deref(),
        ));
        set
    }

    /// Stream output past the inline cap to `target` (default: the temp
    /// directory, cleaned up at the end of the generation).
    pub fn with_spill_target(mut self, target: SpillTarget) -> Self {
        self.spill = target;
        self
    }

    /// Run `shell` instead of bash (PowerShell on Windows, ADR 11).
    pub fn with_shell(mut self, shell: ShellProfile) -> Self {
        self.shell = shell;
        self
    }

    /// Run the session inside the OS sandbox.
    pub fn with_sandbox(mut self, sandbox: BashSandbox) -> Self {
        self.sandbox = Some(sandbox);
        self
    }

    pub fn with_project_root(mut self, root: PathBuf) -> Self {
        self.project_root = Some(root);
        self
    }

    /// Set a shared temp file tracker (call before the tool is consumed by the agent builder).
    pub fn with_temp_file_tracker(mut self, tracker: TempFileList) -> Self {
        self.temp_files = tracker;
        self
    }

    /// Set the abort notification handle for cooperative cancellation.
    pub fn with_abort_notify(mut self, notify: Arc<tokio::sync::Notify>) -> Self {
        self.abort_notify = Some(notify);
        self
    }

    pub fn session_handle(&self) -> SharedSession<S> {
        self.session.clone()
    }

    #[allow(dead_code)]
    pub fn temp_files_handle(&self) -> TempFileList {
        self.temp_files.clone()
    }

    /// The session's launch directory: the host's working directory (the
    /// desktop passes the workspace, else the conversation scratch), else
    /// the sandbox scratch. Home is a last resort for hosts that give
    /// neither; it is never a writable root.
    pub(crate) fn resolve_cwd(&self) -> String {
        self.default_cwd
            .clone()
            .or_else(|| {
                self.sandbox
                    .as_ref()
                    .map(|sandbox| sandbox.scratch_dir.to_string_lossy().to_string())
            })
            .or_else(|| dirs::home_dir().map(|p| p.to_string_lossy().to_string()))
            .unwrap_or_else(|| ".".to_string())
    }

    /// The directory a call ran in, for placing relative paths in its
    /// output: an absolute `workdir`, else `workdir` joined onto the shell's
    /// directory before the call (the launch directory for a fresh or
    /// unknown one).
    fn command_dir(&self, workdir: Option<&str>, shell_dir: &ShellDir) -> PathBuf {
        let base = match shell_dir {
            ShellDir::Known(dir) => dir.clone(),
            ShellDir::Fresh | ShellDir::Unknown => PathBuf::from(self.resolve_cwd()),
        };
        match workdir {
            Some(w) => base.join(w),
            None => base,
        }
    }

    /// Directories a relative write target of this call may resolve
    /// against (ADR 09 FA-5): the call's cwd from the launch directory and
    /// from the shell's current directory (`$HOME` standing in when that is
    /// unknown), and `$HOME` when the command itself changes directory.
    fn write_check_dirs(
        &self,
        command: &str,
        workdir: Option<&str>,
        shell_dir: &ShellDir,
    ) -> Vec<PathBuf> {
        let launch = PathBuf::from(self.resolve_cwd());
        let mut bases = vec![launch];
        match shell_dir {
            ShellDir::Fresh => {}
            ShellDir::Known(dir) => bases.push(dir.clone()),
            ShellDir::Unknown => bases.extend(dirs::home_dir()),
        }
        let mut dirs: Vec<PathBuf> = Vec::new();
        for base in bases {
            let dir = match workdir {
                Some(w) if std::path::Path::new(w).is_absolute() => PathBuf::from(w),
                Some(w) => base.join(w),
                None => base,
            };
            if !dirs.contains(&dir) {
                dirs.push(dir);
            }
        }
        if shell_dialect::changes_directory(self.shell.dialect(), command)
            && let Some(home) = dirs::home_dir()
            && !dirs.contains(&home)
        {
            dirs.push(home);
        }
        dirs
    }

    /// The classifier warning to prefix the output with: in a jail, the
    /// contained redirects the gate absorbed carry none (ADR 09 §1, the
    /// same predicate the gate evaluates).
    fn output_warning(
        &self,
        command: &str,
        classification: &CommandClassification,
        workdir: Option<&str>,
        drifted: bool,
    ) -> Option<String> {
        let SecurityVerdict::Warn(message) = &classification.verdict else {
            return None;
        };
        let Some(sandbox) = self.sandbox.as_ref().filter(|s| s.backend.is_some()) else {
            return Some(message.clone());
        };
        let launch = PathBuf::from(self.resolve_cwd());
        let scope = bash_security::AbsorbScope {
            sandboxed: true,
            roots: vec![launch.clone(), sandbox.scratch_dir.clone()],
            cwd: bash_security::BashCwd::new(workdir, Some(&launch), drifted),
        };
        shell_dialect::effective_warning(self.shell.dialect(), command, classification, &scope)
    }

    /// Ensure `*guard` contains a live session, creating one if needed.
    async fn ensure_session(
        &self,
        slot: &mut Option<BashSession<S::Shell>>,
        launch: &SpawnSpec,
    ) -> Result<(), BashError> {
        if let Some(ref mut s) = *slot {
            if s.is_alive() && s.launch == *launch {
                return Ok(());
            }
            if s.is_alive() {
                tracing::info!("🖥️ [bash] Launch settings changed, restarting session");
                s.kill().await;
            } else {
                tracing::warn!("🖥️ [bash] Session died, creating a new one");
            }
            *slot = None;
        }

        tracing::info!(
            "🖥️ [bash] Starting persistent session in: {} (program {})",
            launch.cwd.display(),
            launch.program
        );
        *slot = Some(BashSession::new(&self.spawner, launch.clone()).await?);
        // A fresh shell starts in its launch directory.
        self.publish_drift(slot.as_ref());
        Ok(())
    }

    /// Share the session's drift state with the permission gate (ADR 09:
    /// relative write targets are placed only while the shell is in its
    /// launch directory). No session means a fresh one will start there.
    fn publish_drift(&self, session: Option<&BashSession<S::Shell>>) {
        if let Some(sandbox) = &self.sandbox {
            sandbox
                .cwd_drifted
                .store(session.is_some_and(BashSession::drifted), Ordering::SeqCst);
        }
    }

    /// Whether commands run inside an OS sandbox.
    fn jailed(&self) -> bool {
        self.sandbox
            .as_ref()
            .is_some_and(|sandbox| sandbox.backend.is_some())
    }

    /// `description` plus the sandbox guidance when commands are jailed:
    /// what the jail allows and how to ask for more (the `network` and
    /// `sandbox` parameters exist only then).
    fn with_sandbox_guidance(&self, description: String) -> String {
        match &self.sandbox {
            Some(sandbox) if sandbox.backend.is_some() => format!(
                "{description}\n{}",
                shell_request::sandbox_guidance(sandbox.network_allowed.load(Ordering::SeqCst))
            ),
            _ => description,
        }
    }

    #[cfg(test)]
    fn check_dangerous(command: &str) -> Option<&'static str> {
        bash_security::check_dangerous(command)
    }

    /// Delete all temp files tracked by the given handle.
    pub fn cleanup_temp_files(handle: &TempFileList) {
        if let Ok(mut files) = handle.lock() {
            for path in files.drain(..) {
                if let Err(e) = StdFs.remove_file(&path) {
                    tracing::debug!(
                        "🧹 [bash] Failed to clean temp file {}: {}",
                        path.display(),
                        e
                    );
                }
            }
        }
    }
}

impl<S: ShellSpawner + Default> Tool for BashTool<S> {
    const NAME: &'static str = "bash";

    type Error = BashError;
    type Args = BashArgs;
    type Output = String;

    /// The message reaches the model: rig's default shows only "the tool
    /// failed" for a non-rig error, hiding blocked commands, refused write
    /// targets and sessions that could not start.
    fn map_error(&self, error: Self::Error) -> rig::tool::ToolExecutionError {
        tracing::warn!("🖥️ [bash] Tool error: {}", error.0);
        rig::tool::ToolExecutionError::other(error.0)
    }

    fn description(&self) -> String {
        let cwd_note = if let Some(ref dir) = self.default_cwd {
            format!(" The session starts in: {}.", dir)
        } else {
            String::new()
        };
        if let ShellProfile::PowerShell { edition, .. } = &self.shell {
            let jailed = self
                .sandbox
                .as_ref()
                .is_some_and(|sandbox| sandbox.backend.is_some());
            let base =
                powershell_description(&self.shell.display_name(), *edition, jailed, &cwd_note);
            return self.with_sandbox_guidance(base);
        }
        let shell = match &self.shell {
            ShellProfile::Zsh => "zsh",
            _ => "bash",
        };
        let zsh_note = if matches!(self.shell, ShellProfile::Zsh) {
            " Commands run in zsh (started with -f, so no startup files), not bash: \
             write zsh syntax, and prefer plain POSIX constructs; zsh glob qualifiers, \
             =command expansion, parameter flags and setopt always need approval."
        } else {
            ""
        };
        self.with_sandbox_guidance(format!(
            "Execute a {shell} command in a persistent session. \
                 Environment variables and working directory persist between calls. \
                 Use `cd` to change directories. \
                 Returns combined stdout and stderr. \
                 Always prefer non-interactive commands (avoid commands that require user input).{zsh_note}{cwd_note}"
        ))
    }

    fn parameters(&self) -> serde_json::Value {
        let mut schema = json!({
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": match self.shell.dialect() {
                        crate::shell_dialect::ShellDialect::PowerShell(_) => {
                            "The PowerShell command to execute"
                        }
                        crate::shell_dialect::ShellDialect::Zsh => "The zsh command to execute",
                        crate::shell_dialect::ShellDialect::Bash => "The bash command to execute",
                    }
                },
                "timeout": {
                    "type": "number",
                    "description": "Timeout in seconds (default: 120, max: 600)"
                },
                "description": {
                    "type": "string",
                    "description": "A concise (5-10 word) human-readable description of what the command does"
                },
                "workdir": {
                    "type": "string",
                    "description": if self.shell.dialect().is_powershell() {
                        "Working directory to run this command in. The session's directory is not changed."
                    } else {
                        "Working directory to run this command in. The command runs in a sub-shell so the session's cwd is not changed."
                    }
                }
            },
            "required": ["command"]
        });
        if self.jailed() {
            let properties = schema["properties"].as_object_mut().expect("object schema");
            properties.insert(
                shell_request::NETWORK_ARG.to_string(),
                json!({
                    "type": "boolean",
                    "description": "Set to true when this command needs network access (package installs, git over HTTPS, cloud or vendor CLIs, API calls). The user or the reviewer approves it."
                }),
            );
            properties.insert(
                shell_request::SANDBOX_ARG.to_string(),
                json!({
                    "type": "string",
                    "enum": [shell_request::SANDBOX_OUTSIDE],
                    "description": "Set to \"outside\" only when this command cannot work inside the sandbox (GUI apps, system settings, programs that cannot start in it). The user or the reviewer approves it for this one run."
                }),
            );
            properties.insert(
                shell_request::JUSTIFICATION_ARG.to_string(),
                json!({
                    "type": "string",
                    "description": "With network or sandbox: one sentence the user reads, saying why this command needs it, e.g. \"Fetch the PR list from GitHub\"."
                }),
            );
            properties.insert(
                shell_request::SUGGESTED_RULE_ARG.to_string(),
                json!({
                    "type": "array",
                    "items": { "type": "string" },
                    "description": "Optional command prefix the user may save as a rule, e.g. [\"gh\", \"pr\"]. Never a shell, interpreter, or package runner on its own."
                }),
            );
        }
        schema
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        tracing::info!(
            "🔧 [tool-call] bash: command={:?} timeout={:?} description={:?} workdir={:?}",
            args.command,
            args.timeout,
            args.description,
            args.workdir
        );

        let mut slot = self.session.lock().await;

        let command = args
            .command
            .as_deref()
            .filter(|c| !c.is_empty())
            .ok_or_else(|| BashError("No command provided".into()))?;

        // --- security checks (dangerous patterns + compound analysis + injection) ---
        // Memoized: the approval gate classified this exact command a moment
        // ago, so the pipeline does not run twice per call.
        let dialect = self.shell.dialect();
        let classification = shell_dialect::classify_command(dialect, command);
        if let SecurityVerdict::Block(msg) = &classification.verdict {
            tracing::warn!("🛡️ [bash] Command blocked: {}", command);
            return Err(BashError(msg.clone()));
        }
        if dialect.is_powershell() {
            return self
                .call_powershell(&mut slot, command, &args, &classification)
                .await;
        }
        let guard = &mut slot.bash;
        let shell_dir = guard.as_ref().map_or(ShellDir::Fresh, |s| s.dir.clone());
        let drifted = guard.as_ref().is_some_and(|s| s.drifted());
        let security_warning =
            self.output_warning(command, &classification, args.workdir.as_deref(), drifted);
        if let Some(msg) = &security_warning {
            tracing::warn!("🛡️ [bash] Security warning: {} — {}", msg, command);
        }

        // --- write-target blocklist (redirect targets + write commands),
        // against every directory the command may run in ---
        let check_dirs = self.write_check_dirs(command, args.workdir.as_deref(), &shell_dir);
        if let Err(msg) = shell_dialect::check_write_targets(dialect, command, &check_dirs) {
            tracing::warn!("🛡️ [bash] Write target blocked: {} — {}", msg, command);
            return Err(BashError(msg));
        }

        // Wrap in a sub-shell if workdir is specified so the session's cwd is unaffected
        let effective_command = if let Some(ref dir) = args.workdir {
            format!("(cd '{}' && {})", dir.replace('\'', "'\\''"), command)
        } else {
            command.to_string()
        };

        let timeout_secs = args.timeout.unwrap_or(DEFAULT_TIMEOUT_SECS).clamp(1, 600);
        let timeout = Duration::from_secs(timeout_secs);
        let warn_prefix = security_warning
            .as_ref()
            .map(|w| format!("{}\n", w))
            .unwrap_or_default();

        // --- per-execution delta authorized by the gate (auto mode) ---
        let delta = self
            .sandbox
            .as_ref()
            .and_then(|sandbox| sandbox.deltas.take(command, args.workdir.as_deref()));
        if delta.as_ref().is_some_and(|delta| delta.unsandboxed) {
            // Run-anyway on a sandbox denial: once, outside the sandbox,
            // in a throwaway session (the persistent one stays jailed).
            let spec = self.launch_spec(None, None)?.spec;
            let mut once: Option<BashSession<S::Shell>> =
                Some(BashSession::new(&self.spawner, spec).await?);
            let rerun = self.run_in(&mut once, &effective_command, timeout).await;
            if let Some(mut session) = once.take() {
                session.kill().await;
            }
            let notes = vec![NOTE_RAN_ONCE_OUTSIDE.to_string()];
            return Ok(self.render(rerun?, timeout_secs, &warn_prefix, &notes));
        }
        let delta = delta.filter(|_| {
            self.sandbox
                .as_ref()
                .is_some_and(|sandbox| sandbox.backend.is_some())
        });

        // --- ensure session (respawned when the launch config changed) ---
        let launch = self.launch_spec(self.sandbox.as_ref(), delta.as_ref())?;
        let mut notes: Vec<String> = launch.note.clone().into_iter().collect();
        if let Some(delta) = &delta {
            notes.push(note_delta(delta));
        }

        // A delta covers this one execution: it runs in a one-off jailed
        // shell carrying the session's directory and exports (CX-19), so
        // nothing started under the delta keeps the wider access and the
        // persistent session keeps its state.
        let result = match &delta {
            Some(_) => {
                self.run_one_off(guard, &launch.spec, &effective_command, timeout)
                    .await
            }
            None => {
                self.ensure_session(guard, &launch.spec).await?;
                self.run_in(guard, &effective_command, timeout).await
            }
        };
        self.publish_drift(guard.as_ref());
        let mut cmd = match result {
            Ok(cmd) => cmd,
            Err(e) => {
                // Mark the session dead so it gets recreated next time.
                if let Some(ref mut s) = *guard
                    && !s.is_alive()
                {
                    tracing::warn!("🖥️ [bash] Session dead after error, will recreate");
                    *guard = None;
                }
                return Err(e);
            }
        };

        // --- sandbox escalation ---
        if launch.sandboxed
            && !cmd.timed_out
            && cmd.exit_code != 0
            && let Some(sandbox) = &self.sandbox
            && let Some((kind, detail)) =
                detect_startup_failure(Some(cmd.exit_code), &cmd.captured.scan_text).or_else(|| {
                    detect_denial(
                        &cmd.captured.scan_text,
                        sandbox.network_allowed.load(Ordering::SeqCst)
                            || delta.as_ref().is_some_and(|delta| delta.network),
                    )
                })
        {
            // macOS privacy controls (and SIP) refuse the whole app with the
            // same EPERM a Seatbelt denial produces: when the host is refused
            // too, it was not the sandbox, and running outside it would fail
            // the same way. No card, no jail-denied marker; say so instead.
            let refused = (kind == EscalationKind::Filesystem)
                .then(|| {
                    let base = self.command_dir(args.workdir.as_deref(), &shell_dir);
                    host_refusal(&cmd.captured.scan_text, &base)
                })
                .flatten();
            if let Some(path) = refused {
                tracing::info!(
                    "🛡️ [bash] Not a sandbox denial: the host is refused {} too",
                    path.display()
                );
                notes.push(note_host_refused(&path));
            } else {
                tracing::info!("🛡️ [bash] Sandbox denial ({kind:?}): {detail}");
                let decision = match &sandbox.escalator {
                    Some(escalator) => Some(
                        escalator
                            .escalate(EscalationRequest {
                                command: command.to_string(),
                                kind,
                                detail,
                            })
                            .await,
                    ),
                    None => None,
                };
                match decision {
                    Some(EscalationDecision::RetryUnsandboxed) => {
                        let spec = self.launch_spec(None, None)?.spec;
                        let mut once: Option<BashSession<S::Shell>> =
                            Some(BashSession::new(&self.spawner, spec).await?);
                        let rerun = self.run_in(&mut once, &effective_command, timeout).await;
                        if let Some(mut session) = once.take() {
                            session.kill().await;
                        }
                        cmd = rerun?;
                        notes.push(NOTE_RETRIED_UNSANDBOXED.to_string());
                    }
                    Some(EscalationDecision::RetryWithNetwork) => {
                        let network = ExecutionDelta {
                            network: true,
                            ..ExecutionDelta::default()
                        };
                        let spec = self.launch_spec(Some(sandbox), Some(&network))?.spec;
                        cmd = self
                            .run_one_off(guard, &spec, &effective_command, timeout)
                            .await?;
                        self.publish_drift(guard.as_ref());
                        notes.push(NOTE_NETWORK_RULE_SAVED.to_string());
                    }
                    Some(EscalationDecision::AllowNetworkSession) => {
                        sandbox.network_allowed.store(true, Ordering::SeqCst);
                        let relaunch = self.launch()?;
                        // Carry the directory and exports into the
                        // relaunched session (CX-19).
                        let state = self.capture_state(guard).await;
                        self.ensure_session(guard, &relaunch.spec).await?;
                        if let Some(state) = &state {
                            self.restore_state(guard, state).await;
                        }
                        let rerun = self.run_in(guard, &effective_command, timeout).await;
                        self.publish_drift(guard.as_ref());
                        match rerun {
                            Ok(rerun) => cmd = rerun,
                            Err(e) => {
                                *guard = None;
                                return Err(e);
                            }
                        }
                        notes.push(if state.is_some() {
                            NOTE_NETWORK_ALLOWED_KEPT.to_string()
                        } else {
                            NOTE_NETWORK_ALLOWED.to_string()
                        });
                    }
                    Some(EscalationDecision::Deny) => notes.push(note_denied(kind, true)),
                    Some(EscalationDecision::Reported) => notes.push(note_reported(kind)),
                    None => notes.push(note_denied(kind, false)),
                }
            }
        }

        // --- withheld-variable hint (env minimization) ---
        if !cmd.timed_out
            && cmd.exit_code != 0
            && let Some(passthrough) = self.strict_passthrough()
            && let Some(hint) =
                shell_env::missing_variable_hint(&cmd.captured.scan_text, passthrough, |name| {
                    std::env::var(name).ok()
                })
        {
            notes.push(hint);
        }

        Ok(self.render(cmd, timeout_secs, &warn_prefix, &notes))
    }
}

/// How the tool will launch its session, and what to tell the model
/// about it.
struct Launch {
    spec: SpawnSpec,
    sandboxed: bool,
    note: Option<String>,
}

/// Marker line before a state report ([`BashTool::capture_state`]).
const STATE_MARKER: &str = "__CHATSHELL_SESSION_STATE__";
/// How long a state report or restore may take.
const STATE_TIMEOUT: Duration = Duration::from_secs(10);

/// A bash session's working directory and exported variables, as the
/// shell reported them (`export -p` output is shell code bash writes
/// itself, safe to read back into bash).
#[derive(Debug, Clone, PartialEq, Eq)]
struct SessionState {
    cwd: String,
    exports: String,
}

impl SessionState {
    fn parse(output: &str) -> Option<Self> {
        let rest = output.split_once(&format!("{STATE_MARKER}\n"))?.1;
        let (cwd, exports) = rest.split_once('\n').unwrap_or((rest, ""));
        if cwd.is_empty() {
            return None;
        }
        Some(SessionState {
            cwd: cwd.to_string(),
            exports: exports.to_string(),
        })
    }

    /// Shell code that applies this state: the exports (read-only names
    /// fail quietly), then `cd` into the directory.
    fn restore_script(&self) -> String {
        format!(
            "{{ {}\n}} >/dev/null 2>&1; cd -- '{}' 2>/dev/null; true",
            self.exports.trim_end(),
            self.cwd.replace('\'', "'\\''")
        )
    }
}

impl<S: ShellSpawner + Default> BashTool<S> {
    /// Launch spec for the session under the current settings.
    fn launch(&self) -> Result<Launch, BashError> {
        self.launch_spec(self.sandbox.as_ref(), None)
    }

    /// Launch spec with `sandbox` applied (`None`: unconfined, still with
    /// the minimized environment), widened by a per-execution `delta`.
    fn launch_spec(
        &self,
        sandbox: Option<&BashSandbox>,
        delta: Option<&ExecutionDelta>,
    ) -> Result<Launch, BashError> {
        // zsh starts with `-f`: no startup files (the captured environment
        // already holds what they export), so rc output and options never
        // reach the session.
        let (program, args) = match self.shell {
            ShellProfile::Zsh => ("zsh", vec!["-f".to_string()]),
            _ => ("bash", Vec::new()),
        };
        self.launch_spec_for(program, args, sandbox, delta)
    }

    /// [`Self::launch_spec`] for any program and arguments (the one-shot
    /// PowerShell driver launches a new process per command).
    fn launch_spec_for(
        &self,
        program: &str,
        args: Vec<String>,
        sandbox: Option<&BashSandbox>,
        delta: Option<&ExecutionDelta>,
    ) -> Result<Launch, BashError> {
        let cwd = self.resolve_cwd();
        let mut spec = SpawnSpec::new(program, &cwd);
        spec.args = args;
        if let Some(policy) = &self.env_policy {
            spec.env = Some(policy.build(&crate::login_env::source_env()));
        }
        let Some(sandbox) = sandbox else {
            return Ok(Launch {
                spec,
                sandboxed: false,
                note: None,
            });
        };
        let Some(backend) = &sandbox.backend else {
            return Ok(Launch {
                spec,
                sandboxed: false,
                note: Some(NOTE_SANDBOX_UNAVAILABLE.to_string()),
            });
        };
        std::fs::create_dir_all(&sandbox.scratch_dir).map_err(|e| {
            BashError(format!(
                "Sandbox could not start: cannot create scratch directory {}: {e}",
                sandbox.scratch_dir.display()
            ))
        })?;
        if let Some(env) = spec.env.as_mut() {
            // Temp files go to the scratch directory, which the jail can
            // write (`TEMP` / `TMP` are the Windows names).
            let names: &[&str] = if cfg!(windows) {
                &["TMPDIR", "TEMP", "TMP"]
            } else {
                &["TMPDIR"]
            };
            env.retain(|(name, _)| !names.iter().any(|n| n.eq_ignore_ascii_case(name)));
            for name in names {
                env.push((name.to_string(), sandbox.scratch_dir.display().to_string()));
            }
            // zsh ignores `TMPDIR` for here-documents and `=(...)`: it
            // writes them to files named `$TMPPREFIX<suffix>`, `/tmp/zsh...`
            // by default, which fails where `/tmp` is read-only.
            if !cfg!(windows) {
                env.retain(|(name, _)| name != "TMPPREFIX");
                let prefix = sandbox.scratch_dir.join("zsh");
                env.push(("TMPPREFIX".into(), prefix.display().to_string()));
            }
        }
        let mut policy = SandboxPolicy::for_bash(
            self.default_cwd.as_deref().map(std::path::Path::new),
            &sandbox.scratch_dir,
            sandbox.network_allowed.load(Ordering::SeqCst),
        );
        if let Some(delta) = delta {
            policy.allow_network |= delta.network;
            policy
                .writable_roots
                .extend(delta.writable_roots.iter().cloned());
        }
        let spec = sandbox::wrap(backend, &policy, spec)
            .map_err(|e| BashError(format!("Sandbox could not start: {e}")))?;
        Ok(Launch {
            spec,
            sandboxed: true,
            note: None,
        })
    }

    /// Run one command in `slot`'s session, honoring the abort signal
    /// (abort kills the session and empties the slot).
    /// Run `command` once in a throwaway shell launched with `spec` (a
    /// widened jail), seeded with the persistent session's directory and
    /// exported variables, then copy the directory and exports back into
    /// the persistent session (CX-19). Without a readable state the
    /// throwaway shell starts fresh and nothing is copied (INV-CX-8).
    async fn run_one_off(
        &self,
        guard: &mut Option<BashSession<S::Shell>>,
        spec: &SpawnSpec,
        command: &str,
        timeout: Duration,
    ) -> Result<CommandOutput, BashError> {
        let before = self.capture_state(guard).await;
        let mut once: Option<BashSession<S::Shell>> =
            Some(BashSession::new(&self.spawner, spec.clone()).await?);
        if let Some(state) = &before {
            self.restore_state(&mut once, state).await;
        }
        let result = self.run_in(&mut once, command, timeout).await;
        let after = match &result {
            Ok(_) => self.capture_state(&mut once).await,
            Err(_) => None,
        };
        if let Some(mut session) = once.take() {
            session.kill().await;
        }
        if let Some(state) = &after {
            let restored = match self.launch() {
                Ok(normal) => self.ensure_session(guard, &normal.spec).await.is_ok(),
                Err(_) => false,
            };
            if restored {
                self.restore_state(guard, state).await;
            }
        }
        result
    }

    /// The session's working directory and exported variables, read from
    /// the shell itself; `None` without a live session or when the report
    /// does not fit in memory.
    async fn capture_state(
        &self,
        slot: &mut Option<BashSession<S::Shell>>,
    ) -> Option<SessionState> {
        if !slot.as_mut().is_some_and(BashSession::is_alive) {
            return None;
        }
        let script = format!("printf '%s\\n%s\\n' '{STATE_MARKER}' \"$PWD\"; export -p");
        let output = self.run_in(slot, &script, STATE_TIMEOUT).await.ok()?;
        if output.exit_code != 0 || output.captured.spill.is_some() {
            return None;
        }
        SessionState::parse(&output.captured.scan_text)
    }

    /// Apply `state` to the session: its exports, then its directory.
    async fn restore_state(&self, slot: &mut Option<BashSession<S::Shell>>, state: &SessionState) {
        let script = state.restore_script();
        if let Err(err) = self.run_in(slot, &script, STATE_TIMEOUT).await {
            tracing::warn!("🖥️ [bash] Could not carry the session state over: {err}");
        }
    }

    async fn run_in(
        &self,
        slot: &mut Option<BashSession<S::Shell>>,
        command: &str,
        timeout: Duration,
    ) -> Result<CommandOutput, BashError> {
        let session = slot
            .as_mut()
            .ok_or_else(|| BashError("Session not started".into()))?;
        let spill = Some(self.spill.clone());
        let Some(abort) = &self.abort_notify else {
            return session.execute(command, timeout, spill).await;
        };
        let aborted = tokio::select! {
            biased;
            _ = abort.notified() => true,
            r = session.execute(command, timeout, spill) => return r,
        };
        debug_assert!(aborted);
        tracing::info!("🛑 [bash] Command aborted: generation was stopped");
        if let Some(mut s) = slot.take() {
            s.kill().await;
        }
        Err(BashError("Command aborted: generation was stopped.".into()))
    }

    /// One bash-tool call on Windows: one PowerShell process with the
    /// session's directory carried in (ADR 11 Decision 3).
    async fn call_powershell(
        &self,
        slot: &mut SessionSlot<S::Shell>,
        command: &str,
        args: &BashArgs,
        classification: &CommandClassification,
    ) -> Result<String, BashError> {
        let dialect = self.shell.dialect();
        let launch_dir = PathBuf::from(self.resolve_cwd());
        // A new launch directory (the workspace changed) starts over.
        if slot
            .powershell
            .as_ref()
            .is_some_and(|session| session.launch_dir != launch_dir)
        {
            slot.powershell = None;
        }
        let session = slot
            .powershell
            .get_or_insert_with(|| PsSession::new(launch_dir.clone()));
        let drifted = session.drifted();
        let workdir = args.workdir.as_deref();

        let security_warning = self.output_warning(command, classification, workdir, drifted);
        if let Some(msg) = &security_warning {
            tracing::warn!("🛡️ [bash] Security warning: {} — {}", msg, command);
        }
        let shell_dir = if drifted {
            ShellDir::Known(session.dir().to_path_buf())
        } else {
            ShellDir::Fresh
        };
        let check_dirs = self.write_check_dirs(command, workdir, &shell_dir);
        if let Err(msg) = shell_dialect::check_write_targets(dialect, command, &check_dirs) {
            tracing::warn!("🛡️ [bash] Write target blocked: {} — {}", msg, command);
            return Err(BashError(msg));
        }

        let timeout_secs = args.timeout.unwrap_or(DEFAULT_TIMEOUT_SECS).clamp(1, 600);
        let timeout = Duration::from_secs(timeout_secs);
        let warn_prefix = security_warning
            .as_ref()
            .map(|w| format!("{}\n", w))
            .unwrap_or_default();

        let delta = self
            .sandbox
            .as_ref()
            .and_then(|sandbox| sandbox.deltas.take(command, workdir));
        if delta.as_ref().is_some_and(|delta| delta.unsandboxed) {
            let (run, _) = self
                .run_powershell(session, command, workdir, None, None, timeout)
                .await?;
            let notes = vec![NOTE_RAN_ONCE_OUTSIDE.to_string()];
            self.publish_ps_drift(session);
            return Ok(self.render(run_output(run), timeout_secs, &warn_prefix, &notes));
        }
        let delta = delta.filter(|_| {
            self.sandbox
                .as_ref()
                .is_some_and(|sandbox| sandbox.backend.is_some())
        });

        let (mut run, launch) = self
            .run_powershell(
                session,
                command,
                workdir,
                self.sandbox.as_ref(),
                delta.as_ref(),
                timeout,
            )
            .await?;
        let mut notes: Vec<String> = launch.note.into_iter().collect();
        if let Some(delta) = &delta {
            notes.push(powershell_note_delta(delta));
        }

        // --- sandbox escalation ---
        if launch.sandboxed
            && !run.timed_out
            && run.exit_code != 0
            && let Some(sandbox) = &self.sandbox
            && let Some((kind, detail)) =
                detect_startup_failure(run.process_code, &run.captured.scan_text).or_else(|| {
                    detect_denial(
                        &run.captured.scan_text,
                        sandbox.network_allowed.load(Ordering::SeqCst)
                            || delta.as_ref().is_some_and(|delta| delta.network),
                    )
                })
        {
            tracing::info!("🛡️ [bash] Sandbox denial ({kind:?}): {detail}");
            let decision = match &sandbox.escalator {
                Some(escalator) => Some(
                    escalator
                        .escalate(EscalationRequest {
                            command: command.to_string(),
                            kind,
                            detail,
                        })
                        .await,
                ),
                None => None,
            };
            match decision {
                Some(EscalationDecision::RetryUnsandboxed) => {
                    let (rerun, _) = self
                        .run_powershell(session, command, workdir, None, None, timeout)
                        .await?;
                    run = rerun;
                    notes.push(NOTE_RETRIED_UNSANDBOXED.to_string());
                }
                Some(EscalationDecision::RetryWithNetwork) => {
                    // Each PowerShell call is its own process: a network
                    // delta for the rerun is all a one-off run needs.
                    let network = ExecutionDelta {
                        network: true,
                        ..ExecutionDelta::default()
                    };
                    let (rerun, _) = self
                        .run_powershell(
                            session,
                            command,
                            workdir,
                            Some(sandbox),
                            Some(&network),
                            timeout,
                        )
                        .await?;
                    run = rerun;
                    notes.push(NOTE_NETWORK_RULE_SAVED.to_string());
                }
                Some(EscalationDecision::AllowNetworkSession) => {
                    sandbox.network_allowed.store(true, Ordering::SeqCst);
                    let (rerun, _) = self
                        .run_powershell(session, command, workdir, Some(sandbox), None, timeout)
                        .await?;
                    run = rerun;
                    notes.push(NOTE_NETWORK_ALLOWED_POWERSHELL.to_string());
                }
                Some(EscalationDecision::Deny) => notes.push(note_denied(kind, true)),
                Some(EscalationDecision::Reported) => notes.push(note_reported(kind)),
                None => notes.push(note_denied(kind, false)),
            }
        }
        self.publish_ps_drift(session);

        // --- withheld-variable hint (env minimization) ---
        if !run.timed_out
            && run.exit_code != 0
            && let Some(passthrough) = self.strict_passthrough()
            && let Some(hint) =
                shell_env::missing_variable_hint(&run.captured.scan_text, passthrough, |name| {
                    std::env::var(name).ok()
                })
        {
            notes.push(hint);
        }
        Ok(self.render(run_output(run), timeout_secs, &warn_prefix, &notes))
    }

    /// Run `command` once in a new PowerShell process under `sandbox`
    /// (widened by `delta`), then carry the directory it ended in and hold
    /// its process tree.
    async fn run_powershell(
        &self,
        session: &mut PsSession,
        command: &str,
        workdir: Option<&str>,
        sandbox: Option<&BashSandbox>,
        delta: Option<&ExecutionDelta>,
        timeout: Duration,
    ) -> Result<(PsRun, Launch), BashError> {
        let ShellProfile::PowerShell { program, .. } = &self.shell else {
            return Err(BashError("PowerShell is not this tool's shell".into()));
        };
        let work_dir = match sandbox {
            Some(sandbox) => sandbox.scratch_dir.join(".chatshell-pwsh"),
            None => std::env::temp_dir().join("chatshell-pwsh"),
        };
        std::fs::create_dir_all(&work_dir).map_err(|e| {
            BashError(format!(
                "Cannot create the command directory {}: {e}",
                work_dir.display()
            ))
        })?;
        let id = uuid::Uuid::now_v7().simple().to_string();
        let status = work_dir.join(format!("status-{id}.txt"));
        let launch_dir = session.launch_dir.clone();
        let script = powershell_driver::build_script(
            command,
            &ScriptPlan {
                carried: session.dir(),
                launch: &launch_dir,
                workdir,
                status: &status,
            },
        )
        .map_err(BashError)?;
        let (ps_args, script_file) = powershell_driver::launch_args(&script, &work_dir, &id)
            .map_err(|e| BashError(format!("Cannot prepare the command: {e}")))?;
        let launch =
            self.launch_spec_for(&program.display().to_string(), ps_args, sandbox, delta)?;
        let result = powershell_driver::run(
            &launch.spec,
            timeout,
            self.abort_notify.as_deref(),
            Some(self.spill.clone()),
            &status,
        )
        .await;
        if let Some(file) = script_file {
            let _ = std::fs::remove_file(file);
        }
        let (run, tree) = match result {
            Ok(done) => done,
            Err(RunError::Aborted) => {
                tracing::info!("🛑 [bash] Command aborted: generation was stopped");
                return Err(BashError("Command aborted: generation was stopped.".into()));
            }
            Err(RunError::Spawn(message)) => return Err(BashError(message)),
        };
        if workdir.is_none()
            && let Some(location) = run.status.as_ref().and_then(|s| s.location.clone())
        {
            session.carry(location);
        }
        if let Some(tree) = tree {
            hold_tree(session, tree);
        }
        Ok((run, launch))
    }

    /// Share the carried directory's drift with the permission gate.
    fn publish_ps_drift(&self, session: &PsSession) {
        if let Some(sandbox) = &self.sandbox {
            sandbox
                .cwd_drifted
                .store(session.drifted(), Ordering::SeqCst);
        }
    }

    /// Format a command result for the model.
    fn render(
        &self,
        cmd: CommandOutput,
        timeout_secs: u64,
        warn_prefix: &str,
        notes: &[String],
    ) -> String {
        tracing::info!(
            "🔧 [tool-result] bash: exit_code={} output_bytes={}",
            cmd.exit_code,
            cmd.captured.total_bytes
        );

        if let Some(spill) = &cmd.captured.spill
            && spill.temporary
            && let Ok(mut files) = self.temp_files.lock()
        {
            files.push(spill.path.clone());
        }
        let file_notice = spill_notice(&cmd.captured);
        let mask = self.mask_set();
        if let Some(spill) = &cmd.captured.spill {
            mask_file(&spill.path, &mask);
        }
        let masked = mask.apply(cmd.captured.inline.as_str());
        let text: &str = &masked;
        let notes_prefix: String = notes.iter().map(|note| format!("{note}\n")).collect();
        let warn_prefix = format!("{warn_prefix}{notes_prefix}");

        if cmd.timed_out {
            let timeout_note = if self.shell.dialect().is_powershell() {
                format!(
                    "[command timed out after {}s — its processes were stopped; \
                     partial output below]\n",
                    timeout_secs
                )
            } else {
                // The shell leads its own process group, which is killed
                // with it (see `TokioShell::start_kill`).
                format!(
                    "[command timed out after {}s — its processes were stopped and \
                     the session was reset; partial output below]\n",
                    timeout_secs
                )
            };
            return format!("{warn_prefix}{timeout_note}{text}{file_notice}");
        }

        if cmd.exit_code == 0 {
            if text.is_empty() {
                format!("{warn_prefix}(no output)")
            } else {
                format!("{warn_prefix}{text}{file_notice}")
            }
        } else if text.is_empty() {
            format!("{warn_prefix}[exit code: {}]{file_notice}", cmd.exit_code)
        } else {
            format!(
                "{warn_prefix}[exit code: {}]\n{text}{file_notice}",
                cmd.exit_code
            )
        }
    }
}

/// Mask secret values in a spill file in place, so a later read of it
/// meets the same masking as the inline output.
fn mask_file(path: &std::path::Path, mask: &crate::secret_mask::MaskSet) {
    let Ok(content) = std::fs::read_to_string(path) else {
        return;
    };
    if let std::borrow::Cow::Owned(masked) = mask.apply(&content) {
        let _ = std::fs::write(path, masked);
    }
}

fn hold_tree(session: &mut PsSession, tree: ProcessTree) {
    session.hold(tree);
}

/// A PowerShell run as the shared renderer takes it.
fn run_output(run: PsRun) -> CommandOutput {
    CommandOutput {
        captured: run.captured,
        exit_code: run.exit_code,
        timed_out: run.timed_out,
    }
}

/// Result annotation: the command ran with a per-execution delta (the
/// PowerShell session keeps its directory; there is no shell to restart).
fn powershell_note_delta(delta: &ExecutionDelta) -> String {
    format!(
        "[auto mode: this command ran with {} for this one execution.]",
        delta.describe()
    )
}

/// Result annotation: the user allowed network for the session.
const NOTE_NETWORK_ALLOWED_POWERSHELL: &str = "[sandbox escalation: the user allowed network \
access for the rest of this session; the command ran again with it.]";

/// The tool description on Windows: the PowerShell profile (ADR 11
/// Decision 5).
fn powershell_description(
    shell: &str,
    edition: crate::shell_dialect::PsEdition,
    jailed: bool,
    cwd_note: &str,
) -> String {
    let chains = match edition {
        crate::shell_dialect::PsEdition::Core => {
            "`&&` and `||` chain commands on success and failure."
        }
        crate::shell_dialect::PsEdition::Desktop => {
            "This is Windows PowerShell 5.1: there is no `&&` or `||`; separate commands with `;` \
             and check `$?` or `$LASTEXITCODE` between them."
        }
    };
    let background = if jailed {
        "Commands run in a sandbox. Anything a command starts in the background (`Start-Process`, \
         `Start-Job`, a server) ends when that command ends, so start and use a server in the \
         same command. Programs built on MSYS2 or Cygwin (Git's `bash.exe`, `sh.exe`, and \
         `ssh.exe`, and Git operations that start them, such as `git fetch` over SSH) cannot \
         start inside the sandbox; prefer native tools."
    } else {
        ""
    };
    format!(
        "Execute a PowerShell command. The shell is {shell} on Windows: write PowerShell, not bash \
         (use `Get-ChildItem`, `Remove-Item`, `$env:NAME`; there is no `export`, `grep`, or `&` \
         at the end of a line). Each call runs in a new PowerShell process: the working \
         directory persists between calls (`Set-Location` carries over), but variables, \
         functions, and `$env:` changes do not. {chains} Quote paths that contain variables \
         (`\"$HOME\\.config\"`). Returns combined output and errors. Always prefer \
         non-interactive commands.\n\
         Windows safety rules:\n\
         - Do not compose destructive filesystem commands across shells. Do not enumerate paths \
         in PowerShell and then pass them to `cmd /c`, batch builtins, or another shell for \
         deletion or moving. Use one shell end-to-end, prefer native PowerShell cmdlets such as \
         `Remove-Item` / `Move-Item` with `-LiteralPath`, and avoid string-built shell commands \
         for file operations.\n\
         - Before any recursive delete or move, verify the resolved absolute target paths stay \
         within the intended workspace or explicitly named target directory. Never issue a \
         recursive delete or move against a computed path if the final target has not been \
         checked.\n\
         - When using `Start-Process` to launch a background helper or service, pass \
         `-WindowStyle Hidden` unless the user explicitly asked for a visible window.\n\
         {background}{cwd_note}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// rig shows the model only "the tool failed" for an unmapped error; a
    /// blocked command must say why.
    #[test]
    fn errors_reach_the_model_with_their_message() {
        use rig::tool::Tool as _;
        let tool: BashTool = BashTool::with_working_directory("/tmp".to_string());
        let err = tool.map_error(BashError("Write target blocked: .git/hooks".into()));
        assert_eq!(
            err.model_feedback(),
            Some("Write target blocked: .git/hooks")
        );
    }

    #[test]
    fn declared_request_parameters_and_guidance_exist_only_in_a_jail() {
        let bare: BashTool = BashTool::with_working_directory("/tmp".to_string());
        let schema = bare.parameters();
        assert!(schema["properties"].get("network").is_none());
        assert!(!bare.description().contains("Sandbox:"));

        let jailed: BashTool = BashTool::with_working_directory("/tmp".to_string()).with_sandbox(
            crate::tools::bash_sandbox::BashSandbox {
                backend: Some(sandbox::SandboxBackend::Seatbelt),
                scratch_dir: std::env::temp_dir(),
                network_allowed: Arc::new(std::sync::atomic::AtomicBool::new(false)),
                escalator: None,
                deltas: Default::default(),
                cwd_drifted: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            },
        );
        let schema = jailed.parameters();
        for name in ["network", "sandbox", "justification", "suggested_rule"] {
            assert!(schema["properties"].get(name).is_some(), "{name}");
        }
        assert_eq!(schema["properties"]["sandbox"]["enum"], json!(["outside"]));
        assert_eq!(schema["required"], json!(["command"]));
        let description = jailed.description();
        assert!(description.contains("network: true"), "{description}");
        assert!(
            description.contains("Could not resolve host"),
            "{description}"
        );
    }

    #[test]
    fn declared_request_arguments_deserialize() {
        let args: BashArgs = serde_json::from_value(json!({
            "command": "gh pr list",
            "network": true,
            "sandbox": "outside",
            "justification": "List PRs",
            "suggested_rule": ["gh", "pr"],
        }))
        .unwrap();
        assert_eq!(args.sandbox.as_deref(), Some("outside"));
        assert_eq!(args.justification.as_deref(), Some("List PRs"));
    }

    #[cfg(unix)]
    fn failing_launcher(script: &str) -> SpawnSpec {
        SpawnSpec {
            program: "/bin/sh".into(),
            args: vec!["-c".into(), script.into()],
            cwd: std::env::temp_dir(),
            env: None,
        }
    }

    /// A timeout ends what the command started, not only the shell: the
    /// shell leads its own process group, and descendants that left the
    /// group (`setsid`) are found by parent pid (macOS and Linux).
    #[cfg(unix)]
    #[tokio::test]
    async fn a_timeout_kills_the_commands_children() {
        let dir = tempfile::tempdir().unwrap();
        let tool =
            BashTool::<TokioSpawner>::with_working_directory(dir.path().display().to_string());
        let command = "sh -c 'echo $$ > child.pid; exec sleep 60' & \
                       perl -e 'use POSIX; POSIX::setsid(); open my $f, \">\", \"sid.pid\"; \
                       print $f $$; close $f; exec \"sleep\", \"60\"' & \
                       sleep 60";
        let args: BashArgs =
            serde_json::from_value(serde_json::json!({ "command": command, "timeout": 2 }))
                .unwrap();
        let out = tool
            .call(&mut rig::tool::ToolContext::default(), args)
            .await
            .unwrap_or_else(|e| format!("ERR {e}"));
        assert!(out.contains("timed out"), "{out}");
        assert!(out.contains("its processes were stopped"), "{out}");
        std::thread::sleep(Duration::from_millis(500));
        for file in ["child.pid", "sid.pid"] {
            let text = std::fs::read_to_string(dir.path().join(file))
                .unwrap_or_else(|e| panic!("{file}: {e}"));
            let pid: i32 = text.trim().parse().unwrap();
            let alive = unsafe { libc::kill(pid, 0) == 0 };
            if alive {
                unsafe { libc::kill(pid, libc::SIGKILL) };
            }
            assert!(!alive, "{file}: {pid} outlived the timeout");
        }
    }

    // Spawns bash (macOS and Linux; Windows runs PowerShell).
    #[cfg(unix)]
    #[tokio::test]
    async fn launcher_failure_reports_status_and_stderr() {
        let err = BashSession::new(
            &TokioSpawner,
            failing_launcher("echo 'bwrap: Creating new namespace failed' >&2; exit 3"),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("exit status 3: bwrap: Creating new namespace failed"),
            "{err}"
        );
    }

    // Spawns bash (macOS and Linux; Windows runs PowerShell).
    #[cfg(unix)]
    #[tokio::test]
    async fn chatty_launcher_does_not_block_and_keeps_the_tail() {
        let err = BashSession::new(
            &TokioSpawner,
            failing_launcher(
                "i=0; while [ $i -lt 4000 ]; do echo noise-line-$i >&2; i=$((i+1)); done; \
                 echo final-reason >&2; exit 1",
            ),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(err.contains("final-reason"), "{err}");
        assert!(!err.contains("noise-line-0 "), "{err}");
        assert!(err.len() < 1200, "report not bounded: {} bytes", err.len());
    }

    // Spawns bash (macOS and Linux; Windows runs PowerShell).
    #[cfg(unix)]
    #[tokio::test]
    async fn launcher_report_strips_terminal_escapes() {
        let err = BashSession::new(
            &TokioSpawner,
            failing_launcher("printf 'bad\\033[2Jthing\\n' >&2; exit 2"),
        )
        .await
        .unwrap_err()
        .to_string();
        assert!(!err.contains('\u{1b}'), "{err:?}");
        assert!(err.contains("exit status 2: bad [2Jthing"), "{err:?}");
    }

    #[test]
    fn test_bash_tool_creation() {
        let tool: BashTool = BashTool::new();
        assert_eq!(<BashTool as Tool>::NAME, "bash");
        let _ = tool;
    }

    #[test]
    fn test_bash_args_command_only() {
        let args: BashArgs = serde_json::from_str(r#"{"command": "echo hello"}"#).unwrap();
        assert_eq!(args.command, Some("echo hello".to_string()));
        assert_eq!(args.timeout, None);
    }

    #[test]
    fn test_bash_args_with_timeout() {
        let args: BashArgs =
            serde_json::from_str(r#"{"command": "sleep 5", "timeout": 10}"#).unwrap();
        assert_eq!(args.command, Some("sleep 5".to_string()));
        assert_eq!(args.timeout, Some(10));
    }

    #[test]
    fn test_bash_args_with_description() {
        let args: BashArgs = serde_json::from_str(
            r#"{"command": "ls -la", "description": "List directory contents"}"#,
        )
        .unwrap();
        assert_eq!(args.command, Some("ls -la".to_string()));
        assert_eq!(
            args.description,
            Some("List directory contents".to_string())
        );
    }

    #[test]
    fn test_dangerous_command_detection() {
        // Root-targeting commands
        assert!(BashTool::<TokioSpawner>::check_dangerous("rm -rf /").is_some());
        assert!(BashTool::<TokioSpawner>::check_dangerous("rm -rf /*").is_some());
        assert!(BashTool::<TokioSpawner>::check_dangerous("rm -fr /").is_some());
        assert!(BashTool::<TokioSpawner>::check_dangerous("rm -rf / && echo done").is_some());
        assert!(BashTool::<TokioSpawner>::check_dangerous("chmod -R 777 /*").is_some());

        // Other dangerous patterns
        assert!(BashTool::<TokioSpawner>::check_dangerous("sudo mkfs.ext4 /dev/sda1").is_some());
        assert!(BashTool::<TokioSpawner>::check_dangerous(":(){:|:&};:").is_some());

        // Safe commands (specific paths, not root)
        assert!(BashTool::<TokioSpawner>::check_dangerous("echo hello").is_none());
        assert!(BashTool::<TokioSpawner>::check_dangerous("ls -la").is_none());
        assert!(BashTool::<TokioSpawner>::check_dangerous("rm -rf /tmp/mydir").is_none());
        assert!(BashTool::<TokioSpawner>::check_dangerous("rm -rf /var/log/old").is_none());
        assert!(BashTool::<TokioSpawner>::check_dangerous("rm file.txt").is_none());
        assert!(BashTool::<TokioSpawner>::check_dangerous("chmod -R 777 /tmp").is_none());
    }

    /// Driver tests against a real PowerShell (PS-3): `CHATSHELL_TEST_PWSH`,
    /// `pwsh` on `PATH`, or on Windows the platform's PowerShell (5.1 is
    /// always there). Skipped elsewhere when none exists.
    mod powershell {
        use super::*;
        use std::time::Instant;

        fn pwsh() -> Option<PathBuf> {
            if let Some(path) = std::env::var_os("CHATSHELL_TEST_PWSH") {
                return Some(PathBuf::from(path));
            }
            let path = std::env::var_os("PATH")?;
            std::env::split_paths(&path)
                .map(|dir| dir.join(if cfg!(windows) { "pwsh.exe" } else { "pwsh" }))
                .find(|candidate| candidate.is_file())
        }

        fn profile() -> Option<ShellProfile> {
            match pwsh() {
                Some(program) => Some(ShellProfile::PowerShell {
                    edition: crate::shell_resolver::edition_of(&program),
                    program,
                    version: None,
                }),
                None => crate::shell_resolver::platform_shell()
                    .filter(|shell| shell.dialect().is_powershell()),
            }
        }

        fn tool(dir: &std::path::Path) -> Option<BashTool> {
            Some(BashTool::with_working_directory(dir.display().to_string()).with_shell(profile()?))
        }

        async fn run(tool: &BashTool, command: &str) -> String {
            run_with(tool, json!({ "command": command, "timeout": 60 })).await
        }

        async fn run_with(tool: &BashTool, args: serde_json::Value) -> String {
            let args: BashArgs = serde_json::from_value(args).unwrap();
            match tool
                .call(&mut rig::tool::ToolContext::default(), args)
                .await
            {
                Ok(out) => out,
                Err(e) => format!("ERR {e}"),
            }
        }

        /// A pid written by the command (5.1's `Out-File` may add a BOM).
        fn read_pid(path: &std::path::Path) -> String {
            let bytes = std::fs::read(path).unwrap();
            let text = String::from_utf8_lossy(&bytes);
            text.trim_matches(|c: char| !c.is_ascii_digit()).to_string()
        }

        #[cfg(unix)]
        fn alive(pid: &str) -> bool {
            let pid: i32 = pid.trim().parse().unwrap();
            unsafe { libc::kill(pid, 0) == 0 }
        }

        #[cfg(windows)]
        fn alive(pid: &str) -> bool {
            let output = std::process::Command::new("tasklist.exe")
                .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
                .output()
                .unwrap();
            let listed = format!("\"{pid}\"");
            String::from_utf8_lossy(&output.stdout)
                .lines()
                .any(|line| line.split(',').nth(1) == Some(listed.as_str()))
        }

        #[tokio::test]
        async fn an_incomplete_command_is_explained_and_a_silent_exit_is_not() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            let Some(ShellProfile::PowerShell { edition, .. }) = profile() else {
                return;
            };
            // PowerShell 7 rejects this without a message; 5.1 names it.
            let out = run(&tool, "if ($true) { Write-Output start").await;
            match edition {
                crate::shell_dialect::PsEdition::Core => {
                    assert!(out.contains("without running the command"), "{out}")
                }
                _ => assert!(out.contains("MissingEndCurlyBrace"), "{out}"),
            }
            assert!(!out.contains("start\n"), "{out}");
            // The script ran and chose to exit silently: no note.
            let out = run(&tool, "exit 1").await;
            assert!(!out.contains("without running the command"), "{out}");
        }

        /// A 60-second child process the command starts and records.
        #[cfg(windows)]
        const WINDOWS_CHILD: &str = "$p = Start-Process -FilePath ping.exe -ArgumentList '-n','60','127.0.0.1' -WindowStyle Hidden -PassThru; Set-Content -Path child.pid -Value $p.Id -Encoding ascii";

        #[cfg(windows)]
        #[tokio::test]
        async fn a_timeout_kills_the_whole_tree_on_windows() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            let out = run_with(
                &tool,
                json!({ "command": format!("{WINDOWS_CHILD}; Start-Sleep 60"), "timeout": 5 }),
            )
            .await;
            assert!(out.contains("timed out"), "{out}");
            let pid = read_pid(&dir.path().join("child.pid"));
            std::thread::sleep(Duration::from_millis(500));
            assert!(!alive(&pid), "child {pid} outlived the timeout");
        }

        #[cfg(windows)]
        #[tokio::test]
        async fn background_processes_live_until_kill_shell_on_windows() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            let out = run(&tool, WINDOWS_CHILD).await;
            let pid = read_pid(&dir.path().join("child.pid"));
            assert!(
                alive(&pid),
                "background process ended with its command: {out}"
            );
            let kill = crate::tools::KillShellTool::new(tool.session_handle()).for_powershell(true);
            kill.call(
                &mut rig::tool::ToolContext::default(),
                crate::tools::KillShellArgs {},
            )
            .await
            .unwrap();
            std::thread::sleep(Duration::from_millis(500));
            assert!(!alive(&pid), "background process {pid} survived kill_shell");
        }

        #[tokio::test]
        async fn the_directory_persists_and_variables_do_not() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            std::fs::create_dir(dir.path().join("sub")).unwrap();
            run(&tool, "Set-Location sub; $env:CHATSHELL_X = 'set'").await;
            let out = run(&tool, "(Get-Location).Path; \"x=[$env:CHATSHELL_X]\"").await;
            assert!(out.contains("sub"), "{out}");
            assert!(out.contains("x=[]"), "{out}");
            // `workdir` runs elsewhere without moving the session.
            std::fs::create_dir(dir.path().join("other")).unwrap();
            let out = run_with(
                &tool,
                json!({ "command": "(Get-Location).Path", "workdir": "../other" }),
            )
            .await;
            assert!(out.contains("other"), "{out}");
            let out = run(&tool, "(Get-Location).Path").await;
            assert!(out.trim_end().ends_with("sub"), "{out}");
        }

        #[tokio::test]
        async fn exit_codes_follow_natives_cmdlets_and_exit() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            let native = if cfg!(windows) {
                "cmd /c exit 3"
            } else {
                "sh -c 'exit 3'"
            };
            assert!(run(&tool, native).await.contains("[exit code: 3]"));
            let out = run(&tool, "Get-Item ./does-not-exist").await;
            assert!(out.contains("[exit code: 1]"), "{out}");
            assert!(!out.contains('\u{1b}'), "ANSI escapes leaked: {out:?}");
            assert!(run(&tool, "Write-Output ok").await.contains("ok"));
            std::fs::create_dir(dir.path().join("sub")).unwrap();
            let out = run(&tool, "Set-Location sub; exit 7").await;
            assert!(out.contains("[exit code: 7]"), "{out}");
            // `exit` skipped the trailer: the directory did not move.
            let out = run(&tool, "(Get-Location).Path").await;
            assert!(!out.trim_end().ends_with("sub"), "{out}");
            let out = run(&tool, "throw 'boom'").await;
            assert!(
                out.contains("boom") && out.contains("[exit code: 1]"),
                "{out}"
            );
        }

        #[tokio::test]
        async fn output_is_utf8_and_stdin_is_closed() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            let out = run(&tool, "Write-Output 'Grüße Ωμέγα ✓'").await;
            assert!(out.contains("Grüße Ωμέγα ✓"), "{out}");
            let started = Instant::now();
            let reader = if cfg!(windows) {
                "findstr x"
            } else {
                "/bin/cat"
            };
            run(&tool, reader).await;
            assert!(started.elapsed() < Duration::from_secs(20));
        }

        #[tokio::test]
        async fn a_vanished_directory_falls_back_to_the_launch_directory() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            std::fs::create_dir(dir.path().join("gone")).unwrap();
            run(&tool, "Set-Location gone").await;
            std::fs::remove_dir(dir.path().join("gone")).unwrap();
            let out = run(&tool, "Write-Output still-here").await;
            assert!(out.contains("no longer exists"), "{out}");
            assert!(out.contains("still-here"), "{out}");
        }

        #[tokio::test]
        async fn a_param_block_is_refused() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            let out = run(&tool, "param($x)\nWrite-Output $x").await;
            assert!(out.contains("param() block"), "{out}");
        }

        #[cfg(unix)]
        #[tokio::test]
        async fn a_grandchild_holding_the_pipe_does_not_block_completion() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            let started = Instant::now();
            let out = run(&tool, "sh -c 'sleep 30 & echo started'").await;
            assert!(out.contains("started"), "{out}");
            assert!(
                started.elapsed() < Duration::from_secs(15),
                "{:?}",
                started.elapsed()
            );
            // The sleeper is held, and `kill_shell` ends it.
            let session = tool.session_handle();
            assert!(session.lock().await.kill().await);
        }

        #[cfg(unix)]
        #[tokio::test]
        async fn a_timeout_kills_the_whole_tree() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            let out = run_with(
                &tool,
                json!({ "command": "sh -c 'echo $$ > child.pid; exec sleep 60'", "timeout": 3 }),
            )
            .await;
            assert!(out.contains("timed out"), "{out}");
            let pid = read_pid(&dir.path().join("child.pid"));
            std::thread::sleep(Duration::from_millis(300));
            assert!(!alive(&pid), "child {pid} outlived the timeout");
        }

        #[cfg(unix)]
        #[tokio::test]
        async fn background_processes_live_until_kill_shell() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            run(
                &tool,
                "sh -c 'sleep 60 > /dev/null 2>&1 & echo $! > bg.pid'",
            )
            .await;
            let pid = read_pid(&dir.path().join("bg.pid"));
            assert!(alive(&pid), "background process ended with its command");
            let kill = crate::tools::KillShellTool::new(tool.session_handle()).for_powershell(true);
            let out = kill
                .call(
                    &mut rig::tool::ToolContext::default(),
                    crate::tools::KillShellArgs {},
                )
                .await
                .unwrap();
            assert!(out.contains("PowerShell session reset"), "{out}");
            std::thread::sleep(Duration::from_millis(300));
            assert!(!alive(&pid), "background process {pid} survived kill_shell");
        }

        #[tokio::test]
        async fn long_scripts_run_from_a_file() {
            let dir = tempfile::tempdir().unwrap();
            let Some(tool) = tool(dir.path()) else { return };
            let padding = "#".repeat(40_000);
            let out = run(&tool, &format!("{padding}\nWrite-Output long-ok")).await;
            assert!(out.contains("long-ok"), "{out}");
        }
    }

    // Spawns bash (macOS and Linux; Windows runs PowerShell).
    #[cfg(unix)]
    #[tokio::test]
    async fn timeout_returns_partial_output() {
        let mut session = BashSession::new(&TokioSpawner, SpawnSpec::new("bash", "/tmp"))
            .await
            .unwrap();

        let out = session
            .execute(
                "echo partial-before-timeout; sleep 30",
                Duration::from_secs(1),
                None,
            )
            .await
            .unwrap();

        assert!(out.timed_out, "flagged as timed out");
        assert_eq!(out.exit_code, -1);
        assert!(
            out.captured.inline.contains("partial-before-timeout"),
            "partial capture survives: {:?}",
            out.captured.inline
        );
        assert!(!session.is_alive(), "session killed on timeout");
    }

    // Spawns bash, and zsh where it is installed (macOS and Linux).
    #[cfg(unix)]
    #[tokio::test]
    async fn an_unfinished_command_is_a_syntax_error_not_a_hang() {
        let shells: Vec<(&str, Vec<String>)> = std::iter::once(("bash", Vec::new()))
            .chain(
                std::process::Command::new("zsh")
                    .args(["-fc", "true"])
                    .status()
                    .is_ok_and(|s| s.success())
                    .then(|| ("zsh", vec!["-f".to_string()])),
            )
            .collect();
        for (shell, args) in shells {
            let mut spec = SpawnSpec::new(shell, "/tmp");
            spec.args = args;
            let mut session = BashSession::new(&TokioSpawner, spec).await.unwrap();
            // A trailing backslash is valid: it continues into nothing.
            let cases = [
                ("echo $((1 +", false),
                ("echo 'open", false),
                ("if true; then", false),
                ("echo a \\", true),
            ];
            for (command, valid) in cases {
                let out = session
                    .execute(command, Duration::from_secs(10), None)
                    .await
                    .unwrap_or_else(|e| panic!("{shell}: {command:?}: {e:?}"));
                assert!(!out.timed_out, "{shell}: {command:?} hung");
                assert_eq!(
                    out.exit_code == 0,
                    valid,
                    "{shell}: {command:?}: {:?}",
                    out.captured
                );
            }
            // Quotes in the command survive the framing's own quoting,
            // and the command's own multi-line constructs still work.
            let out = session
                .execute(
                    "echo \"it's\" 'a'\\''b' ''\nprintf '%s\\n' \"$(cat <<'X'\nin doc\nX\n)\"",
                    Duration::from_secs(10),
                    None,
                )
                .await
                .unwrap_or_else(|e| panic!("{shell}: {e:?}"));
            assert_eq!(out.exit_code, 0, "{shell}: {:?}", out.captured);
            let text = &out.captured.scan_text;
            assert!(text.contains("it's a'b \nin doc"), "{shell}: {text:?}");
            // The session survives, keeps its state and exit codes, and
            // `set -e` does not end it on the framing.
            let out = session
                .execute("f() { return 4; }; f", Duration::from_secs(10), None)
                .await
                .unwrap_or_else(|e| panic!("{shell}: {e:?}"));
            assert_eq!(out.exit_code, 4, "{shell}");
            let out = session
                .execute("set -e; cd /; X=kept", Duration::from_secs(10), None)
                .await
                .unwrap_or_else(|e| panic!("{shell}: {e:?}"));
            assert_eq!(out.exit_code, 0, "{shell}: {:?}", out.captured);
            let out = session
                .execute("echo \"$X $PWD\"", Duration::from_secs(10), None)
                .await
                .unwrap_or_else(|e| panic!("{shell}: {e:?}"));
            assert_eq!(out.captured.inline, "kept /", "{shell}");
        }
    }

    // Spawns bash (macOS and Linux; Windows runs PowerShell).
    #[cfg(unix)]
    #[tokio::test]
    async fn fast_command_still_reports_exit_code() {
        let mut session = BashSession::new(&TokioSpawner, SpawnSpec::new("bash", "/tmp"))
            .await
            .unwrap();
        let out = session
            .execute("echo ok; (exit 3)", Duration::from_secs(10), None)
            .await
            .unwrap();

        assert!(!out.timed_out);
        assert_eq!(out.exit_code, 3);
        assert_eq!(out.captured.inline, "ok");
    }

    // Spawns bash (macOS and Linux; Windows runs PowerShell).
    #[cfg(unix)]
    #[tokio::test]
    async fn large_output_streams_past_the_old_capture_ceiling() {
        use rig::tool::Tool as _;
        let dir = tempfile::tempdir().unwrap();
        let tool: BashTool = BashTool::with_working_directory(dir.path().display().to_string())
            .with_spill_target(SpillTarget {
                dir: dir.path().join("spill"),
                reference_scheme: Some("tool-output".to_string()),
            });
        let mut ctx = rig::tool::ToolContext::default();
        let args: BashArgs = serde_json::from_value(json!({ "command": "seq 1 200000" })).unwrap();

        let out = tool.call(&mut ctx, args).await.unwrap();

        assert!(out.contains("tool-output://bash-"), "{out}");
        assert!(out.contains("full output"), "{out}");
        assert!(out.starts_with("1\n2\n"), "head inline: {}", &out[..40]);
        assert!(out.contains("200000"), "tail inline");
        let files: Vec<_> = std::fs::read_dir(dir.path().join("spill"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(files.len(), 1);
        let content = std::fs::read_to_string(&files[0]).unwrap();
        // ~1.3 MB, all of it: the old capture stopped at 100 KB.
        assert_eq!(content.lines().count(), 200_000);
        assert!(content.ends_with("200000\n"));
        // Durable spills are not registered for per-generation cleanup.
        assert!(tool.temp_files_handle().lock().unwrap().is_empty());
    }

    // Spawns bash (macOS and Linux; Windows runs PowerShell).
    #[cfg(unix)]
    #[tokio::test]
    async fn output_without_a_trailing_newline_completes_at_once() {
        use rig::tool::Tool as _;
        let dir = tempfile::tempdir().unwrap();
        let tool: BashTool = BashTool::with_working_directory(dir.path().display().to_string());
        let started = std::time::Instant::now();
        for (command, expected, code) in [
            ("printf 'abc'", "abc", 0),
            (
                "printf '{\"t\":1}'; exit_code_probe() { return 3; }; exit_code_probe",
                "{\"t\":1}",
                3,
            ),
            ("printf 'x\ny'", "x\ny", 0),
        ] {
            let args: BashArgs = serde_json::from_value(json!({
                "command": command,
                "timeout": 5
            }))
            .unwrap();
            let out = tool
                .call(&mut rig::tool::ToolContext::default(), args)
                .await
                .unwrap();
            assert!(out.contains(expected), "{command}: {out}");
            assert!(!out.contains("__CHATSHELL_"), "marker leaked: {out}");
            assert!(!out.contains("timed out"), "{command}: {out}");
            if code != 0 {
                assert!(out.contains(&format!("{code}")), "{command}: {out}");
            }
        }
        // The session survived: no respawn, and all three were quick.
        assert!(started.elapsed() < std::time::Duration::from_secs(4));
    }
}
