//! One-shot PowerShell driver (ADR 11 Decision 3).
//!
//! Each bash-tool call on Windows starts one PowerShell process running
//! `<prelude> + <user script> + <trailer>`:
//!
//! - The prelude sets UTF-8 output, suppresses progress records and ANSI
//!   rendering, and restores the session's directory (falling back to the
//!   launch directory, with a note, when it no longer exists).
//! - The user script runs inside `try`/`catch`, so a terminating error
//!   still reaches the trailer and its error record reaches the output.
//! - The trailer writes the exit code and the final filesystem location to
//!   a per-call status file. A user `exit N` ends the process before the
//!   trailer: a status file without a status is a normal outcome (the
//!   process exit code counts and the carried directory is unchanged).
//! - The prelude creates that file empty first, so a missing file means
//!   PowerShell ran none of the script. PowerShell 7 rejects an incomplete
//!   script (an unclosed brace or quote) that way, exit 1 and no message;
//!   the run then gets [`NOT_RUN_NOTE`].
//!
//! The host carries the directory between calls; variables do not persist.
//! stdin is null; stdout and stderr share one pipe. The call completes on
//! process exit, then the pipe is drained for a bounded time (a grandchild
//! that inherited it can hold it open indefinitely). Each process tree is
//! contained — a Job Object with kill-on-close on Windows, a process group
//! elsewhere — terminated on timeout and abort, and otherwise held by the
//! session until `kill_shell` or teardown, so detached starts live exactly
//! as long as a bash session's background jobs would.
//!
//! The status file is written by code the user script can also reach, so
//! it is untrusted: it only moves the carried directory (which
//! `Set-Location` could do anyway) and no security decision reads it.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use base64::Engine as _;

use crate::process_api::SpawnSpec;
use crate::tools::bash_output::{Captured, OutputCapture, SpillTarget};

/// `CREATE_NO_WINDOW`: a console program started from the GUI app gets
/// no console window.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Longest `-EncodedCommand` payload passed on the command line (Windows
/// caps a command line at 32,767 characters); longer scripts run from a
/// file with `-File` (OQ-PS-2).
const MAX_ENCODED_CHARS: usize = 30_000;

/// How long the pipe is drained after the process exits, in total and
/// between chunks.
const DRAIN_LIMIT: Duration = Duration::from_secs(2);
const DRAIN_IDLE: Duration = Duration::from_millis(300);

/// How long a killed process gets to be reaped.
const KILL_WAIT: Duration = Duration::from_secs(5);

/// The arguments every launch starts with.
pub(crate) const BASE_ARGS: &[&str] = &[
    "-NoLogo",
    "-NoProfile",
    "-NonInteractive",
    "-ExecutionPolicy",
    "Bypass",
];

// ===========================================================================
// Session state
// ===========================================================================

/// The per-conversation PowerShell state: the carried directory and the
/// process trees of completed commands.
pub(crate) struct PsSession {
    pub(crate) launch_dir: PathBuf,
    carried: Option<PathBuf>,
    held: Vec<ProcessTree>,
}

impl PsSession {
    pub(crate) fn new(launch_dir: PathBuf) -> Self {
        Self {
            launch_dir,
            carried: None,
            held: Vec::new(),
        }
    }

    /// The directory the next call starts in.
    pub(crate) fn dir(&self) -> &Path {
        self.carried.as_deref().unwrap_or(&self.launch_dir)
    }

    pub(crate) fn carry(&mut self, dir: PathBuf) {
        self.carried = Some(dir);
    }

    /// The carried directory differs from the launch directory.
    pub(crate) fn drifted(&self) -> bool {
        let canonical = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        self.carried
            .as_deref()
            .is_some_and(|dir| canonical(dir) != canonical(&self.launch_dir))
    }

    /// Keep a finished command's tree while anything in it still runs.
    pub(crate) fn hold(&mut self, tree: ProcessTree) {
        self.held.retain(|tree| !tree.is_empty());
        if !tree.is_empty() {
            self.held.push(tree);
        }
    }

    /// End every held process tree and reset the directory.
    pub(crate) fn kill(&mut self) {
        for tree in self.held.drain(..) {
            tree.terminate();
        }
        self.carried = None;
    }
}

impl Drop for PsSession {
    fn drop(&mut self) {
        for tree in self.held.drain(..) {
            tree.terminate();
        }
    }
}

// ===========================================================================
// Script assembly
// ===========================================================================

/// Where the call runs and reports.
pub(crate) struct ScriptPlan<'a> {
    /// The session directory to restore.
    pub carried: &'a Path,
    /// The launch directory (fallback when `carried` is gone).
    pub launch: &'a Path,
    /// `workdir`: the call runs there; the session directory is unchanged.
    pub workdir: Option<&'a str>,
    /// The per-call status file.
    pub status: &'a Path,
}

/// A PowerShell single-quoted literal. PowerShell also closes single
/// quotes on the typographic ones, so those are doubled too.
pub(crate) fn ps_quote(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('\'');
    for c in text.chars() {
        if matches!(c, '\'' | '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}') {
            out.push(c);
        }
        out.push(c);
    }
    out.push('\'');
    out
}

/// Leading `using` statements (which must precede every other statement)
/// split from the rest of the script. Blank and comment lines before them
/// stay in the body.
fn split_leading_using(script: &str) -> (Vec<&str>, String) {
    let mut hoisted = Vec::new();
    let mut body = Vec::new();
    let mut in_block_comment = false;
    let mut lines = script.lines();
    for line in lines.by_ref() {
        let trimmed = line.trim_start();
        if in_block_comment {
            in_block_comment = !trimmed.contains("#>");
            body.push(line);
            continue;
        }
        if trimmed.starts_with("<#") {
            in_block_comment = !trimmed.contains("#>");
            body.push(line);
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            body.push(line);
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        let is_using = ["using namespace ", "using module ", "using assembly "]
            .iter()
            .any(|prefix| lower.starts_with(prefix));
        if is_using {
            hoisted.push(line);
            continue;
        }
        body.push(line);
        break;
    }
    body.extend(lines);
    (hoisted, body.join("\n"))
}

/// Whether the script's first statement is a script `param()` block (or
/// the attribute that precedes one), which cannot run inside `try`.
fn starts_with_param_block(body: &str) -> bool {
    let mut in_block_comment = false;
    for line in body.lines() {
        let trimmed = line.trim_start();
        if in_block_comment {
            in_block_comment = !trimmed.contains("#>");
            continue;
        }
        if trimmed.starts_with("<#") {
            in_block_comment = !trimmed.contains("#>");
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let lower = trimmed.to_ascii_lowercase();
        let param = lower
            .strip_prefix("param")
            .is_some_and(|rest| rest.trim_start().starts_with('('));
        return param || lower.starts_with("[cmdletbinding");
    }
    false
}

/// Message for a script that opens with a `param()` block.
pub(crate) const PARAM_BLOCK_REFUSAL: &str = "This command starts with a script param() block, \
which a command run by this tool cannot have. Remove the param() block and assign the values \
as variables, or save the script to a .ps1 file and run that file with its arguments.";

const PRELUDE: &str = "$ProgressPreference = 'SilentlyContinue'
try { [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false) } catch {}
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
if ($PSVersionTable.PSVersion.Major -ge 7 -and $null -ne $PSStyle) { $PSStyle.OutputRendering = 'PlainText' }
";

/// The full script for one call, or the refusal for a script that cannot
/// be wrapped.
pub(crate) fn build_script(user: &str, plan: &ScriptPlan) -> Result<String, String> {
    let (hoisted, body) = split_leading_using(user);
    if starts_with_param_block(&body) {
        return Err(PARAM_BLOCK_REFUSAL.to_string());
    }
    let mut script = String::new();
    for line in hoisted {
        script.push_str(line);
        script.push('\n');
    }
    // Created first: a missing file after the run means none of the
    // script ran (see `NOT_RUN_NOTE`).
    script.push_str(&format!(
        "try {{ [System.IO.File]::WriteAllText({}, '') }} catch {{}}\n",
        ps_quote(&plan.status.display().to_string())
    ));
    script.push_str(PRELUDE);
    if plan.carried != plan.launch {
        let note = format!(
            "[chatshell] The previous directory {} no longer exists; running in {}.",
            plan.carried.display(),
            plan.launch.display()
        );
        script.push_str(&format!(
            "try {{ Set-Location -LiteralPath {} -ErrorAction Stop }} catch {{ [Console]::Error.WriteLine({}); Set-Location -LiteralPath {} }}\n",
            ps_quote(&plan.carried.display().to_string()),
            ps_quote(&note),
            ps_quote(&plan.launch.display().to_string()),
        ));
    }
    if let Some(workdir) = plan.workdir {
        script.push_str(&format!(
            "try {{ Set-Location -LiteralPath {} -ErrorAction Stop }} catch {{ [Console]::Error.WriteLine({}); exit 1 }}\n",
            ps_quote(workdir),
            ps_quote(&format!("workdir not found: {workdir}")),
        ));
    }
    script.push_str("$global:LASTEXITCODE = $null\n$__chatshell_ok = $true\ntry {\n");
    script.push_str(&body);
    script.push_str(
        "\n$__chatshell_ok = $?\n} catch {\n$__chatshell_ok = $false\n\
         [Console]::Error.WriteLine(($_ | Out-String).TrimEnd())\n}\n",
    );
    script.push_str(&format!(
        "$__chatshell_code = if ($__chatshell_ok) {{ 0 }} elseif ($null -ne $global:LASTEXITCODE -and $global:LASTEXITCODE -ne 0) {{ $global:LASTEXITCODE }} else {{ 1 }}
$__chatshell_dir = ''
try {{ $__chatshell_loc = Get-Location; if ($__chatshell_loc.Provider.Name -eq 'FileSystem') {{ $__chatshell_dir = $__chatshell_loc.ProviderPath }} }} catch {{}}
try {{ [System.IO.File]::WriteAllText({}, \"$__chatshell_code`n$__chatshell_dir\", [System.Text.UTF8Encoding]::new($false)) }} catch {{}}
exit $__chatshell_code
",
        ps_quote(&plan.status.display().to_string())
    ));
    Ok(script)
}

/// Added to a run in which PowerShell ran none of the script and printed
/// nothing.
pub(crate) const NOT_RUN_NOTE: &str = "[PowerShell exited with code 1 without running the command \
and printed no error. PowerShell 7 does this when the command is incomplete: check for an unclosed \
brace, parenthesis, quote or here-string.]\n";

/// Whether a finished run gets [`NOT_RUN_NOTE`]: the status file the
/// prelude creates is missing, the process exited 1, and it printed
/// nothing.
fn ran_nothing_silently(status_file_exists: bool, process_code: Option<i32>, silent: bool) -> bool {
    !status_file_exists && process_code == Some(1) && silent
}

/// Launch arguments for `script`: `-EncodedCommand` (UTF-16LE, base64),
/// or `-File` with the script written to `script_dir` when the encoded
/// form would overflow the command line. Returns the file to delete after
/// the run, if any.
pub(crate) fn launch_args(
    script: &str,
    script_dir: &Path,
    id: &str,
) -> std::io::Result<(Vec<String>, Option<PathBuf>)> {
    let mut args: Vec<String> = BASE_ARGS.iter().map(|a| a.to_string()).collect();
    let utf16: Vec<u8> = script.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let encoded = base64::engine::general_purpose::STANDARD.encode(utf16);
    if encoded.len() <= MAX_ENCODED_CHARS {
        args.push("-EncodedCommand".to_string());
        args.push(encoded);
        return Ok((args, None));
    }
    std::fs::create_dir_all(script_dir)?;
    let path = script_dir.join(format!("command-{id}.ps1"));
    // A BOM so Windows PowerShell 5.1 reads the file as UTF-8.
    let mut bytes = vec![0xEF, 0xBB, 0xBF];
    bytes.extend_from_slice(script.as_bytes());
    std::fs::write(&path, bytes)?;
    args.push("-File".to_string());
    args.push(path.display().to_string());
    Ok((args, Some(path)))
}

// ===========================================================================
// Running
// ===========================================================================

/// What the trailer reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Status {
    pub code: i32,
    /// The final filesystem location (`None` when it was not on the
    /// filesystem provider).
    pub location: Option<PathBuf>,
}

/// One finished run.
pub(crate) struct PsRun {
    pub captured: Captured,
    /// The trailer's code when it ran, else the process exit code (`-1`
    /// when there is none, e.g. after a timeout).
    pub exit_code: i32,
    pub timed_out: bool,
    /// `None` when the trailer did not run (`exit N`, a crash, a timeout).
    pub status: Option<Status>,
    /// The process exit code as the OS reported it.
    pub process_code: Option<i32>,
}

/// Why a run produced no result.
#[derive(Debug)]
pub(crate) enum RunError {
    Spawn(String),
    Aborted,
}

/// Parse a status file: `<code>\n<location>`.
pub(crate) fn parse_status(text: &str) -> Option<Status> {
    let mut lines = text.splitn(2, '\n');
    let code = lines.next()?.trim().parse::<i32>().ok()?;
    let location = lines
        .next()
        .map(|l| l.trim_end_matches(['\r', '\n']))
        .filter(|l| !l.is_empty())
        .map(PathBuf::from);
    Some(Status { code, location })
}

/// Splits a byte stream into lines for [`OutputCapture`], and turns the
/// CLIXML a PowerShell host writes for errors it reports itself (a script
/// that does not parse, with `-EncodedCommand` and redirected output) back
/// into text. `-OutputFormat Text` does not stop it in Windows PowerShell
/// 5.1, and PowerShell 7 then colors the text instead.
#[derive(Default)]
struct LineBuffer {
    pending: Vec<u8>,
    /// The `#< CLIXML` marker was seen; the next `<Objs` block is decoded.
    clixml: Option<String>,
}

/// The line a PowerShell host writes before a CLIXML block.
const CLIXML_MARKER: &str = "#< CLIXML";

/// Largest CLIXML block decoded; a longer one is passed through as is.
const CLIXML_LIMIT: usize = 1 << 20;

impl LineBuffer {
    fn feed(&mut self, bytes: &[u8], capture: &mut OutputCapture) {
        self.pending.extend_from_slice(bytes);
        while let Some(index) = self.pending.iter().position(|b| *b == b'\n') {
            let mut line: Vec<u8> = self.pending.drain(..=index).collect();
            if line.len() >= 2 && line[line.len() - 2] == b'\r' {
                line.remove(line.len() - 2);
            }
            self.line(&String::from_utf8_lossy(&line), capture);
        }
    }

    fn line(&mut self, line: &str, capture: &mut OutputCapture) {
        match self.clixml.as_mut() {
            None if line.trim_end() == CLIXML_MARKER => self.clixml = Some(String::new()),
            None => capture.push(line),
            Some(block) if block.is_empty() && !line.starts_with("<Objs") => {
                // A marker with no block after it: keep both as written.
                capture.push(&format!("{CLIXML_MARKER}\n"));
                self.clixml = None;
                capture.push(line);
            }
            Some(block) => {
                block.push_str(line);
                if block.contains("</Objs>") || block.len() > CLIXML_LIMIT {
                    let block = self.clixml.take().unwrap_or_default();
                    capture.push(&decode_clixml(&block).unwrap_or(block));
                }
            }
        }
    }

    fn finish(&mut self, capture: &mut OutputCapture) {
        // The host writes the CLIXML block without a final newline, so it
        // is usually still pending here.
        if !self.pending.is_empty() {
            let rest = std::mem::take(&mut self.pending);
            self.line(&String::from_utf8_lossy(&rest), capture);
        }
        if let Some(block) = self.clixml.take() {
            capture.push(&format!("{CLIXML_MARKER}\n{block}"));
        }
    }
}

/// The text of a CLIXML block's stream records (`<S S="Error">...</S>`
/// and the like), with XML entities and `_xHHHH_` escapes undone and
/// color codes removed. `None` when it holds no record.
fn decode_clixml(block: &str) -> Option<String> {
    let mut text = String::new();
    let mut rest = block;
    let mut found = false;
    while let Some(start) = rest.find("<S S=\"") {
        let after = &rest[start..];
        let open_end = after.find('>')?;
        let body = &after[open_end + 1..];
        let close = body.find("</S>")?;
        text.push_str(&unescape_clixml(&unescape_xml(&body[..close])));
        found = true;
        rest = &body[close + 4..];
    }
    if !found {
        return None;
    }
    let text = crate::snapcompact::normalize::strip_ansi(&text).replace('\r', "");
    Some(format!("{}\n", text.trim_end()))
}

fn unescape_xml(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Undo PowerShell's `_xHHHH_` escapes (UTF-16 code units).
fn unescape_clixml(text: &str) -> String {
    let mut units: Vec<u16> = Vec::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        let escaped = rest
            .strip_prefix("_x")
            .filter(|tail| tail.len() >= 5 && tail.as_bytes()[4] == b'_')
            .and_then(|tail| u16::from_str_radix(&tail[..4], 16).ok());
        if let Some(unit) = escaped {
            units.push(unit);
            rest = &rest[7..];
            continue;
        }
        let ch = rest.chars().next().unwrap_or_default();
        let mut buf = [0u16; 2];
        units.extend_from_slice(ch.encode_utf16(&mut buf));
        rest = &rest[ch.len_utf8()..];
    }
    String::from_utf16_lossy(&units)
}

enum Outcome {
    Exited(Option<i32>),
    TimedOut,
    Aborted,
}

/// Run `spec` once. Returns the result and the command's process tree
/// (for the session to hold) on a normal exit.
pub(crate) async fn run(
    spec: &SpawnSpec,
    timeout: Duration,
    abort: Option<&tokio::sync::Notify>,
    spill: Option<SpillTarget>,
    status_path: &Path,
) -> Result<(PsRun, Option<ProcessTree>), RunError> {
    let spawn_error =
        |e: std::io::Error| RunError::Spawn(format!("Failed to start PowerShell: {e}"));
    let (reader, writer) = std::io::pipe().map_err(spawn_error)?;
    let writer_err = writer.try_clone().map_err(spawn_error)?;
    let mut command = tokio::process::Command::new(&spec.program);
    command
        .args(&spec.args)
        .current_dir(&spec.cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::from(writer))
        .stderr(Stdio::from(writer_err))
        .kill_on_drop(true);
    if let Some(env) = &spec.env {
        command.env_clear().envs(env.iter().map(|(k, v)| (k, v)));
    }
    #[cfg(unix)]
    command.process_group(0);
    #[cfg(windows)]
    command.creation_flags(CREATE_NO_WINDOW);
    let _ = std::fs::remove_file(status_path);
    let spawned = command.spawn();
    // Close this process's copies of the pipe's write end, so the reader
    // sees EOF once the command's tree is gone.
    drop(command);
    let mut child = spawned.map_err(spawn_error)?;
    let tree = ProcessTree::attach(&child, launches_mxc_helper(spec));

    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Vec<u8>>();
    std::thread::Builder::new()
        .name("chatshell-pwsh-output".into())
        .spawn(move || {
            let mut reader = reader;
            let mut buf = [0u8; 8192];
            loop {
                match reader.read(&mut buf) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if tx.send(buf[..n].to_vec()).is_err() {
                            break;
                        }
                    }
                }
            }
        })
        .map_err(spawn_error)?;

    let mut capture = OutputCapture::new(spill);
    let mut lines = LineBuffer::default();
    let mut eof = false;
    let deadline = tokio::time::sleep(timeout);
    tokio::pin!(deadline);
    let aborted = async {
        match abort {
            Some(notify) => notify.notified().await,
            None => std::future::pending().await,
        }
    };
    tokio::pin!(aborted);

    let outcome = loop {
        tokio::select! {
            biased;
            _ = &mut aborted => break Outcome::Aborted,
            chunk = rx.recv(), if !eof => match chunk {
                Some(bytes) => lines.feed(&bytes, &mut capture),
                None => eof = true,
            },
            status = child.wait() => break Outcome::Exited(status.ok().and_then(|s| s.code())),
            _ = &mut deadline => break Outcome::TimedOut,
        }
    };

    let kill = |tree: &Option<ProcessTree>| {
        if let Some(tree) = tree {
            tree.terminate();
        }
    };
    match outcome {
        Outcome::Aborted => {
            kill(&tree);
            let _ = child.start_kill();
            let _ = tokio::time::timeout(KILL_WAIT, child.wait()).await;
            let _ = std::fs::remove_file(status_path);
            Err(RunError::Aborted)
        }
        Outcome::TimedOut => {
            kill(&tree);
            let _ = child.start_kill();
            let _ = tokio::time::timeout(KILL_WAIT, child.wait()).await;
            drain(&mut rx, eof, &mut lines, &mut capture).await;
            lines.finish(&mut capture);
            let _ = std::fs::remove_file(status_path);
            Ok((
                PsRun {
                    captured: capture.finish(),
                    exit_code: -1,
                    timed_out: true,
                    status: None,
                    process_code: None,
                },
                None,
            ))
        }
        Outcome::Exited(process_code) => {
            // `child` still holds the root's handle here.
            let mut tree = tree;
            if let Some(tree) = tree.as_mut() {
                tree.adopt_strays();
            }
            drain(&mut rx, eof, &mut lines, &mut capture).await;
            lines.finish(&mut capture);
            let status_text = std::fs::read_to_string(status_path).ok();
            if ran_nothing_silently(status_text.is_some(), process_code, capture.is_empty()) {
                capture.push(NOT_RUN_NOTE);
            }
            let status = status_text.and_then(|text| parse_status(&text));
            let _ = std::fs::remove_file(status_path);
            let exit_code = status
                .as_ref()
                .map(|s| s.code)
                .or(process_code)
                .unwrap_or(-1);
            Ok((
                PsRun {
                    captured: capture.finish(),
                    exit_code,
                    timed_out: false,
                    status,
                    process_code,
                },
                tree,
            ))
        }
    }
}

/// Read what is left in the pipe, bounded: a grandchild that inherited
/// the pipe may keep it open for as long as it runs.
async fn drain(
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<Vec<u8>>,
    eof: bool,
    lines: &mut LineBuffer,
    capture: &mut OutputCapture,
) {
    if eof {
        return;
    }
    let end = Instant::now() + DRAIN_LIMIT;
    loop {
        let remaining = end.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break;
        }
        match tokio::time::timeout(remaining.min(DRAIN_IDLE), rx.recv()).await {
            Ok(Some(bytes)) => lines.feed(&bytes, capture),
            Ok(None) | Err(_) => break,
        }
    }
}

/// `spec` starts the MXC sandbox helper rather than a shell.
fn launches_mxc_helper(spec: &SpawnSpec) -> bool {
    spec.args.first().map(String::as_str) == Some(crate::mxc_launch::MXC_HELPER_FLAG)
}

// ===========================================================================
// Process trees
// ===========================================================================

/// The processes one command started, as one killable unit.
pub(crate) struct ProcessTree {
    #[cfg(windows)]
    job: JobHandle,
    /// The direct child: pid and creation time (FILETIME ticks), so a
    /// reused pid is never taken for it.
    #[cfg(windows)]
    root: (u32, u64),
    /// Descendants recorded when the root exited (pid, creation time):
    /// the ones a Store PowerShell started outside every job would
    /// otherwise be lost once the job is empty.
    #[cfg(windows)]
    strays: Vec<(u32, u64)>,
    #[cfg(unix)]
    pgid: i32,
}

#[cfg(windows)]
struct JobHandle(windows_sys::Win32::Foundation::HANDLE);

// SAFETY: a job object handle may be used and closed from any thread.
#[cfg(windows)]
unsafe impl Send for JobHandle {}
#[cfg(windows)]
unsafe impl Sync for JobHandle {}

#[cfg(windows)]
impl Drop for JobHandle {
    fn drop(&mut self) {
        // Closing the last handle of a kill-on-close job kills its
        // processes.
        unsafe {
            windows_sys::Win32::Foundation::CloseHandle(self.0);
        }
    }
}

impl ProcessTree {
    /// Contain `child`'s tree. `None` when the platform refuses (the run
    /// proceeds; timeout then kills only the direct child).
    ///
    /// `helper_only`: `child` is the MXC sandbox helper. Its descendants
    /// then leave this job silently: Windows refuses to start a packaged
    /// (Store) app inside the sandbox from a process in a job that keeps its
    /// children (access denied), and the helper holds MXC's own kill-on-close
    /// job around the jailed tree, so killing the helper still kills that
    /// tree.
    #[cfg(windows)]
    fn attach(child: &tokio::process::Child, helper_only: bool) -> Option<Self> {
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JobObjectExtendedLimitInformation, SetInformationJobObject,
        };
        let process = child.raw_handle()?;
        // SAFETY: plain Win32 calls on handles this function owns; the
        // limit struct is zero-initialized plain data.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return None;
            }
            let job = JobHandle(job);
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = if helper_only {
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK
            } else {
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            };
            let ok = SetInformationJobObject(
                job.0,
                JobObjectExtendedLimitInformation,
                (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 || AssignProcessToJobObject(job.0, process as _) == 0 {
                return None;
            }
            let root = (child.id()?, win_process::creation_time(process as _)?);
            Some(ProcessTree {
                job,
                root,
                strays: Vec::new(),
            })
        }
    }

    #[cfg(unix)]
    fn attach(child: &tokio::process::Child, _helper_only: bool) -> Option<Self> {
        // `process_group(0)`: the child leads a new group with its pid.
        let pgid = i32::try_from(child.id()?).ok()?;
        Some(ProcessTree { pgid })
    }

    #[cfg(not(any(windows, unix)))]
    fn attach(_child: &tokio::process::Child, _helper_only: bool) -> Option<Self> {
        None
    }

    /// Remember the root's descendants after it exited. Call while the
    /// root's process handle is still open: Windows does not reuse a pid
    /// that a handle still refers to, so parent pids still point at it.
    pub(crate) fn adopt_strays(&mut self) {
        #[cfg(windows)]
        {
            self.strays = win_process::descendants_with_times(self.root);
        }
    }

    /// Kill every process in the tree.
    ///
    /// On Windows the job holds the tree, except where a process starts its
    /// children outside every job: the Store (MSIX) PowerShell does, so a
    /// command's own child processes would outlive a timeout. While the root
    /// still runs, its descendants are therefore also found by parent pid
    /// (as `taskkill /T` does) and killed after the job.
    pub(crate) fn terminate(&self) {
        #[cfg(windows)]
        {
            let mut strays = win_process::descendants_of_live_root(self.root);
            strays.extend(win_process::still_running(&self.strays));
            // SAFETY: the job handle is owned by this tree.
            unsafe {
                windows_sys::Win32::System::JobObjects::TerminateJobObject(self.job.0, 1);
            }
            win_process::kill_all(&strays);
        }
        #[cfg(unix)]
        unsafe {
            libc::killpg(self.pgid, libc::SIGKILL);
        }
    }

    /// No process of the tree is running.
    pub(crate) fn is_empty(&self) -> bool {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::JobObjects::{
                JOBOBJECT_BASIC_ACCOUNTING_INFORMATION, JobObjectBasicAccountingInformation,
                QueryInformationJobObject,
            };
            // SAFETY: the struct is plain data sized for the query.
            unsafe {
                let mut info: JOBOBJECT_BASIC_ACCOUNTING_INFORMATION = std::mem::zeroed();
                let ok = QueryInformationJobObject(
                    self.job.0,
                    JobObjectBasicAccountingInformation,
                    (&mut info as *mut JOBOBJECT_BASIC_ACCOUNTING_INFORMATION).cast(),
                    std::mem::size_of::<JOBOBJECT_BASIC_ACCOUNTING_INFORMATION>() as u32,
                    std::ptr::null_mut(),
                );
                ok != 0
                    && info.ActiveProcesses == 0
                    && win_process::still_running(&self.strays).is_empty()
            }
        }
        #[cfg(unix)]
        {
            // SAFETY: signal 0 only probes for existence.
            unsafe { libc::killpg(self.pgid, 0) != 0 }
        }
        #[cfg(not(any(windows, unix)))]
        {
            true
        }
    }
}

#[cfg(unix)]
impl Drop for ProcessTree {
    fn drop(&mut self) {
        if !self.is_empty() {
            self.terminate();
        }
    }
}

/// One process from a system snapshot: pid, parent pid, creation time.
#[cfg(any(windows, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ProcEntry {
    pid: u32,
    parent: u32,
    created: u64,
}

/// Pids of every descendant of `root` in `procs`. A process counts as a
/// child only when it started after its parent, so an entry whose parent
/// pid was reused by an unrelated, younger process is not followed.
#[cfg(any(windows, test))]
fn descendants(root: (u32, u64), procs: &[ProcEntry]) -> Vec<u32> {
    let mut found = Vec::new();
    let mut frontier = vec![root];
    while let Some((pid, created)) = frontier.pop() {
        for entry in procs {
            if entry.parent == pid
                && entry.pid != pid
                && entry.created >= created
                && !found.contains(&entry.pid)
                && entry.pid != root.0
            {
                found.push(entry.pid);
                frontier.push((entry.pid, entry.created));
            }
        }
    }
    found
}

#[cfg(windows)]
mod win_process {
    use super::{ProcEntry, descendants};
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
        TH32CS_SNAPPROCESS,
    };
    use windows_sys::Win32::System::Threading::{
        GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_TERMINATE,
        TerminateProcess,
    };

    /// Creation time of `process` in FILETIME ticks.
    pub(super) fn creation_time(process: HANDLE) -> Option<u64> {
        let zero = FILETIME {
            dwLowDateTime: 0,
            dwHighDateTime: 0,
        };
        let (mut created, mut exited, mut kernel, mut user) = (zero, zero, zero, zero);
        // SAFETY: `process` is a valid handle; the out-params are plain data.
        let ok =
            unsafe { GetProcessTimes(process, &mut created, &mut exited, &mut kernel, &mut user) };
        (ok != 0)
            .then(|| (u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime))
    }

    fn creation_time_of(pid: u32) -> Option<u64> {
        // SAFETY: the handle is closed before returning.
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                return None;
            }
            let created = creation_time(handle);
            CloseHandle(handle);
            created
        }
    }

    /// Every running process with a readable creation time.
    fn snapshot() -> Vec<ProcEntry> {
        let mut procs = Vec::new();
        // SAFETY: the snapshot handle is closed before returning; the entry
        // struct is plain data with its size set as the API requires.
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap == INVALID_HANDLE_VALUE {
                return procs;
            }
            let mut entry: PROCESSENTRY32W = std::mem::zeroed();
            entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            let mut more = Process32FirstW(snap, &mut entry) != 0;
            while more {
                if let Some(created) = creation_time_of(entry.th32ProcessID) {
                    procs.push(ProcEntry {
                        pid: entry.th32ProcessID,
                        parent: entry.th32ParentProcessID,
                        created,
                    });
                }
                more = Process32NextW(snap, &mut entry) != 0;
            }
            CloseHandle(snap);
        }
        procs
    }

    /// Descendants of `root`, or none when `root` no longer runs (its pid
    /// may then belong to another process).
    pub(super) fn descendants_of_live_root(root: (u32, u64)) -> Vec<u32> {
        let procs = snapshot();
        let alive = procs
            .iter()
            .any(|entry| entry.pid == root.0 && entry.created == root.1);
        if alive {
            descendants(root, &procs)
        } else {
            Vec::new()
        }
    }

    /// Descendants of `root` with their creation times, whether or not
    /// `root` still runs (see [`super::ProcessTree::adopt_strays`]).
    pub(super) fn descendants_with_times(root: (u32, u64)) -> Vec<(u32, u64)> {
        let procs = snapshot();
        descendants(root, &procs)
            .into_iter()
            .filter_map(|pid| {
                procs
                    .iter()
                    .find(|entry| entry.pid == pid)
                    .map(|entry| (pid, entry.created))
            })
            .collect()
    }

    /// The recorded processes that still run (same pid and creation time),
    /// with every descendant they started since.
    pub(super) fn still_running(recorded: &[(u32, u64)]) -> Vec<u32> {
        if recorded.is_empty() {
            return Vec::new();
        }
        let procs = snapshot();
        let mut pids = Vec::new();
        for &(pid, created) in recorded {
            if procs.iter().any(|e| e.pid == pid && e.created == created) {
                pids.push(pid);
                pids.extend(descendants((pid, created), &procs));
            }
        }
        pids.sort_unstable();
        pids.dedup();
        pids
    }

    pub(super) fn kill_all(pids: &[u32]) {
        for &pid in pids {
            // SAFETY: the handle is closed right after use.
            unsafe {
                let handle = OpenProcess(PROCESS_TERMINATE, 0, pid);
                if !handle.is_null() {
                    TerminateProcess(handle, 1);
                    CloseHandle(handle);
                }
            }
        }
    }
}

// ===========================================================================
// Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn plan<'a>(status: &'a Path, dir: &'a Path) -> ScriptPlan<'a> {
        ScriptPlan {
            carried: dir,
            launch: dir,
            workdir: None,
            status,
        }
    }

    #[test]
    fn descendants_follow_parent_pids_but_not_reused_ones() {
        let e = |pid, parent, created| ProcEntry {
            pid,
            parent,
            created,
        };
        let procs = [
            e(10, 1, 100), // root
            e(11, 10, 110),
            e(12, 11, 120), // grandchild
            e(13, 12, 90),  // older than its "parent" 12: pid 12 was reused
            e(20, 1, 105),  // unrelated
        ];
        let mut found = descendants((10, 100), &procs);
        found.sort();
        assert_eq!(found, vec![11, 12]);
        assert!(descendants((20, 105), &procs).is_empty());
    }

    #[test]
    fn only_the_mxc_helper_launch_gets_a_breakaway_job() {
        let mut spec = SpawnSpec::new(r"C:\app\chatshell-desktop.exe", r"C:\work");
        spec.args = vec![crate::mxc_launch::MXC_HELPER_FLAG.to_string()];
        assert!(launches_mxc_helper(&spec));
        let mut shell = SpawnSpec::new(r"C:\Program Files\PowerShell\7\pwsh.exe", r"C:\work");
        shell.args = vec!["-NoProfile".to_string()];
        assert!(!launches_mxc_helper(&shell));
        assert!(!launches_mxc_helper(&SpawnSpec::new(
            "pwsh.exe", r"C:\work"
        )));
    }

    #[test]
    fn only_a_silent_exit_1_without_a_status_file_gets_the_not_run_note() {
        assert!(ran_nothing_silently(false, Some(1), true));
        // The prelude ran, so the script was parsed: a user `exit 1`.
        assert!(!ran_nothing_silently(true, Some(1), true));
        // PowerShell said why (5.1's parse error, a startup failure).
        assert!(!ran_nothing_silently(false, Some(1), false));
        assert!(!ran_nothing_silently(false, Some(0), true));
        assert!(!ran_nothing_silently(false, None, true));
    }

    #[test]
    fn the_status_file_is_created_before_anything_else_runs() {
        let script =
            build_script("Write-Output x", &plan(Path::new("/s"), Path::new("/w"))).unwrap();
        let create = script.find("WriteAllText(").unwrap();
        assert!(create < script.find("$ProgressPreference").unwrap());
        assert!(script[create..].starts_with("WriteAllText('"), "{script}");
    }

    #[test]
    fn quoting_doubles_every_single_quote_form() {
        assert_eq!(ps_quote("a'b"), "'a''b'");
        assert_eq!(ps_quote("a\u{2019}b"), "'a\u{2019}\u{2019}b'");
        assert_eq!(ps_quote("C:\\x y"), "'C:\\x y'");
    }

    #[test]
    fn leading_using_statements_are_hoisted_above_the_prelude() {
        let script = build_script(
            "# setup\nusing namespace System.IO\nusing module Foo\n[Path]::GetTempPath()",
            &plan(Path::new("/s"), Path::new("/w")),
        )
        .unwrap();
        assert!(script.starts_with(
            "using namespace System.IO\nusing module Foo\ntry { [System.IO.File]::WriteAllText("
        ));
        assert!(script.contains("try {\n# setup\n[Path]::GetTempPath()\n$__chatshell_ok = $?"));
    }

    #[test]
    fn a_top_level_param_block_is_refused() {
        let p = plan(Path::new("/s"), Path::new("/w"));
        assert_eq!(
            build_script("param($x)\nWrite-Output $x", &p).unwrap_err(),
            PARAM_BLOCK_REFUSAL
        );
        assert!(build_script("# c\n<# block\n#>\n[CmdletBinding()]\nparam()", &p).is_err());
        assert!(build_script("Write-Output 'param(x)'", &p).is_ok());
        assert!(build_script("function f { param($a) $a }\nf 1", &p).is_ok());
    }

    #[test]
    fn the_script_restores_the_directory_and_handles_workdir() {
        let script = build_script(
            "ls",
            &ScriptPlan {
                carried: Path::new("/w/sub dir"),
                launch: Path::new("/w"),
                workdir: Some("x'y"),
                status: Path::new("/s/status.txt"),
            },
        )
        .unwrap();
        assert!(script.contains("Set-Location -LiteralPath '/w/sub dir' -ErrorAction Stop"));
        assert!(script.contains("Set-Location -LiteralPath '/w' }"));
        assert!(script.contains("Set-Location -LiteralPath 'x''y' -ErrorAction Stop"));
        assert!(script.contains("WriteAllText('/s/status.txt'"));
        assert!(script.trim_end().ends_with("exit $__chatshell_code"));
    }

    /// What PowerShell 7.6 wrote for a script that did not parse
    /// (Windows 11 VM, 2026-12-24), shortened. The block ends without a
    /// newline.
    const PARSE_ERROR_CLIXML: &str = "#< CLIXML\r\n<Objs Version=\"1.1.0.1\" \
        xmlns=\"http://schemas.microsoft.com/powershell/2004/04\"><S S=\"Error\">\
        _x001B_[31;1mParserError: _x001B_[0m_x000D__x000A_</S><S S=\"Error\">\
        _x001B_[31;1m_x001B_[36;1mLine |_x001B_[0m_x000D__x000A_</S><S S=\"Error\">\
        _x001B_[31;1m   1 | $($a) $($b) &amp; &lt;x&gt;_x001B_[0m_x000D__x000A_</S>\
        <S S=\"Error\">_x001B_[31;1mUnexpected token '$(' in expression or statement.\
        _x001B_[0m_x000D__x000A_</S></Objs>";

    fn captured(chunks: &[&str]) -> String {
        let mut capture = OutputCapture::new(None);
        let mut lines = LineBuffer::default();
        for chunk in chunks {
            lines.feed(chunk.as_bytes(), &mut capture);
        }
        lines.finish(&mut capture);
        capture.finish().scan_text
    }

    #[test]
    fn host_clixml_becomes_plain_text() {
        let text = captured(&["before\r\n", PARSE_ERROR_CLIXML]);
        assert_eq!(
            text,
            "before\nParserError: \nLine |\n   1 | $($a) $($b) & <x>\n\
             Unexpected token '$(' in expression or statement.\n"
        );
        // Split across reads, or followed by a newline, the same.
        let (a, b) = PARSE_ERROR_CLIXML.split_at(40);
        assert_eq!(captured(&["before\r\n", a, b]), text);
        assert_eq!(captured(&["before\r\n", PARSE_ERROR_CLIXML, "\r\n"]), text);
    }

    #[test]
    fn a_clixml_marker_without_a_block_is_kept() {
        assert_eq!(captured(&["#< CLIXML\n", "plain\n"]), "#< CLIXML\nplain\n");
        assert_eq!(captured(&["#< CLIXML\n"]), "#< CLIXML\n");
    }

    #[test]
    fn short_scripts_are_encoded_and_long_ones_spill_to_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let (args, file) = launch_args("Write-Output 'hi'", dir.path(), "a").unwrap();
        assert_eq!(&args[..5], BASE_ARGS);
        assert_eq!(args[5], "-EncodedCommand");
        let decoded = base64::engine::general_purpose::STANDARD
            .decode(&args[6])
            .unwrap();
        let units: Vec<u16> = decoded
            .chunks(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(String::from_utf16(&units).unwrap(), "Write-Output 'hi'");
        assert!(file.is_none());

        let long = format!("Write-Output '{}'", "x".repeat(MAX_ENCODED_CHARS));
        let (args, file) = launch_args(&long, dir.path(), "b").unwrap();
        assert_eq!(args[5], "-File");
        let file = file.unwrap();
        let bytes = std::fs::read(&file).unwrap();
        assert_eq!(&bytes[..3], &[0xEF, 0xBB, 0xBF]);
        assert_eq!(&bytes[3..], long.as_bytes());
    }

    #[test]
    fn status_files_parse_with_and_without_a_location() {
        assert_eq!(
            parse_status("0\nC:\\work\\x"),
            Some(Status {
                code: 0,
                location: Some(PathBuf::from("C:\\work\\x"))
            })
        );
        assert_eq!(
            parse_status("3\n"),
            Some(Status {
                code: 3,
                location: None
            })
        );
        assert_eq!(parse_status(""), None);
        assert_eq!(parse_status("x\n/y"), None);
    }

    #[test]
    fn crlf_output_is_normalized_and_partial_lines_survive() {
        let mut capture = OutputCapture::new(None);
        let mut lines = LineBuffer::default();
        lines.feed(b"a\r\nb", &mut capture);
        lines.feed(b"c\r\n\xCE", &mut capture);
        lines.feed(b"\xA9\n", &mut capture);
        lines.feed(b"tail", &mut capture);
        lines.finish(&mut capture);
        assert_eq!(capture.finish().scan_text, "a\nbc\n\u{3A9}\ntail");
    }

    #[test]
    fn the_session_carries_and_resets_its_directory() {
        let launch = tempfile::tempdir().unwrap();
        let sub = launch.path().join("sub");
        std::fs::create_dir(&sub).unwrap();
        let mut session = PsSession::new(launch.path().to_path_buf());
        assert!(!session.drifted());
        session.carry(sub.clone());
        assert!(session.drifted());
        assert_eq!(session.dir(), sub);
        session.carry(launch.path().to_path_buf());
        assert!(!session.drifted());
        session.carry(sub);
        session.kill();
        assert_eq!(session.dir(), launch.path());
    }
}
