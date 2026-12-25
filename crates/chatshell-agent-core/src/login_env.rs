//! The user's environment as a terminal would see it.
//!
//! A desktop app launched from Finder, the Dock or a Linux launcher gets a
//! minimal environment: none of the PATH entries or exports from the
//! user's shell start-up files. The same step runs on every platform: the
//! user's shell runs once with its start-up files and prints its
//! environment. On macOS and Linux that is the login shell (`-ilc`, falling
//! back to `-lc`); on Windows the resolved PowerShell with its `$PROFILE`,
//! optionally after entering a Visual Studio developer environment.
//! Commands themselves still start without re-running start-up files.
//!
//! The capture is data, never code (INV-CX-6): only `NAME=value` records
//! are kept; nothing captured is evaluated, sourced or replayed. A failed
//! capture leaves the app environment as the source, with the reason
//! reported (INV-CX-8).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::RwLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Serialize;

/// How long the shell may take to print its environment.
pub const CAPTURE_TIMEOUT: Duration = Duration::from_secs(10);

/// Printed before the environment records, so banners and other output of
/// start-up files are skipped.
const MARKER: &str = "__CHATSHELL_ENV_BEGIN__";

/// Names that describe the capturing process rather than the user's
/// configuration; dropped from the capture.
const VOLATILE_NAMES: &[&str] = &[
    "PWD",
    "OLDPWD",
    "SHLVL",
    "_",
    "TERM_SESSION_ID",
    "ITERM_SESSION_ID",
    "WINDOWID",
    "COLUMNS",
    "LINES",
];

/// What to capture.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CaptureOptions {
    /// Windows: the PowerShell executable to run.
    pub powershell: Option<PathBuf>,
    /// Do not run start-up files (no capture on macOS/Linux; `-NoProfile`
    /// on Windows).
    pub skip_startup_files: bool,
    /// Windows: import the latest Visual Studio developer environment.
    pub vs_dev_shell: bool,
}

impl CaptureOptions {
    /// True when this platform and these options call for a capture.
    pub fn wanted(&self) -> bool {
        !self.skip_startup_files || (cfg!(windows) && self.vs_dev_shell)
    }
}

/// Outcome of the last capture, for Settings.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureStatus {
    /// `captured`, `failed`, `not_needed` or `not_run`.
    pub state: String,
    /// The shell that was run (`zsh`, `bash`, `pwsh`).
    pub shell: Option<String>,
    /// Seconds since the Unix epoch.
    pub captured_at: Option<u64>,
    /// Number of variables captured.
    pub count: usize,
    /// Why the capture failed.
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
struct Capture {
    vars: Vec<(String, String)>,
    options: CaptureOptions,
    status: CaptureStatus,
    watched: Vec<(PathBuf, Option<SystemTime>)>,
    at: SystemTime,
}

static STATE: RwLock<Option<Capture>> = RwLock::new(None);

/// Every variable commands start from: the app environment with the
/// captured variables on top (captured values win; the app environment
/// fills gaps and is the fallback when capture failed).
pub fn source_env() -> Vec<(String, String)> {
    let mut env: Vec<(String, String)> = std::env::vars_os()
        .map(|(k, v)| {
            (
                k.to_string_lossy().into_owned(),
                v.to_string_lossy().into_owned(),
            )
        })
        .collect();
    let guard = STATE.read().unwrap_or_else(|e| e.into_inner());
    if let Some(capture) = guard.as_ref() {
        overlay(&mut env, &capture.vars);
    }
    env
}

fn overlay(env: &mut Vec<(String, String)>, captured: &[(String, String)]) {
    for (name, value) in captured {
        let same = |k: &String| {
            if cfg!(windows) {
                k.eq_ignore_ascii_case(name)
            } else {
                k == name
            }
        };
        match env.iter_mut().find(|(k, _)| same(k)) {
            Some(entry) => entry.1 = value.clone(),
            None => env.push((name.clone(), value.clone())),
        }
    }
}

/// The last capture's status.
pub fn status() -> CaptureStatus {
    STATE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|c| c.status.clone())
        .unwrap_or_else(|| CaptureStatus {
            state: "not_run".into(),
            ..Default::default()
        })
}

/// The captured value of `name`, if any (e.g. `PATH` for the app process).
pub fn captured_var(name: &str) -> Option<String> {
    STATE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|c| {
            c.vars
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.clone())
        })
}

/// Capture now and install the result (blocking, up to
/// [`CAPTURE_TIMEOUT`] per attempt).
pub fn refresh(options: &CaptureOptions) -> CaptureStatus {
    let capture = capture(options);
    let status = capture.status.clone();
    match status.state.as_str() {
        "captured" => tracing::info!(
            "🐚 [login_env] captured {} variables from {}",
            status.count,
            status.shell.as_deref().unwrap_or("shell")
        ),
        "failed" => tracing::warn!(
            "⚠️ [login_env] capture failed: {}",
            status.error.as_deref().unwrap_or("unknown")
        ),
        _ => {}
    }
    *STATE.write().unwrap_or_else(|e| e.into_inner()) = Some(capture);
    status
}

/// Capture again when there is no capture yet, the options changed, or a
/// watched start-up file is newer than the capture. Returns true when it
/// captured. Running sessions keep the environment they started with.
pub fn refresh_if_stale(options: &CaptureOptions) -> bool {
    let stale = {
        let guard = STATE.read().unwrap_or_else(|e| e.into_inner());
        match guard.as_ref() {
            None => true,
            Some(c) => c.options != *options || watched_changed(&c.watched, c.at),
        }
    };
    if stale {
        refresh(options);
    }
    stale
}

fn watched_changed(watched: &[(PathBuf, Option<SystemTime>)], at: SystemTime) -> bool {
    watched.iter().any(|(path, before)| {
        let now = mtime(path);
        now != *before || now.is_some_and(|t| t > at)
    })
}

fn mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn unix_secs(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn capture(options: &CaptureOptions) -> Capture {
    let at = SystemTime::now();
    let watched: Vec<(PathBuf, Option<SystemTime>)> = watched_files(options)
        .into_iter()
        .map(|p| {
            let t = mtime(&p);
            (p, t)
        })
        .collect();
    let mut result = Capture {
        vars: Vec::new(),
        options: options.clone(),
        status: CaptureStatus::default(),
        watched,
        at,
    };
    if !options.wanted() {
        result.status.state = "not_needed".into();
        return result;
    }
    let attempt = run_capture(options);
    match attempt {
        Ok((shell, vars)) => {
            result.status = CaptureStatus {
                state: "captured".into(),
                shell: Some(shell),
                captured_at: Some(unix_secs(at)),
                count: vars.len(),
                error: None,
            };
            result.vars = vars;
        }
        Err((shell, error)) => {
            result.status = CaptureStatus {
                state: "failed".into(),
                shell,
                captured_at: Some(unix_secs(at)),
                count: 0,
                error: Some(error),
            };
        }
    }
    result
}

type Attempt = Result<(String, Vec<(String, String)>), (Option<String>, String)>;

#[cfg(unix)]
fn run_capture(_options: &CaptureOptions) -> Attempt {
    let shell = login_shell();
    let name = shell_name(&shell);
    let script = format!("printf '\\0%s\\0' {MARKER}; env -0");
    let mut last_error = String::new();
    for flag in ["-ilc", "-lc"] {
        let mut command = Command::new(&shell);
        command.arg(flag).arg(&script);
        match run_with_timeout(command) {
            Ok(stdout) => match parse_records(&stdout) {
                Some(vars) if vars.iter().any(|(k, _)| k == "PATH") => return Ok((name, vars)),
                _ => last_error = format!("{name} {flag} printed no environment"),
            },
            Err(e) => last_error = format!("{name} {flag}: {e}"),
        }
    }
    Err((Some(name), last_error))
}

#[cfg(windows)]
fn run_capture(options: &CaptureOptions) -> Attempt {
    let program = options
        .powershell
        .clone()
        .unwrap_or_else(|| PathBuf::from("powershell.exe"));
    let name = program
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "powershell".into());
    let mut command = Command::new(&program);
    command.args(powershell_args(options));
    match run_with_timeout(command) {
        Ok(stdout) => match parse_records(&stdout) {
            Some(vars) if !vars.is_empty() => Ok((name, vars)),
            _ => Err((Some(name), "PowerShell printed no environment".into())),
        },
        Err(e) => Err((Some(name), e)),
    }
}

/// Arguments for the Windows PowerShell capture.
#[cfg_attr(not(windows), allow(dead_code))]
fn powershell_args(options: &CaptureOptions) -> Vec<String> {
    let mut args = vec!["-NoLogo".to_string(), "-NonInteractive".to_string()];
    if options.skip_startup_files {
        args.push("-NoProfile".into());
    }
    args.push("-Command".into());
    args.push(powershell_script(options.vs_dev_shell));
    args
}

/// The capture script: optionally enter the latest Visual Studio developer
/// shell, then print the marker and every variable as NUL-terminated
/// `NAME=value` records.
fn powershell_script(vs_dev_shell: bool) -> String {
    let mut script = String::from("$ErrorActionPreference = 'SilentlyContinue'; ");
    if vs_dev_shell {
        let arch = if cfg!(target_arch = "aarch64") {
            "arm64"
        } else {
            "amd64"
        };
        script.push_str(&format!(
            "$vswhere = Join-Path ${{env:ProgramFiles(x86)}} \
             'Microsoft Visual Studio\\Installer\\vswhere.exe'; \
             $vs = & $vswhere -latest -products * -property installationPath; \
             if ($vs) {{ Import-Module (Join-Path $vs \
             'Common7\\Tools\\Microsoft.VisualStudio.DevShell.dll'); \
             Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation \
             -DevCmdArguments '-arch={arch}' | Out-Null }}; "
        ));
    }
    script.push_str(&format!(
        "[Console]::Out.Write(\"`0{MARKER}`0\"); \
         Get-ChildItem Env: | ForEach-Object {{ \
         [Console]::Out.Write(\"$($_.Name)=$($_.Value)`0\") }}"
    ));
    script
}

/// The user's login shell: the user database entry, then `$SHELL`, then
/// the platform default. Shells that cannot run `env -0` this way fall
/// back to the default.
#[cfg(unix)]
fn login_shell() -> PathBuf {
    let fallback = if cfg!(target_os = "macos") {
        "/bin/zsh"
    } else {
        "/bin/bash"
    };
    let candidates = [passwd_shell(), std::env::var("SHELL").ok()];
    for candidate in candidates.into_iter().flatten() {
        let path = PathBuf::from(&candidate);
        let known = matches!(
            shell_name(&path).as_str(),
            "zsh" | "bash" | "sh" | "dash" | "ksh" | "fish"
        );
        if known && path.is_absolute() && path.exists() {
            return path;
        }
    }
    PathBuf::from(fallback)
}

/// The name of the user's login shell (`zsh`, `bash`, `fish`, ...): the
/// user database entry, then `$SHELL`. `None` when neither names one.
#[cfg(unix)]
pub fn login_shell_name() -> Option<String> {
    [passwd_shell(), std::env::var("SHELL").ok()]
        .into_iter()
        .flatten()
        .map(|shell| shell_name(Path::new(&shell)))
        .find(|name| !name.is_empty())
}

#[cfg(unix)]
fn passwd_shell() -> Option<String> {
    // SAFETY: getpwuid_r writes into the buffers we own; the returned
    // pointer, when non-null, points into `pwd`/`buf`.
    unsafe {
        let mut pwd: libc::passwd = std::mem::zeroed();
        let mut buf = vec![0 as libc::c_char; 4096];
        let mut result: *mut libc::passwd = std::ptr::null_mut();
        let rc = libc::getpwuid_r(
            libc::getuid(),
            &mut pwd,
            buf.as_mut_ptr(),
            buf.len(),
            &mut result,
        );
        if rc != 0 || result.is_null() || pwd.pw_shell.is_null() {
            return None;
        }
        let shell = std::ffi::CStr::from_ptr(pwd.pw_shell)
            .to_string_lossy()
            .into_owned();
        (!shell.is_empty()).then_some(shell)
    }
}

#[cfg(unix)]
fn shell_name(path: &Path) -> String {
    path.file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Start-up files whose change makes the capture stale.
fn watched_files(options: &CaptureOptions) -> Vec<PathBuf> {
    let Some(home) = dirs::home_dir() else {
        return Vec::new();
    };
    if options.skip_startup_files {
        return Vec::new();
    }
    if cfg!(windows) {
        let docs = home.join("Documents");
        return [
            "PowerShell\\Microsoft.PowerShell_profile.ps1",
            "PowerShell\\profile.ps1",
            "WindowsPowerShell\\Microsoft.PowerShell_profile.ps1",
            "WindowsPowerShell\\profile.ps1",
        ]
        .iter()
        .map(|p| docs.join(p))
        .collect();
    }
    let zdot = std::env::var_os("ZDOTDIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| home.clone());
    let mut files: Vec<PathBuf> = [".zshenv", ".zprofile", ".zshrc", ".zlogin"]
        .iter()
        .map(|f| zdot.join(f))
        .collect();
    files.extend(
        [".bash_profile", ".bash_login", ".bashrc", ".profile"]
            .iter()
            .map(|f| home.join(f)),
    );
    files.extend(fish_startup_files(&home));
    files
}

/// fish reads `config.fish` and every `conf.d/*.fish` under
/// `$XDG_CONFIG_HOME/fish` (default `~/.config/fish`). The `conf.d`
/// directory itself is watched too, so adding or removing a snippet counts
/// as a change.
fn fish_startup_files(home: &Path) -> Vec<PathBuf> {
    let config = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| home.join(".config"))
        .join("fish");
    let conf_d = config.join("conf.d");
    let mut files = vec![config.join("config.fish"), conf_d.clone()];
    if let Ok(entries) = std::fs::read_dir(&conf_d) {
        let mut snippets: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|ext| ext == "fish"))
            .collect();
        snippets.sort();
        files.extend(snippets);
    }
    files
}

/// Run `command` with stdin closed and stderr discarded; stdout after
/// [`CAPTURE_TIMEOUT`] is abandoned and the process tree stopped.
fn run_with_timeout(mut command: Command) -> Result<Vec<u8>, String> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command.spawn().map_err(|e| e.to_string())?;
    let mut stdout = child.stdout.take().ok_or("no stdout")?;
    let reader = std::thread::spawn(move || {
        let mut out = Vec::new();
        let _ = std::io::Read::read_to_end(&mut stdout, &mut out);
        out
    });
    let deadline = Instant::now() + CAPTURE_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(20)),
            Ok(None) => {
                kill_tree(&mut child);
                return Err(format!("timed out after {}s", CAPTURE_TIMEOUT.as_secs()));
            }
            Err(e) => return Err(e.to_string()),
        }
    }
    // Start-up files may leave background jobs holding stdout open.
    kill_tree(&mut child);
    reader.join().map_err(|_| "reader panicked".to_string())
}

fn kill_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        let pid = child.id() as libc::pid_t;
        // SAFETY: signalling our own child's process group.
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// `NAME=value` records after the marker, NUL-separated. `None` when the
/// marker is missing. Invalid and volatile names are dropped.
fn parse_records(stdout: &[u8]) -> Option<Vec<(String, String)>> {
    let text = String::from_utf8_lossy(stdout);
    let marker = format!("\0{MARKER}\0");
    let start = text.find(&marker)? + marker.len();
    let mut vars = Vec::new();
    for record in text[start..].split('\0') {
        let Some((name, value)) = record.split_once('=') else {
            continue;
        };
        let valid = if cfg!(windows) {
            !name.is_empty() && !name.contains(['\r', '\n'])
        } else {
            crate::shell_env::is_valid_name(name)
        };
        if valid && !VOLATILE_NAMES.contains(&name) {
            vars.push((name.to_string(), value.to_string()));
        }
    }
    Some(vars)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_skips_banner_and_drops_invalid_and_volatile_names() {
        let mut out = b"Welcome!\nlast login\n".to_vec();
        out.extend_from_slice(format!("\0{MARKER}\0").as_bytes());
        out.extend_from_slice(b"PATH=/opt/homebrew/bin:/usr/bin\0");
        out.extend_from_slice(b"MULTI=line1\nline2\0");
        out.extend_from_slice(b"PWD=/tmp\0SHLVL=2\0");
        out.extend_from_slice(b"BAD NAME=x\0=novalue\0JAVA_HOME=/opt/jdk\0");
        let vars = parse_records(&out).unwrap();
        let mut expected = vec![
            ("PATH".to_string(), "/opt/homebrew/bin:/usr/bin".to_string()),
            ("MULTI".to_string(), "line1\nline2".to_string()),
        ];
        // Windows allows spaces in variable names; POSIX shells do not.
        if cfg!(windows) {
            expected.push(("BAD NAME".to_string(), "x".to_string()));
        }
        expected.push(("JAVA_HOME".to_string(), "/opt/jdk".to_string()));
        assert_eq!(vars, expected);
        assert!(parse_records(b"no marker here").is_none());
    }

    #[test]
    fn overlay_prefers_captured_values() {
        let mut env = vec![
            ("PATH".to_string(), "/usr/bin".to_string()),
            ("HOME".to_string(), "/h".to_string()),
        ];
        overlay(
            &mut env,
            &[
                ("PATH".to_string(), "/opt/bin:/usr/bin".to_string()),
                ("JAVA_HOME".to_string(), "/jdk".to_string()),
            ],
        );
        assert_eq!(env[0].1, "/opt/bin:/usr/bin");
        assert!(env.iter().any(|(k, v)| k == "JAVA_HOME" && v == "/jdk"));
    }

    #[test]
    fn powershell_script_prints_marker_and_optional_dev_shell() {
        // Default: the profile runs, no developer environment.
        let plain = powershell_args(&CaptureOptions::default());
        assert!(!plain.contains(&"-NoProfile".to_string()));
        assert!(!plain.last().unwrap().contains("Enter-VsDevShell"));
        let skipped = powershell_args(&CaptureOptions {
            skip_startup_files: true,
            ..Default::default()
        });
        assert!(skipped.contains(&"-NoProfile".to_string()));
        let with = powershell_args(&CaptureOptions {
            vs_dev_shell: true,
            ..Default::default()
        });
        let script = with.last().unwrap();
        assert!(script.contains("Enter-VsDevShell"));
        assert!(script.contains(MARKER));
    }

    #[test]
    fn watched_files_change_detection() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join(".zshrc");
        let before = SystemTime::now();
        let watched = vec![(file.clone(), None)];
        assert!(!watched_changed(&watched, before));
        std::fs::write(&file, "export X=1").unwrap();
        assert!(watched_changed(&watched, before));
    }

    // fish runs on macOS and Linux; Windows watches PowerShell profiles.
    #[cfg(unix)]
    #[test]
    fn fish_startup_files_are_watched() {
        // XDG_CONFIG_HOME comes from the process environment, which tests
        // must not change; the default location is checked when it is unset.
        if std::env::var_os("XDG_CONFIG_HOME").is_some() {
            return;
        }
        let home = tempfile::tempdir().unwrap();
        let fish = home.path().join(".config/fish");
        std::fs::create_dir_all(fish.join("conf.d")).unwrap();
        std::fs::write(fish.join("conf.d/b.fish"), "set -gx B 1").unwrap();
        std::fs::write(fish.join("conf.d/a.fish"), "set -gx A 1").unwrap();
        std::fs::write(fish.join("conf.d/notes.txt"), "").unwrap();
        let files = fish_startup_files(home.path());
        assert_eq!(
            files,
            vec![
                fish.join("config.fish"),
                fish.join("conf.d"),
                fish.join("conf.d/a.fish"),
                fish.join("conf.d/b.fish"),
            ]
        );
        // The capture watches them.
        assert!(
            watched_files(&CaptureOptions::default())
                .iter()
                .any(|p| p.ends_with("fish/config.fish"))
        );
        // Creating config.fish after the capture counts as a change.
        let at = SystemTime::now();
        let watched: Vec<_> = files.into_iter().map(|p| (p.clone(), mtime(&p))).collect();
        assert!(!watched_changed(&watched, at));
        std::fs::write(fish.join("config.fish"), "set -gx C 1").unwrap();
        assert!(watched_changed(&watched, at));
    }

    #[test]
    fn skipping_startup_files_skips_the_capture() {
        let options = CaptureOptions {
            skip_startup_files: true,
            ..Default::default()
        };
        assert!(!options.wanted());
        assert_eq!(capture(&options).status.state, "not_needed");
        assert!(CaptureOptions::default().wanted());
    }

    #[cfg(unix)]
    #[test]
    fn capture_runs_the_login_shell() {
        let status = capture(&CaptureOptions::default()).status;
        // CI machines without a usable login shell report a failure instead.
        if status.state == "captured" {
            assert!(status.count > 0);
            assert!(status.shell.is_some());
        } else {
            assert_eq!(status.state, "failed");
            assert!(status.error.is_some());
        }
    }
}
