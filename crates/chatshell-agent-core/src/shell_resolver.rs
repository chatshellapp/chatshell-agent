//! Which shell the bash tool runs on this platform (ADR 11 Decision 1).
//!
//! macOS and Linux run `bash` from `PATH`. Windows runs PowerShell:
//! `pwsh` (`PATH`, then the standard install), then Windows PowerShell
//! (`PATH`, then System32) — never `cmd.exe` and never a `bash` found on
//! `PATH` (PS-1). Without a shell the tool is not registered.
//!
//! Under a sandbox, a Store-installed PowerShell (a `WindowsApps` package)
//! cannot start inside the MXC container, so it is swapped for an
//! unpackaged one; unsandboxed runs keep the user's `PATH` order (PS-10).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

use crate::shell_dialect::{PsEdition, ShellDialect};

/// The shell the bash tool runs, and what the model is told about it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ShellProfile {
    /// `bash` from `PATH` (macOS, Linux).
    #[default]
    Bash,
    /// `zsh` from `PATH` (macOS, Linux), started with `-f` (no startup
    /// files; the captured environment already holds what they set).
    Zsh,
    /// A PowerShell executable (Windows).
    PowerShell {
        program: PathBuf,
        edition: PsEdition,
        /// `7.4.6`, `5.1.22621.4391`; `None` when the probe failed.
        version: Option<String>,
    },
}

impl ShellProfile {
    pub fn dialect(&self) -> ShellDialect {
        match self {
            ShellProfile::Bash => ShellDialect::Bash,
            ShellProfile::Zsh => ShellDialect::Zsh,
            ShellProfile::PowerShell { edition, .. } => ShellDialect::PowerShell(*edition),
        }
    }

    /// `PowerShell 7.4.6`, `Windows PowerShell 5.1.22621.4391`, `bash`.
    pub fn display_name(&self) -> String {
        match self {
            ShellProfile::Bash => "bash".to_string(),
            ShellProfile::Zsh => "zsh".to_string(),
            ShellProfile::PowerShell {
                edition, version, ..
            } => {
                let name = match edition {
                    PsEdition::Core => "PowerShell",
                    PsEdition::Desktop => "Windows PowerShell",
                };
                match version {
                    Some(version) => format!("{name} {version}"),
                    None => name.to_string(),
                }
            }
        }
    }

    /// A PowerShell profile for `program`, its edition from the file name
    /// and its version probed (cached per path).
    pub fn powershell(program: PathBuf) -> Self {
        let edition = edition_of(&program);
        let version = probe_version(&program);
        ShellProfile::PowerShell {
            program,
            edition,
            version,
        }
    }
}

/// `pwsh` is PowerShell 7+; anything else (`powershell.exe`) is 5.1.
pub fn edition_of(program: &Path) -> PsEdition {
    let stem = program
        .file_stem()
        .map(|s| s.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if stem == "pwsh" {
        PsEdition::Core
    } else {
        PsEdition::Desktop
    }
}

/// The bash tool's shell on this platform. `sandboxed`: the conversation
/// runs it in the OS sandbox (selects an unpackaged PowerShell). `None`
/// when Windows has no PowerShell: the tool is not registered.
pub fn platform_shell(sandboxed: bool) -> Option<ShellProfile> {
    resolve_shell(&ShellChoice::Auto, sandboxed).0
}

/// The fixed install locations the ladder falls back to.
#[derive(Debug, Clone)]
pub struct Candidates {
    /// `C:\Program Files\PowerShell\7\pwsh.exe`
    pub pwsh_install: PathBuf,
    /// `C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe`
    pub system_powershell: PathBuf,
}

/// The Windows ladder: `pwsh` (`PATH`, install) -> `powershell` (`PATH`,
/// System32) -> none. `lookup(name)` lists `PATH` hits for an executable
/// name in order; `exists` checks a fixed location. Under a sandbox, Store
/// packages are skipped.
pub fn resolve_windows(
    lookup: &dyn Fn(&str) -> Vec<PathBuf>,
    exists: &dyn Fn(&Path) -> bool,
    candidates: &Candidates,
    sandboxed: bool,
) -> Option<PathBuf> {
    let usable = |path: &PathBuf| !sandboxed || !is_store_powershell(path);
    let pick = |name: &str, fixed: &Path| {
        lookup(name).into_iter().find(usable).or_else(|| {
            (exists(fixed) && usable(&fixed.to_path_buf())).then(|| fixed.to_path_buf())
        })
    };
    pick("pwsh.exe", &candidates.pwsh_install)
        .or_else(|| pick("powershell.exe", &candidates.system_powershell))
}

/// Whether `path` is a Store-packaged PowerShell (or its `WindowsApps`
/// execution alias), which cannot run inside the MXC container.
pub fn is_store_powershell(path: &Path) -> bool {
    let spelled = |p: &Path| {
        p.to_string_lossy()
            .split(['\\', '/'])
            .skip_while(|part| !part.eq_ignore_ascii_case("WindowsApps"))
            .nth(1)
            .is_some_and(|part| {
                part.eq_ignore_ascii_case("pwsh.exe")
                    || part.eq_ignore_ascii_case("powershell.exe")
                    || part
                        .to_ascii_lowercase()
                        .starts_with("microsoft.powershell")
            })
    };
    spelled(path) || std::fs::canonicalize(path).is_ok_and(|resolved| spelled(&resolved))
}

/// `PATH` hits for `name`, in order.
fn path_lookup(name: &str) -> Vec<PathBuf> {
    let Some(path) = std::env::var_os("PATH") else {
        return Vec::new();
    };
    std::env::split_paths(&path)
        .map(|dir| dir.join(name))
        .filter(|candidate| candidate.is_file())
        .collect()
}

/// `$PSVersionTable.PSVersion` of `program`, probed once per path.
fn probe_version(program: &Path) -> Option<String> {
    static CACHE: LazyLock<Mutex<HashMap<PathBuf, Option<String>>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    if let Some(hit) = CACHE.lock().unwrap_or_else(|e| e.into_inner()).get(program) {
        return hit.clone();
    }
    let version = run_version_probe(program, Duration::from_secs(10));
    CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(program.to_path_buf(), version.clone());
    version
}

fn run_version_probe(program: &Path, timeout: Duration) -> Option<String> {
    let mut command = std::process::Command::new(program);
    command
        .args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "$PSVersionTable.PSVersion.ToString()",
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(crate::tools::powershell_driver::CREATE_NO_WINDOW);
    }
    let mut child = command.spawn().ok()?;
    let deadline = std::time::Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
        }
    }
    let output = child.wait_with_output().ok()?;
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    let valid = !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_ascii_digit() || c == '.' || c.is_ascii_alphabetic() || c == '-');
    valid.then_some(text)
}

/// The user's shell choice (Settings > Permissions > Shell), kept per
/// device with the shell environment settings.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ShellChoice {
    /// macOS and Linux: the user's login shell (zsh or bash; others fall
    /// back to bash). Windows, which has no login shell: `pwsh`, then
    /// Windows PowerShell.
    #[default]
    Auto,
    /// macOS, Linux: bash.
    Bash,
    /// macOS, Linux: zsh (`zsh -f`).
    Zsh,
    /// Windows: PowerShell 7 (`pwsh.exe`).
    #[serde(rename = "powershell7")]
    PowerShell7,
    /// Windows: Windows PowerShell 5.1 (`powershell.exe`).
    #[serde(rename = "windows_powershell")]
    WindowsPowerShell,
    /// Windows: a PowerShell executable at `path` (`pwsh.exe` or
    /// `powershell.exe`).
    Custom { path: String },
}

/// Why a custom shell path is refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ShellChoiceError {
    #[error("Only PowerShell can be chosen: the file must be pwsh.exe or powershell.exe")]
    NotPowerShell,
    #[error("The shell path must be absolute")]
    NotAbsolute,
    #[error("This shell can only be chosen on Windows")]
    WrongPlatform,
}

impl ShellChoice {
    /// Whether this choice can be saved on this platform (a missing file
    /// is allowed: it falls back to Auto with a note).
    pub fn validate(&self) -> Result<(), ShellChoiceError> {
        match self {
            ShellChoice::Auto => Ok(()),
            ShellChoice::Bash | ShellChoice::Zsh if cfg!(windows) => {
                Err(ShellChoiceError::WrongPlatform)
            }
            ShellChoice::Bash | ShellChoice::Zsh => Ok(()),
            _ if !cfg!(windows) => Err(ShellChoiceError::WrongPlatform),
            ShellChoice::PowerShell7 | ShellChoice::WindowsPowerShell => Ok(()),
            ShellChoice::Custom { path } => validate_custom(path, true),
        }
    }
}

/// A custom PowerShell path: absolute, named `pwsh.exe` or
/// `powershell.exe` (`bash.exe`, `cmd.exe` and the rest are refused).
fn validate_custom(path: &str, windows: bool) -> Result<(), ShellChoiceError> {
    let name = path
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase();
    if !matches!(name.as_str(), "pwsh.exe" | "powershell.exe") {
        return Err(ShellChoiceError::NotPowerShell);
    }
    let absolute = if windows {
        let bytes = path.as_bytes();
        (bytes.len() > 2 && bytes[1] == b':' && matches!(bytes[2], b'\\' | b'/'))
            || path.starts_with("\\\\")
    } else {
        path.starts_with('/')
    };
    if !absolute {
        return Err(ShellChoiceError::NotAbsolute);
    }
    Ok(())
}

/// The shell a choice resolved to, with what happened on the way.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolution {
    pub program: Option<PathBuf>,
    /// Plain-language notes for Settings: a Store package swapped under
    /// the sandbox, a missing choice that fell back to Auto.
    pub notes: Vec<String>,
}

/// Resolve `choice` on Windows. Explicit choices get the Store-package
/// swap under a sandbox too (an unpackaged install of the same edition);
/// a choice that cannot be found falls back to Auto, with a note.
pub fn resolve_windows_choice(
    choice: &ShellChoice,
    lookup: &dyn Fn(&str) -> Vec<PathBuf>,
    exists: &dyn Fn(&Path) -> bool,
    candidates: &Candidates,
    sandboxed: bool,
) -> Resolution {
    let mut notes = Vec::new();
    let auto = |notes: &mut Vec<String>| {
        let program = resolve_windows(lookup, exists, candidates, sandboxed);
        if sandboxed
            && let Some(unsandboxed) = resolve_windows(lookup, exists, candidates, false)
            && Some(&unsandboxed) != program.as_ref()
            && is_store_powershell(&unsandboxed)
        {
            notes.push(format!(
                "{} is a Microsoft Store package, which cannot run inside the sandbox; \
                 sandboxed commands use {} instead.",
                unsandboxed.display(),
                program
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "no PowerShell".into())
            ));
        }
        program
    };
    // One edition: `PATH` hits, then the fixed install; the Store swap
    // keeps the edition when an unpackaged copy exists.
    let edition = |name: &str, fixed: &Path, notes: &mut Vec<String>| {
        let hits: Vec<PathBuf> = lookup(name)
            .into_iter()
            .chain(exists(fixed).then(|| fixed.to_path_buf()))
            .collect();
        let first = hits.first().cloned()?;
        if !sandboxed || !is_store_powershell(&first) {
            return Some(first);
        }
        let swapped = hits.into_iter().find(|p| !is_store_powershell(p));
        notes.push(match &swapped {
            Some(swapped) => format!(
                "{} is a Microsoft Store package, which cannot run inside the sandbox; \
                 sandboxed commands use {} instead.",
                first.display(),
                swapped.display()
            ),
            None => format!(
                "{} is a Microsoft Store package, which cannot run inside the sandbox.",
                first.display()
            ),
        });
        swapped
    };
    let chosen = match choice {
        ShellChoice::Auto | ShellChoice::Bash | ShellChoice::Zsh => {
            return Resolution {
                program: auto(&mut notes),
                notes,
            };
        }
        ShellChoice::PowerShell7 => edition("pwsh.exe", &candidates.pwsh_install, &mut notes),
        ShellChoice::WindowsPowerShell => {
            edition("powershell.exe", &candidates.system_powershell, &mut notes)
        }
        ShellChoice::Custom { path } => {
            let path = PathBuf::from(path);
            if validate_custom(&path.to_string_lossy(), true).is_err() || !exists(&path) {
                None
            } else if sandboxed && is_store_powershell(&path) {
                notes.push(format!(
                    "{} is a Microsoft Store package, which cannot run inside the sandbox.",
                    path.display()
                ));
                None
            } else {
                Some(path)
            }
        }
    };
    match chosen {
        Some(program) => Resolution {
            program: Some(program),
            notes,
        },
        None => {
            notes.push(format!(
                "The chosen shell ({}) was not found or cannot be used; new sessions use \
                 Automatic instead.",
                choice_label(choice)
            ));
            Resolution {
                program: auto(&mut notes),
                notes,
            }
        }
    }
}

fn choice_label(choice: &ShellChoice) -> String {
    match choice {
        ShellChoice::Auto => "Automatic".into(),
        ShellChoice::Bash => "bash".into(),
        ShellChoice::Zsh => "zsh".into(),
        ShellChoice::PowerShell7 => "PowerShell 7".into(),
        ShellChoice::WindowsPowerShell => "Windows PowerShell 5.1".into(),
        ShellChoice::Custom { path } => path.clone(),
    }
}

/// The Windows install locations.
fn windows_candidates() -> Candidates {
    let system_root = std::env::var_os("SystemRoot")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("C:\\Windows"));
    let program_files = std::env::var_os("ProgramFiles")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("C:\\Program Files"));
    Candidates {
        pwsh_install: program_files.join("PowerShell").join("7").join("pwsh.exe"),
        system_powershell: system_root
            .join("System32")
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe"),
    }
}

/// The bash tool's shell under `choice`, with resolution notes. `None`
/// profile when Windows has no usable PowerShell.
pub fn resolve_shell(choice: &ShellChoice, sandboxed: bool) -> (Option<ShellProfile>, Vec<String>) {
    if !cfg!(windows) {
        #[cfg(unix)]
        let login = crate::login_env::login_shell_name();
        #[cfg(not(unix))]
        let login: Option<String> = None;
        return resolve_posix(
            choice,
            &|name| path_lookup(name).into_iter().next(),
            login.as_deref(),
        );
    }
    let resolution = resolve_windows_choice(
        choice,
        &path_lookup,
        &|path| path.is_file(),
        &windows_candidates(),
        sandboxed,
    );
    (
        resolution.program.map(ShellProfile::powershell),
        resolution.notes,
    )
}

/// macOS and Linux: Automatic follows the user's login shell (`login`,
/// its name), and bash or zsh can be chosen outright. A login shell
/// ChatShell cannot run commands in (fish, sh, ksh, ...) and a missing
/// zsh both fall back to bash, with a note. `find` locates an executable.
pub fn resolve_posix(
    choice: &ShellChoice,
    find: &dyn Fn(&str) -> Option<PathBuf>,
    login: Option<&str>,
) -> (Option<ShellProfile>, Vec<String>) {
    let zsh = |why: &str| {
        if find("zsh").is_some() {
            (Some(ShellProfile::Zsh), Vec::new())
        } else {
            (
                Some(ShellProfile::Bash),
                vec![format!(
                    "{why}zsh was not found on PATH; new sessions use bash instead."
                )],
            )
        }
    };
    match choice {
        ShellChoice::Zsh => zsh(""),
        ShellChoice::Auto => match login {
            Some("zsh") => zsh("Your login shell is zsh, but "),
            Some("bash") | None => (Some(ShellProfile::Bash), Vec::new()),
            Some(other) => (
                Some(ShellProfile::Bash),
                vec![format!(
                    "Your login shell is {other}, which commands cannot run in yet; new sessions \
                     use bash instead."
                )],
            ),
        },
        _ => (Some(ShellProfile::Bash), Vec::new()),
    }
}

/// What Settings and the model are told about the shell.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShellInfo {
    /// `bash`, `PowerShell`, `Windows PowerShell`.
    pub name: String,
    pub version: Option<String>,
    /// The executable, when it was found.
    pub path: Option<String>,
    /// Commands run in the OS sandbox.
    pub sandboxed: bool,
    pub notes: Vec<String>,
}

impl ShellInfo {
    /// `bash 5.2.37 — /opt/homebrew/bin/bash — sandboxed`.
    pub fn summary(&self) -> String {
        let mut parts = vec![match &self.version {
            Some(version) => format!("{} {version}", self.name),
            None => self.name.clone(),
        }];
        if let Some(path) = &self.path {
            parts.push(path.clone());
        }
        parts.push(
            if self.sandboxed {
                "sandboxed"
            } else {
                "not sandboxed"
            }
            .into(),
        );
        parts.join(" \u{2014} ")
    }
}

/// Describe `profile`. Bash is looked up on `path_var` (the `PATH` its
/// session gets) and its version probed once per path.
pub fn shell_info(
    profile: &ShellProfile,
    sandboxed: bool,
    path_var: Option<&str>,
    notes: Vec<String>,
) -> ShellInfo {
    match profile {
        ShellProfile::Bash | ShellProfile::Zsh => {
            let name = profile.display_name();
            let program = path_var.and_then(|path| {
                std::env::split_paths(path)
                    .map(|dir| dir.join(&name))
                    .find(|candidate| candidate.is_file())
            });
            let version = program.as_deref().and_then(probe_posix_version);
            ShellInfo {
                name,
                version,
                path: program.map(|p| p.display().to_string()),
                sandboxed,
                notes,
            }
        }
        ShellProfile::PowerShell {
            program,
            edition,
            version,
        } => ShellInfo {
            name: match edition {
                PsEdition::Core => "PowerShell".into(),
                PsEdition::Desktop => "Windows PowerShell".into(),
            },
            version: version.clone(),
            path: Some(program.display().to_string()),
            sandboxed,
            notes,
        },
    }
}

/// The version from `bash --version` / `zsh --version`, probed once per
/// path.
fn probe_posix_version(program: &Path) -> Option<String> {
    static CACHE: LazyLock<Mutex<HashMap<PathBuf, Option<String>>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    if let Some(hit) = CACHE.lock().unwrap_or_else(|e| e.into_inner()).get(program) {
        return hit.clone();
    }
    let version = std::process::Command::new(program)
        .arg("--version")
        .stdin(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .output()
        .ok()
        .and_then(|output| parse_posix_version(&String::from_utf8_lossy(&output.stdout)));
    CACHE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(program.to_path_buf(), version.clone());
    version
}

/// `GNU bash, version 5.2.37(1)-release (aarch64-apple-darwin24.0)` ->
/// `5.2.37`; `zsh 5.9 (arm64-apple-darwin24.0)` -> `5.9`.
fn parse_posix_version(text: &str) -> Option<String> {
    let line = text.lines().next()?;
    let rest = match line.split_once("version ") {
        Some((_, rest)) => rest,
        None => line.strip_prefix("zsh ")?,
    };
    let version: String = rest
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    (!version.is_empty()).then_some(version)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidates() -> Candidates {
        Candidates {
            pwsh_install: PathBuf::from("C:/Program Files/PowerShell/7/pwsh.exe"),
            system_powershell: PathBuf::from(
                "C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
            ),
        }
    }

    fn resolve(path: &[(&str, &[&str])], fixed: &[&str], sandboxed: bool) -> Option<PathBuf> {
        let lookup = |name: &str| {
            path.iter()
                .filter(|(n, _)| *n == name)
                .flat_map(|(_, hits)| hits.iter().map(PathBuf::from))
                .collect()
        };
        let exists = |p: &Path| fixed.iter().any(|f| Path::new(f) == p);
        resolve_windows(&lookup, &exists, &candidates(), sandboxed)
    }

    #[test]
    fn pwsh_wins_then_windows_powershell() {
        assert_eq!(
            resolve(&[("pwsh.exe", &["D:/tools/pwsh.exe"])], &[], false),
            Some(PathBuf::from("D:/tools/pwsh.exe"))
        );
        assert_eq!(
            resolve(&[], &["C:/Program Files/PowerShell/7/pwsh.exe"], false),
            Some(PathBuf::from("C:/Program Files/PowerShell/7/pwsh.exe"))
        );
        assert_eq!(
            resolve(
                &[("powershell.exe", &["C:/x/powershell.exe"])],
                &["C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"],
                false
            ),
            Some(PathBuf::from("C:/x/powershell.exe"))
        );
        assert_eq!(
            resolve(
                &[],
                &["C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"],
                false
            ),
            Some(PathBuf::from(
                "C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
            ))
        );
        assert_eq!(resolve(&[], &[], false), None);
    }

    #[test]
    fn bash_and_cmd_on_path_are_never_selected() {
        assert_eq!(
            resolve(
                &[
                    ("bash.exe", &["C:/Program Files/Git/bin/bash.exe"]),
                    ("cmd.exe", &["C:/Windows/System32/cmd.exe"]),
                ],
                &[],
                false
            ),
            None
        );
    }

    #[test]
    fn store_powershell_is_swapped_only_under_a_sandbox() {
        let store = "C:/Users/me/AppData/Local/Microsoft/WindowsApps/pwsh.exe";
        let path: &[(&str, &[&str])] = &[("pwsh.exe", &[store])];
        let fixed = &["C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"];
        assert_eq!(resolve(path, fixed, false), Some(PathBuf::from(store)));
        assert_eq!(
            resolve(path, fixed, true),
            Some(PathBuf::from(
                "C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
            ))
        );
        let packaged =
            "C:/Program Files/WindowsApps/Microsoft.PowerShell_7.4.6.0_x64__8wekyb3d8bbwe/pwsh.exe";
        assert!(is_store_powershell(Path::new(packaged)));
        assert!(is_store_powershell(Path::new(store)));
        assert!(!is_store_powershell(Path::new(
            "C:/Program Files/PowerShell/7/pwsh.exe"
        )));
        // WindowsApps also holds unrelated frameworks.
        assert!(!is_store_powershell(Path::new(
            "C:/Program Files/WindowsApps/Microsoft.VCLibs/x.exe"
        )));
    }

    #[test]
    fn editions_come_from_the_program_name() {
        assert_eq!(edition_of(Path::new("C:/x/pwsh.exe")), PsEdition::Core);
        assert_eq!(
            edition_of(Path::new("/usr/local/bin/pwsh")),
            PsEdition::Core
        );
        assert_eq!(
            edition_of(Path::new(
                "C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
            )),
            PsEdition::Desktop
        );
        let profile = ShellProfile::PowerShell {
            program: PathBuf::from("pwsh"),
            edition: PsEdition::Core,
            version: Some("7.4.6".into()),
        };
        assert_eq!(profile.display_name(), "PowerShell 7.4.6");
        assert_eq!(profile.dialect(), ShellDialect::PowerShell(PsEdition::Core));
        assert_eq!(ShellProfile::Bash.dialect(), ShellDialect::Bash);
    }

    fn choose(
        choice: ShellChoice,
        path: &[(&str, &[&str])],
        fixed: &[&str],
        sandboxed: bool,
    ) -> Resolution {
        let lookup = |name: &str| {
            path.iter()
                .filter(|(n, _)| *n == name)
                .flat_map(|(_, hits)| hits.iter().map(PathBuf::from))
                .collect()
        };
        let exists = |p: &Path| fixed.iter().any(|f| Path::new(f) == p);
        resolve_windows_choice(&choice, &lookup, &exists, &candidates(), sandboxed)
    }

    const SYSTEM_PS: &str = "C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe";
    const PWSH: &str = "C:/Program Files/PowerShell/7/pwsh.exe";

    #[test]
    fn each_choice_picks_its_edition() {
        let fixed = &[SYSTEM_PS, PWSH];
        assert_eq!(
            choose(ShellChoice::Auto, &[], fixed, false).program,
            Some(PathBuf::from(PWSH))
        );
        assert_eq!(
            choose(ShellChoice::WindowsPowerShell, &[], fixed, false).program,
            Some(PathBuf::from(SYSTEM_PS))
        );
        assert_eq!(
            choose(ShellChoice::PowerShell7, &[], fixed, false).program,
            Some(PathBuf::from(PWSH))
        );
        let custom = "D:/tools/pwsh.exe";
        let resolution = choose(
            ShellChoice::Custom {
                path: custom.into(),
            },
            &[],
            &[SYSTEM_PS, custom],
            false,
        );
        assert_eq!(resolution.program, Some(PathBuf::from(custom)));
        assert!(resolution.notes.is_empty());
    }

    #[test]
    fn a_missing_choice_falls_back_to_auto_with_a_note() {
        let resolution = choose(ShellChoice::PowerShell7, &[], &[SYSTEM_PS], false);
        assert_eq!(resolution.program, Some(PathBuf::from(SYSTEM_PS)));
        assert!(resolution.notes[0].contains("PowerShell 7"));
        let resolution = choose(
            ShellChoice::Custom {
                path: "D:/gone/pwsh.exe".into(),
            },
            &[],
            &[SYSTEM_PS],
            false,
        );
        assert_eq!(resolution.program, Some(PathBuf::from(SYSTEM_PS)));
        assert!(resolution.notes[0].contains("D:/gone/pwsh.exe"));
    }

    #[test]
    fn explicit_choices_swap_store_packages_under_a_sandbox() {
        let store = "C:/Users/me/AppData/Local/Microsoft/WindowsApps/pwsh.exe";
        let path: &[(&str, &[&str])] = &[("pwsh.exe", &[store])];
        let unsandboxed = choose(ShellChoice::PowerShell7, path, &[PWSH], false);
        assert_eq!(unsandboxed.program, Some(PathBuf::from(store)));
        let sandboxed = choose(ShellChoice::PowerShell7, path, &[PWSH], true);
        assert_eq!(sandboxed.program, Some(PathBuf::from(PWSH)));
        assert!(sandboxed.notes[0].contains("Microsoft Store"));
        // Auto names the swap too.
        let auto = choose(ShellChoice::Auto, path, &[SYSTEM_PS], true);
        assert_eq!(auto.program, Some(PathBuf::from(SYSTEM_PS)));
        assert!(auto.notes[0].contains("Microsoft Store"));
    }

    #[test]
    fn custom_paths_must_be_powershell() {
        assert_eq!(validate_custom("C:\\tools\\pwsh.exe", true), Ok(()));
        assert_eq!(validate_custom("C:/x/PowerShell.exe", true), Ok(()));
        assert_eq!(
            validate_custom("C:\\Program Files\\Git\\bin\\bash.exe", true),
            Err(ShellChoiceError::NotPowerShell)
        );
        assert_eq!(
            validate_custom("C:\\Windows\\System32\\cmd.exe", true),
            Err(ShellChoiceError::NotPowerShell)
        );
        assert_eq!(
            validate_custom("pwsh.exe", true),
            Err(ShellChoiceError::NotAbsolute)
        );
    }

    #[test]
    fn bash_versions_and_summaries_read_plainly() {
        assert_eq!(
            parse_posix_version("GNU bash, version 5.2.37(1)-release (aarch64-apple-darwin24.0)\n"),
            Some("5.2.37".into())
        );
        assert_eq!(parse_posix_version("garbage"), None);
        let info = ShellInfo {
            name: "bash".into(),
            version: Some("5.2.37".into()),
            path: Some("/opt/homebrew/bin/bash".into()),
            sandboxed: true,
            notes: Vec::new(),
        };
        assert_eq!(
            info.summary(),
            "bash 5.2.37 \u{2014} /opt/homebrew/bin/bash \u{2014} sandboxed"
        );
    }

    #[cfg(unix)]
    #[test]
    fn bash_is_found_on_the_session_path() {
        let info = shell_info(
            &ShellProfile::Bash,
            false,
            Some("/bin:/usr/bin"),
            Vec::new(),
        );
        assert_eq!(info.name, "bash");
        assert!(info.path.is_some_and(|p| p.ends_with("/bash")));
        assert!(info.version.is_some());
    }

    #[test]
    fn shell_choices_serialize_as_tagged_objects() {
        assert_eq!(
            serde_json::to_value(ShellChoice::Custom {
                path: "C:/x/pwsh.exe".into()
            })
            .unwrap(),
            serde_json::json!({ "kind": "custom", "path": "C:/x/pwsh.exe" })
        );
        assert_eq!(
            serde_json::from_value::<ShellChoice>(serde_json::json!({ "kind": "powershell7" }))
                .unwrap(),
            ShellChoice::PowerShell7
        );
    }

    #[test]
    fn automatic_follows_the_login_shell() {
        let found = |name: &str| (name == "zsh").then(|| PathBuf::from("/bin/zsh"));
        let missing = |_: &str| None;
        let auto = |login, find: &dyn Fn(&str) -> Option<PathBuf>| {
            resolve_posix(&ShellChoice::Auto, find, login)
        };
        assert_eq!(
            auto(Some("zsh"), &found),
            (Some(ShellProfile::Zsh), Vec::new())
        );
        assert_eq!(
            auto(Some("bash"), &found),
            (Some(ShellProfile::Bash), Vec::new())
        );
        assert_eq!(auto(None, &found), (Some(ShellProfile::Bash), Vec::new()));
        let (profile, notes) = auto(Some("zsh"), &missing);
        assert_eq!(profile, Some(ShellProfile::Bash));
        assert!(notes[0].contains("login shell is zsh"), "{notes:?}");
        let (profile, notes) = auto(Some("fish"), &found);
        assert_eq!(profile, Some(ShellProfile::Bash));
        assert!(notes[0].contains("login shell is fish"), "{notes:?}");
    }

    #[test]
    fn zsh_is_chosen_only_when_installed() {
        let found = |name: &str| (name == "zsh").then(|| PathBuf::from("/bin/zsh"));
        let missing = |_: &str| None;
        assert_eq!(
            resolve_posix(&ShellChoice::Zsh, &found, Some("bash")),
            (Some(ShellProfile::Zsh), Vec::new())
        );
        let (profile, notes) = resolve_posix(&ShellChoice::Zsh, &missing, None);
        assert_eq!(profile, Some(ShellProfile::Bash));
        assert!(notes[0].contains("zsh was not found"));
        // An explicit bash ignores the login shell.
        assert_eq!(
            resolve_posix(&ShellChoice::Bash, &found, Some("zsh")).0,
            Some(ShellProfile::Bash)
        );
        assert_eq!(ShellProfile::Zsh.dialect(), ShellDialect::Zsh);
        assert_eq!(
            parse_posix_version("zsh 5.9 (arm64-apple-darwin24.0)\n"),
            Some("5.9".into())
        );
    }
}
