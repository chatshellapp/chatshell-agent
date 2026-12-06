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
            ShellProfile::PowerShell { edition, .. } => ShellDialect::PowerShell(*edition),
        }
    }

    /// `PowerShell 7.4.6`, `Windows PowerShell 5.1.22621.4391`, `bash`.
    pub fn display_name(&self) -> String {
        match self {
            ShellProfile::Bash => "bash".to_string(),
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
    if !cfg!(windows) {
        return Some(ShellProfile::Bash);
    }
    let system_root = std::env::var_os("SystemRoot")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("C:\\Windows"));
    let program_files = std::env::var_os("ProgramFiles")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("C:\\Program Files"));
    let candidates = Candidates {
        pwsh_install: program_files.join("PowerShell").join("7").join("pwsh.exe"),
        system_powershell: system_root
            .join("System32")
            .join("WindowsPowerShell")
            .join("v1.0")
            .join("powershell.exe"),
    };
    resolve_windows(&path_lookup, &|path| path.is_file(), &candidates, sandboxed)
        .map(ShellProfile::powershell)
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
}
