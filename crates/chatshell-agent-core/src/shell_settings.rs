//! The shell tool's device settings, as a host's Settings page and its
//! turns read and change them: which shell runs commands (and what it
//! resolved to), and the environment commands get.
//!
//! Built on [`crate::shell_env`] (the stored config and the environment
//! policy), [`crate::shell_resolver`] (finding the shell) and
//! [`crate::login_env`] (capturing the login environment). The functions
//! that resolve or capture block: they run the shell. Hosts call them off
//! their async runtime.

use anyhow::Result;
use serde::Serialize;

use crate::login_env::{self, CaptureOptions, CaptureStatus};
use crate::shell_env::{self, BashEnvConfig, BashEnvStore, EnvMode};
use crate::shell_resolver::{self, ShellChoice, ShellInfo, ShellProfile};

/// The device's config; the default when there is no store yet.
pub fn load_config(store: Option<&BashEnvStore>) -> Result<BashEnvConfig> {
    match store {
        Some(store) => store.load(),
        None => Ok(BashEnvConfig::default()),
    }
}

/// The device's shell choice; Automatic when unset or unreadable.
pub fn shell_choice(store: Option<&BashEnvStore>) -> ShellChoice {
    store
        .and_then(|store| store.load().ok())
        .map(|config| config.shell)
        .unwrap_or_default()
}

/// The shell under the device's choice, with resolution notes. Blocking:
/// it probes the PowerShell version on Windows.
pub fn configured_shell(store: Option<&BashEnvStore>) -> (Option<ShellProfile>, Vec<String>) {
    shell_resolver::resolve_shell(&shell_choice(store))
}

/// What Settings and the model are told about `profile`: name, version,
/// path (bash is found on the `PATH` its session gets), sandboxed.
pub fn describe_shell(profile: &ShellProfile, sandboxed: bool, notes: Vec<String>) -> ShellInfo {
    let path = login_env::source_env()
        .into_iter()
        .find(|(name, _)| name == "PATH")
        .map(|(_, value)| value);
    shell_resolver::shell_info(profile, sandboxed, path.as_deref(), notes)
}

/// The shell a turn runs under the device's choice, jailed or not, and
/// what the model is told about it. Blocking.
pub fn turn_shell(
    store: Option<&BashEnvStore>,
    sandboxed: bool,
) -> (Option<ShellProfile>, Option<ShellInfo>) {
    let (profile, notes) = configured_shell(store);
    let info = profile
        .as_ref()
        .map(|profile| describe_shell(profile, sandboxed, notes));
    (profile, info)
}

/// The environment policy a turn's shell sessions apply, after capturing
/// the login environment again if a start-up file changed since the last
/// capture (or, on Windows, the profile options changed). An unreadable
/// config is logged and read as the default. Blocking.
pub fn turn_environment(
    store: Option<&BashEnvStore>,
    shell: Option<&ShellProfile>,
) -> shell_env::EnvPolicy {
    let config = load_config(store).unwrap_or_else(|e| {
        tracing::warn!("Shell environment settings unreadable: {e:#}");
        BashEnvConfig::default()
    });
    login_env::refresh_if_stale(&capture_options(&config, shell));
    config.policy()
}

/// The shell on this device: what it resolved to and the user's choice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ShellView {
    /// `None` when Windows has no usable PowerShell.
    pub info: Option<ShellInfo>,
    pub choice: ShellChoice,
}

/// The shell view for Settings. Blocking.
pub fn shell_view(store: Option<&BashEnvStore>, sandboxed: bool) -> ShellView {
    let (profile, notes) = configured_shell(store);
    ShellView {
        info: profile.map(|profile| describe_shell(&profile, sandboxed, notes)),
        choice: shell_choice(store),
    }
}

/// Save the shell choice (validated), keeping the other settings. New
/// sessions use it.
pub fn set_shell_choice(store: &BashEnvStore, choice: ShellChoice) -> Result<BashEnvConfig> {
    choice.validate()?;
    let current = store.load().unwrap_or_default();
    store.save_config(&BashEnvConfig {
        shell: choice,
        ..current
    })
}

/// Save the environment mode and the capture options, keeping the other
/// settings. New sessions use them.
pub fn set_environment_options(
    store: &BashEnvStore,
    mode: EnvMode,
    skip_startup_files: bool,
    vs_dev_shell: bool,
) -> Result<BashEnvConfig> {
    let current = store.load().unwrap_or_default();
    store.save_config(&BashEnvConfig {
        mode,
        skip_startup_files,
        vs_dev_shell,
        ..current
    })
}

/// Capture options for `config` (Windows runs `shell`'s PowerShell).
pub fn capture_options(config: &BashEnvConfig, shell: Option<&ShellProfile>) -> CaptureOptions {
    let powershell = match shell {
        Some(ShellProfile::PowerShell { program, .. }) => Some(program.clone()),
        _ => None,
    };
    CaptureOptions {
        powershell,
        skip_startup_files: config.skip_startup_files,
        vs_dev_shell: config.vs_dev_shell,
    }
}

/// Capture the login (or PowerShell) environment again now, with the
/// configured shell. Blocking.
pub fn refresh_environment(store: Option<&BashEnvStore>) -> Result<EnvironmentView> {
    let config = load_config(store)?;
    let (shell, _) = configured_shell(store);
    login_env::refresh(&capture_options(&config, shell.as_ref()));
    Ok(environment_view(&config))
}

/// The environment settings for Settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EnvironmentView {
    /// `inherited` (default) or `strict`.
    pub mode: EnvMode,
    /// Strict mode: variables every command receives.
    pub allowlist: Vec<String>,
    /// Strict mode: extra variables passed on this device.
    pub passthrough: Vec<String>,
    /// Strict mode: suggested variables that are set but not passed yet.
    pub suggestions: Vec<String>,
    /// Inherited mode: number of variables commands receive.
    pub passed_count: usize,
    /// Inherited mode: variables present but never passed (they make
    /// programs run code at start-up).
    pub withheld: Vec<String>,
    /// Names whose values are masked in command output (never the values).
    pub masked: Vec<String>,
    /// Do not run the shell's startup files to capture the environment.
    pub skip_startup_files: bool,
    /// Windows: import the Visual Studio developer environment.
    pub vs_dev_shell: bool,
    /// Last login-shell (or PowerShell) capture.
    pub capture: CaptureStatus,
}

/// What `config` gives commands, over the current source environment.
pub fn environment_view(config: &BashEnvConfig) -> EnvironmentView {
    let source = login_env::source_env();
    let env = config.policy().build(&source);
    let suggestions = shell_env::suggestions(|name| shell_env::lookup_in(&source, name))
        .into_iter()
        .filter(|name| !config.passthrough.contains(name))
        .collect();
    let mut masked = shell_env::secret_names(&env);
    masked.sort();
    EnvironmentView {
        mode: config.mode,
        // Platform list: Windows adds its process-startup variables.
        allowlist: shell_env::allowlist()
            .into_iter()
            .map(str::to_string)
            .collect(),
        passthrough: config.passthrough.clone(),
        suggestions,
        passed_count: env.len(),
        withheld: shell_env::withheld_names(&source),
        masked,
        skip_startup_files: config.skip_startup_files,
        vs_dev_shell: config.vs_dev_shell,
        capture: login_env::status(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> (BashEnvStore, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let store = BashEnvStore::new(dir.path().join(shell_env::CONFIG_FILE_NAME));
        (store, dir)
    }

    #[test]
    fn no_store_reads_as_defaults() {
        assert_eq!(load_config(None).unwrap(), BashEnvConfig::default());
        assert_eq!(shell_choice(None), ShellChoice::default());
    }

    #[test]
    fn setters_keep_the_other_settings() {
        let (store, _dir) = store();
        store.save(&["MY_TOKEN".to_string()]).unwrap();
        let saved = set_environment_options(&store, EnvMode::Strict, true, false).unwrap();
        assert_eq!(saved.mode, EnvMode::Strict);
        assert!(saved.skip_startup_files);
        assert_eq!(saved.passthrough, ["MY_TOKEN"]);

        let saved = set_shell_choice(&store, ShellChoice::default()).unwrap();
        assert_eq!(saved.mode, EnvMode::Strict);
        assert_eq!(saved.passthrough, ["MY_TOKEN"]);
        assert_eq!(shell_choice(Some(&store)), ShellChoice::default());
    }

    #[test]
    fn capture_options_follow_the_config() {
        let config = BashEnvConfig {
            skip_startup_files: true,
            vs_dev_shell: true,
            ..Default::default()
        };
        let options = capture_options(&config, Some(&ShellProfile::Bash));
        assert_eq!(options.powershell, None);
        assert!(options.skip_startup_files);
        assert!(options.vs_dev_shell);
    }

    #[test]
    fn the_view_lists_strict_passthrough_and_suggestions_apart() {
        let config = BashEnvConfig {
            mode: EnvMode::Strict,
            passthrough: vec!["CHATSHELL_TEST_PASS".to_string()],
            ..Default::default()
        };
        let view = environment_view(&config);
        assert_eq!(view.mode, EnvMode::Strict);
        assert_eq!(view.passthrough, ["CHATSHELL_TEST_PASS"]);
        assert!(
            !view
                .suggestions
                .contains(&"CHATSHELL_TEST_PASS".to_string())
        );
        assert!(!view.allowlist.is_empty());
        let mut sorted = view.masked.clone();
        sorted.sort();
        assert_eq!(view.masked, sorted);
    }
}
