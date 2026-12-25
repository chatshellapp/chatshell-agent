//! Environment of the shell child process (bash, or PowerShell on Windows).
//!
//! Two modes, chosen per device:
//!
//! - **Inherited** (default): commands receive the user's environment (the
//!   login-shell capture merged over the app environment, see
//!   [`crate::login_env`]) minus a short filter: variables that make a
//!   program run code at start-up ([`is_hijack_name`]) and ChatShell's own
//!   configuration and credentials ([`is_own_name`]). Secret values that do
//!   reach commands are masked in tool output ([`crate::secret_mask`]).
//! - **Strict**: a small allowlist plus the variables the user chose to
//!   pass through on this device.
//!
//! Which variables exist is a property of the device, not of a
//! conversation, so the config is a per-device file next to the other
//! device-local stores and never syncs.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Variables every bash session receives (when set in the app).
pub const BASE_ALLOWLIST: &[&str] = &[
    "PATH", "HOME", "USER", "SHELL", "LANG", "LC_ALL", "TERM", "TZ", "TMPDIR",
];

/// Additional variables Windows processes need to start and find the user
/// profile (the MXC process container rejects a child environment missing
/// `SYSTEMROOT` or `LOCALAPPDATA`). Windows names are case-insensitive.
pub const WINDOWS_ALLOWLIST: &[&str] = &[
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "USERNAME",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "COMMONPROGRAMFILES",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
];

/// Variables every bash session receives on this platform.
pub fn allowlist() -> Vec<&'static str> {
    allowlist_for(cfg!(windows))
}

fn allowlist_for(windows: bool) -> Vec<&'static str> {
    let mut names = BASE_ALLOWLIST.to_vec();
    if windows {
        names.extend_from_slice(WINDOWS_ALLOWLIST);
    }
    names
}

fn is_allowlisted(name: &str) -> bool {
    allowlist()
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(name))
}

/// Variables commonly needed by developer workflows; offered as
/// suggestions when they are set in the app environment. Append-only.
pub const SUGGESTED_PASSTHROUGH: &[&str] = &[
    "SSH_AUTH_SOCK",
    "JAVA_HOME",
    "GOPATH",
    "GOROOT",
    "NVM_DIR",
    "NVM_BIN",
    "PYENV_ROOT",
    "RUSTUP_HOME",
    "CARGO_HOME",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "ANDROID_HOME",
    "DOCKER_HOST",
    "EDITOR",
    "LC_CTYPE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "all_proxy",
];

/// File name of the per-device config inside the app data directory.
pub const CONFIG_FILE_NAME: &str = "bash_environment.json";

/// Name fragments that mark a variable as a likely secret. Such names are
/// never suggested and never named in hints (a user may still pass one
/// through explicitly).
const SECRET_MARKERS: &[&str] = &["KEY", "SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL"];

/// True when `name` looks like it holds a secret.
pub fn is_secret_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    SECRET_MARKERS.iter().any(|marker| upper.contains(marker))
}

/// True for a syntactically valid environment variable name.
pub fn is_valid_name(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// True when `value` has the shape of a credential: a known token prefix,
/// an AWS access key id, a JWT, a URL carrying a password, or a PEM block.
pub fn is_secret_value(value: &str) -> bool {
    let v = value.trim();
    if v.len() < 8 {
        return false;
    }
    const PREFIXES: &[&str] = &[
        "sk-",
        "ghp_",
        "gho_",
        "ghu_",
        "ghs_",
        "ghr_",
        "github_pat_",
        "glpat-",
        "xoxa-",
        "xoxb-",
        "xoxp-",
        "xoxr-",
        "xoxs-",
        "AIza",
        "npm_",
        "hf_",
        "pypi-",
    ];
    if PREFIXES.iter().any(|prefix| v.starts_with(prefix)) && v.len() >= 16 {
        return true;
    }
    if (v.starts_with("AKIA") || v.starts_with("ASIA"))
        && v.len() == 20
        && v.chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
    {
        return true;
    }
    if v.contains("-----BEGIN ") {
        return true;
    }
    if is_jwt(v) {
        return true;
    }
    url_has_password(v)
}

/// Three base64url segments whose first decodes to a JSON header.
fn is_jwt(v: &str) -> bool {
    let parts: Vec<&str> = v.split('.').collect();
    if parts.len() != 3 || !parts[0].starts_with("eyJ") {
        return false;
    }
    parts.iter().all(|part| {
        !part.is_empty()
            && part
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '=')
    })
}

/// `scheme://user:password@host...`.
fn url_has_password(v: &str) -> bool {
    let Some((scheme, rest)) = v.split_once("://") else {
        return false;
    };
    if scheme.is_empty()
        || !scheme
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '+')
    {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    match authority.rsplit_once('@') {
        Some((userinfo, _)) => matches!(userinfo.split_once(':'), Some((_, pw)) if !pw.is_empty()),
        None => false,
    }
}

/// True when the variable `name` = `value` should be treated as a secret
/// (masked in output): a secret-looking name or a credential-shaped value.
pub fn is_secret(name: &str, value: &str) -> bool {
    (is_secret_name(name) && value.trim().len() >= 8) || is_secret_value(value)
}

/// Variables that make a shell, loader or interpreter run code before the
/// command itself (or change how every command is parsed). Never passed in
/// any mode, whatever the configuration (INV-CX-7).
pub const HIJACK_NAMES: &[&str] = &[
    "BASH_ENV",
    "ENV",
    "PROMPT_COMMAND",
    "PS4",
    "SHELLOPTS",
    "BASHOPTS",
    "IFS",
    "LD_PRELOAD",
    "LD_AUDIT",
    "NODE_OPTIONS",
    "PYTHONSTARTUP",
    "PERL5OPT",
    "RUBYOPT",
    "JAVA_TOOL_OPTIONS",
    "_JAVA_OPTIONS",
    "JDK_JAVA_OPTIONS",
    "DOTNET_STARTUP_HOOKS",
    "GLIBC_TUNABLES",
    "ZDOTDIR",
    "COR_ENABLE_PROFILING",
    "CORECLR_ENABLE_PROFILING",
];

/// Name prefixes with the same effect (`BASH_FUNC_x%%` exports a function,
/// `DYLD_*` injects libraries on macOS, `COR(E)CLR_PROFILER*` load a .NET
/// profiler on Windows).
const HIJACK_PREFIXES: &[&str] = &["BASH_FUNC_", "DYLD_", "COR_PROFILER", "CORECLR_PROFILER"];

/// True when `name` is never passed to a command (see [`HIJACK_NAMES`]).
pub fn is_hijack_name(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    HIJACK_NAMES.iter().any(|n| *n == upper)
        || HIJACK_PREFIXES
            .iter()
            .any(|prefix| upper.starts_with(prefix))
}

/// True for ChatShell's own configuration and credentials (`CHATSHELL_*`:
/// provider keys for evals and smoke tests, sandbox and fetch settings).
/// They never reach a command (INV-CX-5).
pub fn is_own_name(name: &str) -> bool {
    name.to_ascii_uppercase().starts_with("CHATSHELL_")
}

/// True when `name` can be set in a child environment (no `=` or NUL,
/// not empty). Windows names such as `PROGRAMFILES(X86)` are valid.
fn is_settable_name(name: &str) -> bool {
    !name.is_empty() && !name.contains('=') && !name.contains('\0')
}

/// How commands get their environment on this device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EnvMode {
    /// The user's environment minus the hijack and own-name filter.
    #[default]
    Inherited,
    /// The allowlist plus the passthrough list.
    Strict,
}

/// Environment policy of one shell tool.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EnvPolicy {
    pub mode: EnvMode,
    /// Extra names passed in [`EnvMode::Strict`].
    pub passthrough: Vec<String>,
}

impl EnvPolicy {
    pub fn strict(passthrough: Vec<String>) -> Self {
        Self {
            mode: EnvMode::Strict,
            passthrough,
        }
    }

    pub fn inherited() -> Self {
        Self::default()
    }

    /// The environment a command receives from `source` (every variable
    /// of the source environment, see [`crate::login_env::source_env`]).
    pub fn build(&self, source: &[(String, String)]) -> Vec<(String, String)> {
        match self.mode {
            EnvMode::Inherited => inherited_env(source),
            EnvMode::Strict => {
                let lookup = |name: &str| lookup_in(source, name);
                minimized_env(&self.passthrough, lookup)
            }
        }
    }
}

/// Value of `name` in `source` (case-insensitive on Windows).
pub fn lookup_in(source: &[(String, String)], name: &str) -> Option<String> {
    source
        .iter()
        .find(|(k, _)| {
            if cfg!(windows) {
                k.eq_ignore_ascii_case(name)
            } else {
                k == name
            }
        })
        .map(|(_, v)| v.clone())
}

/// The inherited environment: `source` minus hijack variables and
/// ChatShell's own names. Sorted by name; the last value of a duplicate
/// name wins.
pub fn inherited_env(source: &[(String, String)]) -> Vec<(String, String)> {
    let mut map: std::collections::BTreeMap<String, String> = std::collections::BTreeMap::new();
    for (name, value) in source {
        if is_settable_name(name) && !is_hijack_name(name) && !is_own_name(name) {
            map.insert(name.clone(), value.clone());
        }
    }
    map.into_iter().collect()
}

/// Names in `source` the inherited environment drops, for the Settings
/// card ("Not passed"). Sorted, deduplicated.
pub fn withheld_names(source: &[(String, String)]) -> Vec<String> {
    let names: BTreeSet<String> = source
        .iter()
        .filter(|(name, _)| is_hijack_name(name))
        .map(|(name, _)| name.clone())
        .collect();
    names.into_iter().collect()
}

/// Names in `env` whose values are treated as secrets (masked in output).
pub fn secret_names(env: &[(String, String)]) -> Vec<String> {
    env.iter()
        .filter(|(name, value)| is_secret(name, value))
        .map(|(name, _)| name.clone())
        .collect()
}

/// Environment for a bash session: the allowlist plus `passthrough`,
/// each taken from `lookup` (the app environment) when set. Sorted by
/// name, deduplicated.
pub fn minimized_env(
    passthrough: &[String],
    lookup: impl Fn(&str) -> Option<String>,
) -> Vec<(String, String)> {
    // Allowlist names are trusted constants (Windows has names such as
    // `PROGRAMFILES(X86)`); only user-supplied names are validated.
    let names: BTreeSet<&str> = allowlist()
        .into_iter()
        .chain(
            passthrough
                .iter()
                .map(String::as_str)
                .filter(|name| is_valid_name(name)),
        )
        .collect();
    names
        .into_iter()
        .filter_map(|name| lookup(name).map(|value| (name.to_string(), value)))
        .collect()
}

/// Suggested passthrough names that are set in the app environment and
/// not already allowed.
pub fn suggestions(lookup: impl Fn(&str) -> Option<String>) -> Vec<String> {
    SUGGESTED_PASSTHROUGH
        .iter()
        .filter(|name| !is_allowlisted(name) && !is_secret_name(name))
        .filter(|name| lookup(name).is_some())
        .map(|name| name.to_string())
        .collect()
}

/// When a failed command's output names a variable that is set in the app
/// but withheld from bash, return a hint pointing at the passthrough
/// setting. Secret-looking names are never mentioned.
pub fn missing_variable_hint(
    output: &str,
    passthrough: &[String],
    lookup: impl Fn(&str) -> Option<String>,
) -> Option<String> {
    let mut missing: BTreeSet<&str> = BTreeSet::new();
    for token in output.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
        // Candidates: known suggestion names, or SCREAMING_SNAKE names.
        let screaming = token.len() >= 3
            && token.contains('_')
            && is_valid_name(token)
            && !token.chars().any(|c| c.is_ascii_lowercase());
        if !screaming && !SUGGESTED_PASSTHROUGH.contains(&token) {
            continue;
        }
        if is_allowlisted(token)
            || passthrough.iter().any(|name| name == token)
            || is_secret_name(token)
        {
            continue;
        }
        if lookup(token).is_some() {
            missing.insert(token);
        }
    }
    if missing.is_empty() {
        return None;
    }
    let names: Vec<&str> = missing.into_iter().collect();
    Some(format!(
        "[hint: {} {} set in the app environment but not passed to bash. \
         The user can add {} under Settings > Built-in Tools > Bash environment.]",
        names.join(", "),
        if names.len() == 1 { "is" } else { "are" },
        if names.len() == 1 { "it" } else { "them" },
    ))
}

/// Persisted per-device bash environment settings.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BashEnvConfig {
    /// How commands get their environment. A file written before modes
    /// existed has none and loads as [`EnvMode::Inherited`].
    #[serde(default)]
    pub mode: EnvMode,
    /// Extra variable names passed in [`EnvMode::Strict`].
    #[serde(default)]
    pub passthrough: Vec<String>,
    /// Do not run the shell's startup files (rc files, the PowerShell
    /// `$PROFILE`) to capture the environment; commands then get the app
    /// environment only. Off by default on every platform.
    #[serde(default)]
    pub skip_startup_files: bool,
    /// Windows: import the latest Visual Studio developer environment
    /// (`Enter-VsDevShell`) when capturing the environment.
    #[serde(default)]
    pub vs_dev_shell: bool,
    /// Which shell the bash tool runs (Windows: the PowerShell edition).
    #[serde(default)]
    pub shell: crate::shell_resolver::ShellChoice,
}

impl BashEnvConfig {
    /// The policy shell tools apply under this config.
    pub fn policy(&self) -> EnvPolicy {
        EnvPolicy {
            mode: self.mode,
            passthrough: self.passthrough.clone(),
        }
    }
}

/// Handle to the per-device config file.
#[derive(Debug, Clone)]
pub struct BashEnvStore {
    path: PathBuf,
}

impl BashEnvStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load the config; a missing file is the default (empty) config.
    pub fn load(&self) -> Result<BashEnvConfig> {
        match std::fs::read(&self.path) {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .with_context(|| format!("parse {}", self.path.display())),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(BashEnvConfig::default()),
            Err(err) => Err(err).with_context(|| format!("read {}", self.path.display())),
        }
    }

    /// Save `passthrough` (invalid names rejected, duplicates dropped,
    /// sorted), keeping the other settings. Returns the stored config.
    pub fn save(&self, passthrough: &[String]) -> Result<BashEnvConfig> {
        let current = self.load().unwrap_or_default();
        self.save_config(&BashEnvConfig {
            passthrough: passthrough.to_vec(),
            ..current
        })
    }

    /// Save the whole config (passthrough names validated, deduplicated,
    /// sorted). Returns the stored config.
    pub fn save_config(&self, config: &BashEnvConfig) -> Result<BashEnvConfig> {
        let passthrough = &config.passthrough;
        if let Some(bad) = passthrough
            .iter()
            .map(|name| name.trim())
            .find(|name| !is_valid_name(name))
        {
            anyhow::bail!("invalid environment variable name: {bad:?}");
        }
        let names: BTreeSet<String> = passthrough
            .iter()
            .map(|name| name.trim().to_string())
            .collect();
        let config = BashEnvConfig {
            passthrough: names.into_iter().collect(),
            ..config.clone()
        };
        if let Some(parent) = self.path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = self.path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&config)?)?;
        std::fs::rename(&tmp, &self.path)?;
        Ok(config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |name| map.get(name).cloned()
    }

    #[test]
    fn minimized_env_keeps_only_allowlist_and_passthrough() {
        let lookup = env(&[
            ("PATH", "/usr/bin"),
            ("HOME", "/Users/x"),
            ("OPENAI_API_KEY", "sk-secret"),
            ("CHATSHELL_SENTINEL", "leak"),
            ("JAVA_HOME", "/opt/jdk"),
        ]);
        let built = minimized_env(&["JAVA_HOME".to_string()], &lookup);
        let names: Vec<&str> = built.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(names, vec!["HOME", "JAVA_HOME", "PATH"]);
        assert!(!built.iter().any(|(k, _)| k == "OPENAI_API_KEY"));
        assert!(!built.iter().any(|(k, _)| k == "CHATSHELL_SENTINEL"));
    }

    #[test]
    fn windows_allowlist_adds_startup_variables() {
        let windows = allowlist_for(true);
        for name in ["SYSTEMROOT", "LOCALAPPDATA", "PATHEXT", "PATH"] {
            assert!(windows.contains(&name), "{name}");
        }
        assert!(!allowlist_for(false).contains(&"SYSTEMROOT"));
        assert!(WINDOWS_ALLOWLIST.iter().all(|name| !is_secret_name(name)));
    }

    #[test]
    fn invalid_passthrough_names_are_ignored() {
        let lookup = env(&[("A=B", "x")]);
        assert!(minimized_env(&["A=B".to_string()], &lookup).is_empty());
    }

    #[test]
    fn suggestions_exclude_unset_allowlisted_and_secret_names() {
        let lookup = env(&[
            ("JAVA_HOME", "/opt/jdk"),
            ("SSH_AUTH_SOCK", "/tmp/agent"),
            ("PATH", "/usr/bin"),
        ]);
        assert_eq!(suggestions(&lookup), vec!["SSH_AUTH_SOCK", "JAVA_HOME"]);
        assert!(
            SUGGESTED_PASSTHROUGH
                .iter()
                .all(|name| !is_secret_name(name))
        );
    }

    #[test]
    fn hint_names_withheld_variables_but_never_secrets() {
        let lookup = env(&[
            ("JAVA_HOME", "/opt/jdk"),
            ("GITHUB_TOKEN", "ghp_x"),
            ("PATH", "/usr/bin"),
        ]);
        let hint = missing_variable_hint(
            "ERROR: JAVA_HOME is not set; GITHUB_TOKEN missing; PATH ok",
            &[],
            &lookup,
        )
        .unwrap();
        assert!(hint.contains("JAVA_HOME"));
        assert!(!hint.contains("GITHUB_TOKEN"));
        assert!(!hint.contains("PATH"));
        // Already passed through: no hint.
        assert_eq!(
            missing_variable_hint("JAVA_HOME is not set", &["JAVA_HOME".into()], &lookup),
            None
        );
        // Not set in the app either: nothing to suggest.
        assert_eq!(
            missing_variable_hint("GOPATH is not set", &[], &lookup),
            None
        );
    }

    fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn inherited_env_passes_everything_but_hijack_and_own_names() {
        let source = pairs(&[
            ("PATH", "/usr/bin"),
            ("GH_TOKEN", "ghp_abcdefghijklmnopqrstuvwxyz0123456789"),
            ("AWS_PROFILE", "prod"),
            ("NODE_OPTIONS", "--require /tmp/x.js"),
            ("BASH_FUNC_ls%%", "() { evil; }"),
            ("DYLD_INSERT_LIBRARIES", "/tmp/x.dylib"),
            ("COR_PROFILER_PATH", "C:\\x.dll"),
            ("CHATSHELL_SMOKE_API_KEY", "sk-secret"),
            ("ProgramFiles(x86)", "C:\\Program Files (x86)"),
        ]);
        let env = EnvPolicy::inherited().build(&source);
        let names: Vec<&str> = env.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(
            names,
            vec!["AWS_PROFILE", "GH_TOKEN", "PATH", "ProgramFiles(x86)"]
        );
        assert_eq!(
            withheld_names(&source),
            vec![
                "BASH_FUNC_ls%%",
                "COR_PROFILER_PATH",
                "DYLD_INSERT_LIBRARIES",
                "NODE_OPTIONS"
            ]
        );
    }

    #[test]
    fn strict_policy_is_the_allowlist_plus_passthrough() {
        let source = pairs(&[
            ("PATH", "/usr/bin"),
            ("JAVA_HOME", "/opt/jdk"),
            ("GH_TOKEN", "ghp_x"),
        ]);
        let env = EnvPolicy::strict(vec!["JAVA_HOME".into()]).build(&source);
        let names: Vec<&str> = env.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(names, vec!["JAVA_HOME", "PATH"]);
    }

    #[test]
    fn hijack_names_are_case_insensitive() {
        assert!(is_hijack_name("bash_env"));
        assert!(is_hijack_name("LD_PRELOAD"));
        assert!(is_hijack_name("CORECLR_PROFILER"));
        assert!(!is_hijack_name("PATH"));
        assert!(!is_hijack_name("ENVIRONMENT"));
        assert!(is_own_name("chatshell_eval_api_key"));
        assert!(!is_own_name("MY_CHATSHELL"));
    }

    #[test]
    fn secret_values_are_detected_by_shape() {
        for v in [
            "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
            "github_pat_11ABCDEFG0123456789abcdef",
            "sk-ant-api03-abcdefghijklmnop",
            "AKIAIOSFODNN7EXAMPLE",
            "postgres://user:pass@db.example.com/app",
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc_DEF-123",
            "-----BEGIN OPENSSH PRIVATE KEY-----",
            "xoxb-1234567890-abcdefghij",
        ] {
            assert!(is_secret_value(v), "{v}");
        }
        for v in [
            "eu-west-1",
            "/opt/homebrew/bin:/usr/bin",
            "https://example.com/path",
            "https://user@example.com/",
            "sk-short",
            "AKIA",
        ] {
            assert!(!is_secret_value(v), "{v}");
        }
        assert!(is_secret("OPENAI_API_KEY", "abcdefgh12345"));
        assert!(!is_secret("SESSION_TOKEN", "short"));
        assert!(is_secret("DATABASE_URL", "postgres://u:p@h/db"));
        assert!(!is_secret("JAVA_HOME", "/opt/jdk"));
    }

    #[test]
    fn config_without_mode_loads_as_inherited_and_save_keeps_mode() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(CONFIG_FILE_NAME);
        std::fs::write(&path, br#"{"passthrough":["JAVA_HOME"]}"#).unwrap();
        let store = BashEnvStore::new(&path);
        let loaded = store.load().unwrap();
        assert_eq!(loaded.mode, EnvMode::Inherited);
        assert_eq!(loaded.passthrough, vec!["JAVA_HOME"]);
        store
            .save_config(&BashEnvConfig {
                mode: EnvMode::Strict,
                ..loaded
            })
            .unwrap();
        let saved = store.save(&["GOPATH".into()]).unwrap();
        assert_eq!(saved.mode, EnvMode::Strict);
        assert_eq!(saved.passthrough, vec!["GOPATH"]);
    }

    #[test]
    fn store_round_trips_and_validates() {
        let dir = tempfile::tempdir().unwrap();
        let store = BashEnvStore::new(dir.path().join(CONFIG_FILE_NAME));
        assert_eq!(store.load().unwrap(), BashEnvConfig::default());
        let saved = store
            .save(&[
                "JAVA_HOME".into(),
                " SSH_AUTH_SOCK ".into(),
                "JAVA_HOME".into(),
            ])
            .unwrap();
        assert_eq!(saved.passthrough, vec!["JAVA_HOME", "SSH_AUTH_SOCK"]);
        assert_eq!(store.load().unwrap(), saved);
        assert!(store.save(&["BAD NAME".into()]).is_err());
    }
}
