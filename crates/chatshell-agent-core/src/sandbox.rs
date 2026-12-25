//! OS sandbox for the bash session (macOS Seatbelt, Linux bubblewrap).
//!
//! [`wrap`] turns the bash [`SpawnSpec`] into one that launches bash under
//! the platform sandbox with a fixed profile:
//!
//! - writes confined to the writable roots (the conversation working
//!   directory and a per-conversation scratch directory), with the
//!   `path_policy` home write-blocklist and each root's `.git/hooks` and
//!   `.git/config` denied on top (code-execution vectors);
//! - reads open except the protected list
//!   ([`path_policy::jail_protected_groups`]: SSH and GnuPG private keys,
//!   password stores and keychain files, browser and personal data, shell
//!   history, AI tool logins, system secrets) and the host's registered
//!   private directories. Programs read the rest of the home folder and the
//!   project (`~/.aws`, `~/.kube`, `~/.npmrc`, `~/.ssh/config`, `.env`), so
//!   CLI tools find their own configuration and credentials; secret values
//!   are masked in tool output instead. The file tools keep the full
//!   `path_policy` deny groups;
//! - network limited to loopback unless `allow_network` is set; with
//!   network, the keychain (files and `com.apple.SecurityServer`) is
//!   reachable on macOS, so `gh`, Docker and Git credential helpers work;
//! - host IPC sockets closed on both platforms, with or without network:
//!   SSH and GPG agents and container engines (which control the host),
//!   and on Linux the session bus. Other local sockets (a database's)
//!   stay reachable.
//!
//! macOS: `/usr/bin/sandbox-exec` is invoked by absolute path (a `PATH`
//! entry can never substitute it) and every path travels as a `-D`
//! parameter; the profile text contains only constants. Each writable root
//! carries an anchor deny on unlinking/renaming the root itself, and each
//! root's `.git` entry is write-denied by name (no rename, removal,
//! replacement, or creation), so the `.git` carveouts cannot be relocated
//! from inside the sandbox: moving `.git` aside, planting a hook, and
//! moving it back fails at the first step. `(allow network*)` covers unix
//! sockets, so with network the profile denies connections to launchd's
//! per-user sockets (the SSH agent), the container engines' and agents'
//! socket directories under home ([`SEATBELT_IPC_HOME`]) and the sockets
//! the environment names; those variables are removed from the jail's
//! environment. `launchctl` and LaunchServices are unreachable already
//! (their Mach services are not allowed).
//!
//! Linux: bubblewrap from a fixed system location; read-only bind of `/`,
//! writable binds of the roots, masks over blocked files (mode-0000, so a
//! read fails with `EACCES` instead of returning empty content), a private pid
//! namespace, and a new session (no controlling terminal). A `.git`
//! directory is bound onto itself so it becomes a mount point, which the
//! kernel refuses to rename or remove (`EBUSY`); a `.git` file (worktree
//! pointer) is bound read-only. Host IPC endpoints are hidden
//! ([`IpcMasks`]): a read-only bind does not stop `connect()` on a socket,
//! and the session bus alone runs `systemd-run --user` outside the jail.
//! The runtime directory (`/run/user/<uid>`, `$XDG_RUNTIME_DIR`), the
//! D-Bus and X11 socket directories become empty tmpfs mounts, container
//! sockets and the sockets the environment names (`SSH_AUTH_SOCK`, the bus
//! addresses, `DOCKER_HOST`) are masked, and those variables are unset.
//! Jailed commands therefore reach no keyring, SSH or GPG agent.
//!
//! # Known Linux limitations
//!
//! bubblewrap works with mounts, so it can only cover paths that exist
//! when the session starts and cannot match by file name. Seatbelt has
//! neither limit (it matches paths and name patterns at access time), so
//! these gaps are Linux-only:
//!
//! - **Snapshot masks.** Protected paths are masked only if they exist at
//!   spawn time; a private key created in `~/.ssh` during the session is
//!   readable by bash. Name rules (none on the protected list today) are
//!   found by a scan of the writable roots at spawn time, bounded by depth
//!   (`MASK_SCAN_MAX_DEPTH`), an entry budget (`MASK_SCAN_LIMIT`), and the
//!   skipped directories (`MASK_SCAN_SKIP`).
//! - **`.git` anchoring.** A symlinked `.git` cannot be anchored
//!   (bubblewrap refuses symlink mount destinations), and a `.git` absent
//!   at spawn time cannot be either (mounting would create one on the
//!   host). In both cases bash can create or replace `.git` with hooks.
//! - **Other sockets.** Only the known socket locations above are hidden;
//!   a socket elsewhere (a database's, an agent started under `/tmp`
//!   without its variable) stays reachable, and so do abstract sockets in
//!   runs with network, which share the host's network namespace. macOS
//!   has the same gap for sockets outside its known locations in runs
//!   with network (without network no unix socket is reachable).
//! - **Nested repositories** (a `.git` below a root, not at it) are not
//!   anchored on either platform.
//!
//! The file tools' `path_policy` checks still apply to their own reads
//! and writes. Bash gets only a textual check of direct write targets,
//! which indirect targets (`h=.git/hooks; echo x > "$h/pre-commit"`)
//! pass, so none of these gaps is closed for bash by in-tool checks.
//!
//! Windows: Microsoft MXC process security environment (PSEC). The app
//! re-launches itself as a helper (`MXC_HELPER_FLAG`) that builds the native
//! policy from a [`crate::mxc_launch::MxcLaunch`] request and runs bash with
//! the helper's stdio. Availability is decided by the host (a runtime PSEC
//! probe in the `chatshell-mxc` crate), so [`detect_backend`] never reports
//! it; there is no AppContainer fallback.

use crate::grant_keys;
use crate::path_policy;
use crate::process_api::SpawnSpec;
use std::path::{Path, PathBuf};

/// Absolute path of the macOS sandbox launcher.
pub const SANDBOX_EXEC: &str = "/usr/bin/sandbox-exec";

/// Fixed locations searched for bubblewrap (never `PATH`).
pub const BWRAP_PATHS: &[&str] = &["/usr/bin/bwrap", "/bin/bwrap", "/usr/local/bin/bwrap"];

/// Upper bound on entries visited when scanning writable roots for
/// blocked file names (bubblewrap cannot mask by pattern).
const MASK_SCAN_LIMIT: usize = 20_000;

/// Deepest directory level the mask scan descends to below a root.
const MASK_SCAN_MAX_DEPTH: usize = 8;

/// Directories skipped by the mask scan: large build and dependency
/// trees, where scanning costs startup time and project secrets rarely
/// live. A blocked name inside them stays readable on Linux (see the
/// module docs).
const MASK_SCAN_SKIP: &[&str] = &[".git", "node_modules", "target", ".venv", "venv", "dist"];

/// Repository entry under each writable root whose name is anchored.
const GIT_DIR: &str = ".git";

/// Paths inside [`GIT_DIR`] that stay read-only (code-execution vectors).
const GIT_PROTECTED: &[&str] = &["hooks", "config"];

/// An available sandbox launcher.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SandboxBackend {
    /// macOS Seatbelt via [`SANDBOX_EXEC`].
    Seatbelt,
    /// Linux bubblewrap at this absolute path.
    Bubblewrap(PathBuf),
    /// Windows MXC via this helper executable (the app itself, re-launched
    /// with [`crate::mxc_launch::MXC_HELPER_FLAG`]).
    Mxc { helper: PathBuf },
}

/// The Seatbelt or bubblewrap backend usable on this machine, if any.
/// Windows MXC needs a native probe and a helper path, so hosts select it
/// themselves.
///
/// On Linux, bubblewrap must also pass a one-time probe of the namespace
/// setup the jail needs (user and pid namespaces plus a private procfs).
/// It fails where unprivileged user namespaces are disabled, or inside
/// containers whose `/proc` is partially masked (the kernel refuses a
/// fresh procfs mount there). Such a machine reports no backend, so
/// callers degrade exactly as when bubblewrap is not installed, instead
/// of every bash session dying at startup.
pub fn detect_backend() -> Option<SandboxBackend> {
    if cfg!(target_os = "macos") && Path::new(SANDBOX_EXEC).is_file() {
        return Some(SandboxBackend::Seatbelt);
    }
    if cfg!(target_os = "linux") {
        static PROBED: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
        return PROBED
            .get_or_init(|| {
                BWRAP_PATHS
                    .iter()
                    .map(Path::new)
                    .find(|path| path.is_file())
                    .filter(|path| bubblewrap_works(path))
                    .map(Path::to_path_buf)
            })
            .clone()
            .map(SandboxBackend::Bubblewrap);
    }
    None
}

/// Fixed locations searched for the probe's no-op program.
const TRUE_PATHS: &[&str] = &["/usr/bin/true", "/bin/true"];

/// Whether bubblewrap can set up the namespaces [`bubblewrap_spec`] uses.
fn bubblewrap_works(bwrap: &Path) -> bool {
    let Some(true_bin) = TRUE_PATHS.iter().find(|p| Path::new(p).is_file()) else {
        return false;
    };
    std::process::Command::new(bwrap)
        .args([
            "--die-with-parent",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--unshare-pid",
            "--proc",
            "/proc",
            "--unshare-net",
            "--new-session",
            "--",
            true_bin,
        ])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|status| status.success())
}

/// What the sandboxed bash may do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SandboxPolicy {
    /// Directories bash may write (each must exist).
    pub writable_roots: Vec<PathBuf>,
    /// Allow non-loopback network access.
    pub allow_network: bool,
    /// User home directory, for home-relative blocklists.
    pub home: Option<PathBuf>,
    /// Extra directories that must not be read (the host's own data
    /// directory; see `path_policy::register_private_dir`).
    pub private_dirs: Vec<PathBuf>,
    /// Subtrees of `private_dirs` that stay readable (see
    /// `path_policy::register_private_exception`). Writes there are not
    /// granted: they fail in the jail and escalate like any other write
    /// outside the writable roots.
    pub private_exceptions: Vec<PathBuf>,
    /// The temp channel: the conversation scratch directory when literal
    /// `/tmp` is writable inside the jail. Linux binds the scratch over
    /// `/tmp` (`/tmp` *is* the scratch); macOS cannot mount, so it allows
    /// writes to the OS temporary directory (`/private/tmp`) instead.
    /// `None` when the channel is off (see [`temp_channel_available`]).
    pub temp_scratch: Option<PathBuf>,
}

/// The literal temporary directory and its resolved spelling.
pub const TMP_SPELLINGS: &[&str] = &["/tmp", "/private/tmp"];

/// Whether the jail can make literal `/tmp` writable for `roots`.
///
/// macOS allows the OS temporary directory directly. Linux binds the
/// scratch over `/tmp`, which would hide any writable root living under
/// `/tmp` (the desktop's scratch fallback does), so the channel is off
/// then. Other platforms have no jail. The launch spec, the jail-profile
/// evidence, and the analysis temp roots all use this one predicate.
pub fn temp_channel_available(roots: &[PathBuf]) -> bool {
    if cfg!(target_os = "macos") {
        return true;
    }
    if !cfg!(target_os = "linux") {
        return false;
    }
    !roots.iter().any(|root| under_tmp(root))
}

fn under_tmp(path: &Path) -> bool {
    let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    TMP_SPELLINGS
        .iter()
        .any(|tmp| canonical.starts_with(tmp) || path.starts_with(tmp))
}

/// How the temp channel appears to bash, for the jail-profile evidence.
pub fn describe_temp_channel(policy: &SandboxPolicy) -> Option<String> {
    policy.temp_scratch.as_ref()?;
    Some(if cfg!(target_os = "linux") {
        "/tmp is an alias of the conversation scratch directory".to_string()
    } else {
        "/tmp (/private/tmp, the shared OS temporary directory) is writable".to_string()
    })
}

impl SandboxPolicy {
    /// The bash session policy: writable roots are the explicit working
    /// directory (never a home fallback) plus the scratch directory. The
    /// bash tool launches with this, and the permission gate describes it
    /// to the auto-mode judge, so both always agree.
    pub fn for_bash(workspace: Option<&Path>, scratch_dir: &Path, allow_network: bool) -> Self {
        let mut writable_roots: Vec<PathBuf> = workspace.iter().map(|w| w.to_path_buf()).collect();
        writable_roots.push(scratch_dir.to_path_buf());
        let temp_scratch =
            temp_channel_available(&writable_roots).then(|| scratch_dir.to_path_buf());
        SandboxPolicy {
            writable_roots,
            allow_network,
            home: dirs::home_dir(),
            private_dirs: crate::path_policy::private_dirs(),
            private_exceptions: crate::path_policy::private_exceptions(),
            temp_scratch,
        }
    }
}

/// Why a policy cannot be sandboxed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SandboxError {
    #[error("writable root {0} is not an existing absolute directory")]
    InvalidRoot(PathBuf),
    #[error("refusing to make the filesystem root writable")]
    RootIsFilesystemRoot,
    #[error("sandbox launch request cannot be built: {0}")]
    Launch(String),
}

/// Wrap `inner` (the bash launch) so it runs inside the sandbox.
pub fn wrap(
    backend: &SandboxBackend,
    policy: &SandboxPolicy,
    inner: SpawnSpec,
) -> Result<SpawnSpec, SandboxError> {
    let roots = canonical_roots(&policy.writable_roots)?;
    match backend {
        SandboxBackend::Seatbelt => Ok(seatbelt_spec(policy, &roots, inner)),
        SandboxBackend::Bubblewrap(bwrap) => Ok(bubblewrap_spec(bwrap, policy, &roots, inner)),
        SandboxBackend::Mxc { helper } => mxc_spec(helper, policy, &roots, inner),
    }
}

fn canonical_roots(roots: &[PathBuf]) -> Result<Vec<PathBuf>, SandboxError> {
    let mut out = Vec::with_capacity(roots.len());
    for root in roots {
        if !root.is_absolute() {
            return Err(SandboxError::InvalidRoot(root.clone()));
        }
        let canonical = root
            .canonicalize()
            .ok()
            .filter(|path| path.is_dir())
            .map(simplify_verbatim)
            .ok_or_else(|| SandboxError::InvalidRoot(root.clone()))?;
        if canonical.parent().is_none() {
            return Err(SandboxError::RootIsFilesystemRoot);
        }
        if !out.contains(&canonical) {
            out.push(canonical);
        }
    }
    Ok(out)
}

/// The jail's read denies: the protected list
/// ([`path_policy::jail_protected_groups`]) plus the policy's private
/// directories. Programs read everything else, so CLI tools find their own
/// configuration and credentials; the file tools keep the full deny groups.
///
/// The keychain files are closed unless the run has network (macOS): the
/// Security framework reads them in the client process, and without
/// network a token read from the keychain cannot leave the machine.
#[derive(Debug, Default)]
struct ReadDenies {
    /// Whole paths (files or directory subtrees), kernel spelling.
    paths: Vec<PathBuf>,
    /// File names denied anywhere.
    names: Vec<&'static str>,
    /// File-name prefixes denied anywhere, with exempt names.
    prefixes: Vec<(&'static str, &'static [&'static str])>,
    /// Private directories denied except for the listed subtrees
    /// (kernel spelling).
    carved: Vec<(PathBuf, Vec<PathBuf>)>,
}

/// Turn a Windows verbatim drive path (`\\?\C:\work`, what
/// `canonicalize` returns) into its ordinary spelling (`C:\work`). Other
/// paths are returned unchanged.
pub(crate) fn simplify_verbatim(path: PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\")
        && rest.as_bytes().get(1) == Some(&b':')
        && rest.as_bytes().first().is_some_and(u8::is_ascii_alphabetic)
    {
        return PathBuf::from(rest);
    }
    path
}

fn read_denies(policy: &SandboxPolicy, roots: &[PathBuf]) -> ReadDenies {
    let mut denies = ReadDenies::default();
    let keychain_open = |entry: &path_policy::DenyEntry| {
        policy.allow_network
            && cfg!(target_os = "macos")
            && matches!(
                entry,
                path_policy::DenyEntry::Home(KEYCHAIN_DIR)
                    | path_policy::DenyEntry::Absolute(SYSTEM_KEYCHAIN_DIR)
            )
    };
    for group in path_policy::jail_protected_groups() {
        for entry in group.entries {
            if keychain_open(entry) {
                continue;
            }
            match *entry {
                path_policy::DenyEntry::Home(rel) => {
                    if let Some(home) = &policy.home {
                        denies.paths.push(resolved(&home.join(rel)));
                    }
                }
                path_policy::DenyEntry::HomeExcept {
                    dir,
                    open,
                    open_suffixes,
                } => {
                    if let Some(home) = &policy.home {
                        let dir = resolved(&home.join(dir));
                        denies
                            .carved
                            .push((dir.clone(), open_entries(&dir, open, open_suffixes)));
                    }
                }
                path_policy::DenyEntry::Absolute(abs) => {
                    denies.paths.push(resolved(Path::new(abs)));
                }
                path_policy::DenyEntry::Name(name) => denies.names.push(name),
                path_policy::DenyEntry::NamePrefix { prefix, except } => {
                    denies.prefixes.push((prefix, except));
                }
            }
        }
    }
    let exceptions: Vec<PathBuf> = policy
        .private_exceptions
        .iter()
        .map(|dir| resolved(dir))
        .collect();
    for dir in &policy.private_dirs {
        let dir = resolved(dir);
        let open: Vec<PathBuf> = exceptions
            .iter()
            .filter(|exception| exception.starts_with(&dir) && **exception != dir)
            .cloned()
            .collect();
        if open.is_empty() {
            denies.paths.push(dir);
        } else {
            denies.carved.push((dir, open));
        }
    }
    // A deny covering a writable root would make the workspace itself
    // unreadable (and, under bubblewrap, hide it): skip it. The file
    // tools still refuse those paths.
    denies
        .paths
        .retain(|deny| !roots.iter().any(|root| root.starts_with(deny)));
    denies
        .carved
        .retain(|(deny, _)| !roots.iter().any(|root| root.starts_with(deny)));
    denies.paths.sort();
    denies.paths.dedup();
    denies
}

/// The keychain directories (macOS), open to runs with network.
const KEYCHAIN_DIR: &str = "Library/Keychains";
const SYSTEM_KEYCHAIN_DIR: &str = "/Library/Keychains";

/// The open subtrees of a [`path_policy::DenyEntry::HomeExcept`] directory
/// `dir`: the named entries, and the existing files directly in it whose
/// name ends with one of `suffixes` (a launch-time snapshot).
fn open_entries(dir: &Path, names: &[&str], suffixes: &[&str]) -> Vec<PathBuf> {
    let mut open: Vec<PathBuf> = names.iter().map(|name| dir.join(name)).collect();
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy().to_ascii_lowercase();
            if entry.file_type().is_ok_and(|t| t.is_file())
                && suffixes.iter().any(|suffix| name.ends_with(suffix))
            {
                open.push(entry.path());
            }
        }
    }
    open.sort();
    open.dedup();
    open
}

/// Whether a file name is denied by name or name prefix.
fn name_denied(denies: &ReadDenies, name: &str) -> bool {
    denies.names.contains(&name)
        || denies.prefixes.iter().any(|(prefix, except)| {
            name.starts_with(prefix) && name.len() > prefix.len() && !except.contains(&name)
        })
}

/// Resolve a blocklist path the way the kernel will see it (`/etc` is
/// `/private/etc` on macOS), tolerating paths that do not exist yet.
fn resolved(path: &Path) -> PathBuf {
    path.to_str()
        .and_then(grant_keys::grant_path)
        .unwrap_or_else(|| path.to_path_buf())
}

fn home_write_denied_paths(home: Option<&Path>) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = home
        .map(|home| {
            path_policy::WRITE_BLOCKED_HOME
                .iter()
                .map(|entry| resolved(&home.join(entry.trim_end_matches('/'))))
                .collect()
        })
        .unwrap_or_default();
    paths.dedup();
    paths
}

// ---------------------------------------------------------------------------
// macOS Seatbelt
// ---------------------------------------------------------------------------

/// Base policy: deny by default, allow what ordinary command-line tools
/// need (process control, sysctl reads, tty/null devices, POSIX IPC, the
/// directory/user lookup and TLS trust services).
///
/// Another process's argv and environment (`kern.procargs2`, the `ps eww`
/// path) are readable if either the sysctl or `process-info-pidinfo` is
/// allowed, and `(deny default)` does not cover pidinfo. Both are denied
/// and pidinfo is re-allowed only inside the sandbox, so environments of
/// processes outside it (which carry API keys) stay unreadable.
///
/// The keychain's `com.apple.SecurityServer` service is reachable only
/// with network ([`SEATBELT_NETWORK_ON`]): file denies do not stop
/// keychain IPC, and without network a secret read from the keychain
/// cannot leave. The trust services stay open:
/// some chains are evaluated through `com.apple.TrustEvaluationAgent`, and
/// a denied lookup fails `curl` with "unable to get local issuer certificate".
const SEATBELT_BASE: &str = r#"(version 1)
(deny default)
(allow process-exec)
(allow process-fork)
(allow signal (target same-sandbox))
(allow process-info* (target same-sandbox))
(allow sysctl-read)
(deny sysctl-read (sysctl-name-regex #"procargs"))
(deny process-info-pidinfo)
(allow process-info-pidinfo (target same-sandbox))
(allow user-preference-read)
(allow file-read*)
(allow file-read-metadata)
(allow file-write-data file-ioctl
  (literal "/dev/null")
  (literal "/dev/zero")
  (literal "/dev/tty")
  (literal "/dev/dtracehelper")
  (regex #"^/dev/fd/[0-9]+$"))
(allow pseudo-tty)
(allow file-read* file-write* file-ioctl (literal "/dev/ptmx"))
(allow file-ioctl (regex #"^/dev/ttys[0-9]+$"))
(allow ipc-posix-sem)
(allow ipc-posix-shm)
(allow iokit-open (iokit-registry-entry-class "RootDomainUserClient"))
(allow mach-lookup
  (global-name "com.apple.system.opendirectoryd.libinfo")
  (global-name "com.apple.system.opendirectoryd.membership")
  (global-name "com.apple.bsd.dirhelper")
  (global-name "com.apple.PowerManagement.control")
  (global-name "com.apple.system.logger")
  (global-name "com.apple.logd")
  (global-name "com.apple.cfprefsd.daemon")
  (global-name "com.apple.cfprefsd.agent")
  (global-name "com.apple.trustd.agent")
  (global-name "com.apple.TrustEvaluationAgent")
  (global-name "com.apple.ocspd"))
"#;

/// Network rules when non-loopback access is allowed, with the keychain
/// service (`gh`, Docker and Git credential helpers read their tokens
/// from it; Codex's pattern).
const SEATBELT_NETWORK_ON: &str = r#"(allow network*)
(allow system-socket)
(allow mach-lookup
  (global-name "com.apple.SecurityServer")
  (global-name "com.apple.securityd.xpc")
  (global-name "com.apple.dnssd.service")
  (global-name "com.apple.networkd")
  (global-name "com.apple.SystemConfiguration.DNSConfiguration")
  (global-name "com.apple.SystemConfiguration.configd"))
"#;

/// Network rules otherwise: loopback only (local dev servers, databases).
const SEATBELT_NETWORK_LOOPBACK: &str = r#"(allow network-outbound (remote ip "localhost:*"))
(allow network-inbound (local ip "localhost:*"))
(allow network-bind (local ip "localhost:*"))
"#;

/// Escape a constant for an SBPL `#"..."` regex literal.
fn sbpl_regex_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    for c in text.chars() {
        if r".^$|?*+()[]{}\".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// Builds the profile text and its `-D` parameters together so every
/// path appears only as a parameter reference.
struct SeatbeltBuilder {
    profile: String,
    params: Vec<(String, PathBuf)>,
}

impl SeatbeltBuilder {
    fn param(&mut self, prefix: &str, path: PathBuf) -> String {
        let name = format!("{prefix}_{}", self.params.len());
        self.params.push((name.clone(), path));
        name
    }
}

fn seatbelt_profile(
    policy: &SandboxPolicy,
    roots: &[PathBuf],
    inner_env: &Option<Vec<(String, String)>>,
) -> SeatbeltBuilder {
    let mut b = SeatbeltBuilder {
        profile: String::from(SEATBELT_BASE),
        params: Vec::new(),
    };

    b.profile.push_str(if policy.allow_network {
        SEATBELT_NETWORK_ON
    } else {
        SEATBELT_NETWORK_LOOPBACK
    });

    // Writable roots.
    for root in roots {
        let name = b.param("WRITABLE_ROOT", root.clone());
        b.profile.push_str(&format!(
            "(allow file-write* (subpath (param \"{name}\")))\n"
        ));
    }

    // The temp channel: literal `/tmp` writes, by the resolved spelling
    // (Seatbelt matches the kernel path).
    if policy.temp_scratch.is_some() {
        let name = b.param("TEMP_ROOT", resolved(Path::new("/tmp")));
        b.profile.push_str(&format!(
            "(allow file-write* (subpath (param \"{name}\")))\n"
        ));
    }

    // Denies come after the allows: the last matching rule wins.
    let git_protected = roots.iter().flat_map(|root| {
        GIT_PROTECTED
            .iter()
            .map(move |entry| root.join(GIT_DIR).join(entry))
    });
    for path in home_write_denied_paths(policy.home.as_deref())
        .into_iter()
        .chain(git_protected)
    {
        let name = b.param("WRITE_DENY", path);
        b.profile.push_str(&format!(
            "(deny file-write* (subpath (param \"{name}\")))\n"
        ));
    }
    // Anchor denies: the root directory itself cannot be removed or
    // renamed, and its `.git` entry cannot be renamed, removed, created,
    // or rewritten (a `.git` file is a gitdir pointer), so the carveouts
    // above always name the repository git will use. Entries inside
    // `.git` are separate paths, so ordinary git operations still work.
    for root in roots {
        let name = b.param("ANCHOR", root.clone());
        b.profile.push_str(&format!(
            "(deny file-write-unlink (literal (param \"{name}\")))\n"
        ));
        let name = b.param("GIT_ANCHOR", root.join(GIT_DIR));
        b.profile.push_str(&format!(
            "(deny file-write* (literal (param \"{name}\")))\n"
        ));
    }

    // Read denies. Name rules first: each name-prefix deny is followed by
    // allows for its exempt names (`.env.example`), and the path denies
    // after them win over those allows (the last matching rule wins).
    let denies = read_denies(policy, roots);
    for (prefix, except) in &denies.prefixes {
        b.profile.push_str(&format!(
            "(deny file-read* (regex #\"/{}[^/]+$\"))\n",
            sbpl_regex_escape(prefix)
        ));
        for exempt in *except {
            b.profile.push_str(&format!(
                "(allow file-read* (regex #\"/{}$\"))\n",
                sbpl_regex_escape(exempt)
            ));
        }
    }
    for file_name in &denies.names {
        b.profile.push_str(&format!(
            "(deny file-read* (regex #\"/{}$\"))\n",
            sbpl_regex_escape(file_name)
        ));
    }
    for path in denies.paths {
        let name = b.param("READ_DENY", path);
        b.profile
            .push_str(&format!("(deny file-read* (subpath (param \"{name}\")))\n"));
    }
    // Private directories with open subtrees: one deny that excludes them,
    // so no allow rule can reopen anything another deny closed.
    for (path, open) in denies.carved {
        let name = b.param("READ_DENY", path);
        let mut rule = format!("(deny file-read* (require-all (subpath (param \"{name}\"))");
        for exception in open {
            let name = b.param("READ_OPEN", exception);
            rule.push_str(&format!(" (require-not (subpath (param \"{name}\")))"));
        }
        rule.push_str("))\n");
        b.profile.push_str(&rule);
    }

    // Host IPC sockets, after the network allows so the denies win.
    // Without network no unix socket is allowed at all; the denies keep
    // it so if the loopback rules ever widen.
    b.profile.push_str(SEATBELT_LAUNCHD_SOCKETS);
    let source = crate::login_env::source_env();
    let env = |name: &str| ipc_env_values(inner_env, &source, name);
    for path in seatbelt_ipc_sockets(policy.home.as_deref(), &env) {
        let name = b.param("IPC_DENY", path);
        b.profile.push_str(&format!(
            "(deny network-outbound (remote unix-socket (subpath (param \"{name}\"))))\n"
        ));
    }
    b
}

fn seatbelt_spec(policy: &SandboxPolicy, roots: &[PathBuf], inner: SpawnSpec) -> SpawnSpec {
    let built = seatbelt_profile(policy, roots, &inner.env);
    let mut args = vec!["-p".to_string(), built.profile];
    for (name, path) in built.params {
        args.push("-D".to_string());
        args.push(format!("{name}={}", path.display()));
    }
    args.push("--".to_string());
    args.push(inner.program);
    args.extend(inner.args);
    SpawnSpec {
        program: SANDBOX_EXEC.to_string(),
        args,
        cwd: inner.cwd,
        env: Some(without_ipc_vars(inner.env)),
    }
}

/// Connections to launchd's per-user sockets: the SSH agent
/// (`com.apple.launchd.*/Listeners`, started on demand) and any other
/// socket a launch agent declares. `/var/run` on current macOS,
/// `/private/tmp` before; both spellings, since the path matched is the
/// one the program names.
const SEATBELT_LAUNCHD_SOCKETS: &str = r#"(deny network-outbound (remote unix-socket (path-regex #"^(/private)?/(var/run|tmp)/com\.apple\.launchd\.[^/]+/")))
"#;

/// Host sockets and socket directories the macOS jail cannot connect to,
/// relative to the home folder: container engines (Docker Desktop,
/// OrbStack, Colima, Lima, Rancher Desktop, Podman machines) control the
/// host, and the GnuPG and 1Password agents sign with keys whose files
/// are closed.
const SEATBELT_IPC_HOME: &[&str] = &[
    ".docker/run",
    "Library/Containers/com.docker.docker/Data",
    ".orbstack/run",
    ".colima",
    ".lima",
    ".rd",
    ".local/share/containers/podman/machine",
    ".gnupg",
    ".1password",
    "Library/Group Containers/2BUA8C4S2C.com.1password/t",
];

/// Absolute host sockets the macOS jail cannot connect to.
const SEATBELT_IPC_SOCKETS: &[&str] = &["/var/run/docker.sock"];

/// The socket paths the Seatbelt profile denies: the known locations
/// ([`SEATBELT_IPC_HOME`], [`SEATBELT_IPC_SOCKETS`], Podman's machine
/// sockets in the temporary directory) and the sockets the environment
/// names ([`IPC_SOCKET_VARS`]). Seatbelt matches at connect time, so
/// paths that do not exist yet are denied too; each path is listed as
/// given and resolved, as a symlinked socket is matched by either.
fn seatbelt_ipc_sockets(home: Option<&Path>, env: &dyn Fn(&str) -> Vec<String>) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = SEATBELT_IPC_SOCKETS.iter().map(PathBuf::from).collect();
    if let Some(home) = home {
        paths.extend(SEATBELT_IPC_HOME.iter().map(|entry| home.join(entry)));
    }
    paths.push(std::env::temp_dir().join("podman"));
    for name in IPC_SOCKET_VARS {
        for value in env(name) {
            paths.extend(socket_paths(&value));
        }
    }
    let mut out: Vec<PathBuf> = Vec::new();
    for path in paths.into_iter().filter(|path| path.is_absolute()) {
        let resolved = resolved(&path);
        if resolved != path {
            out.push(resolved);
        }
        out.push(path);
    }
    out.sort();
    out.dedup();
    out
}

/// The values of `name` in the jail's environment and in the one commands
/// start from (the app's, with the login shell's on top): a socket the
/// login shell names is reachable by path even when the variable is not
/// passed into the jail.
fn ipc_env_values(
    jail: &Option<Vec<(String, String)>>,
    source: &[(String, String)],
    name: &str,
) -> Vec<String> {
    let mut values: Vec<String> = jail
        .iter()
        .flatten()
        .chain(source)
        .filter(|(key, value)| key == name && !value.is_empty())
        .map(|(_, value)| value.clone())
        .collect();
    values.dedup();
    values
}

/// The jail's environment without [`IPC_ENV_VARS`]. An inherited
/// environment is copied from the host first.
fn without_ipc_vars(env: Option<Vec<(String, String)>>) -> Vec<(String, String)> {
    let vars = env.unwrap_or_else(|| {
        std::env::vars_os()
            .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
            .collect()
    });
    vars.into_iter()
        .filter(|(key, _)| !IPC_ENV_VARS.contains(&key.as_str()))
        .collect()
}

// ---------------------------------------------------------------------------
// Linux bubblewrap
// ---------------------------------------------------------------------------

fn bubblewrap_spec(
    bwrap: &Path,
    policy: &SandboxPolicy,
    roots: &[PathBuf],
    inner: SpawnSpec,
) -> SpawnSpec {
    let mut args: Vec<String> = vec![
        "--die-with-parent".into(),
        "--ro-bind".into(),
        "/".into(),
        "/".into(),
        "--dev".into(),
        "/dev".into(),
        // A private pid namespace makes `--proc` mount a fresh procfs:
        // host processes (and their environments) stay invisible and
        // cannot be signaled or traced.
        "--unshare-pid".into(),
        "--proc".into(),
        "/proc".into(),
        // A new session detaches bash from the app's controlling
        // terminal: no TIOCSTI keystroke injection into it, and no
        // signals to its foreground process group.
        "--new-session".into(),
    ];
    let push3 = |args: &mut Vec<String>, flag: &str, a: &Path, b: &Path| {
        args.push(flag.to_string());
        args.push(a.display().to_string());
        args.push(b.display().to_string());
    };
    // Host IPC endpoints first, so that the binds below (roots, `/tmp`)
    // still land on top of an emptied directory.
    let ipc = ipc_masks(&|name| std::env::var_os(name), current_uid());
    for dir in &ipc.dirs {
        args.extend([
            "--perms".into(),
            "0700".into(),
            "--tmpfs".into(),
            dir.display().to_string(),
        ]);
    }
    // The temp channel: the scratch is bound over `/tmp`, so `/tmp` is the
    // scratch. Never when a writable root lives under `/tmp` (the overlay
    // would hide it).
    if let Some(scratch) = &policy.temp_scratch
        && let Ok(scratch) = scratch.canonicalize()
        && !roots.iter().any(|root| under_tmp(root))
    {
        push3(&mut args, "--bind", &scratch, Path::new("/tmp"));
    }
    for root in roots {
        push3(&mut args, "--bind", root, root);
    }
    for path in home_write_denied_paths(policy.home.as_deref()) {
        if path.exists() {
            push3(&mut args, "--ro-bind", &path, &path);
        }
    }
    for root in roots {
        protect_git_dir(&mut args, &root.join(GIT_DIR));
    }
    // Masks fail reads loudly (EACCES): an unreadable empty directory or
    // file, not an empty one that reads as blank content.
    let placeholder = deny_placeholder();
    let file_mask = placeholder.as_deref().unwrap_or(Path::new("/dev/null"));
    for path in bubblewrap_read_masks(policy, roots) {
        let Ok(meta) = std::fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            args.extend([
                "--perms".into(),
                "0000".into(),
                "--tmpfs".into(),
                path.display().to_string(),
            ]);
        } else if meta.is_file() {
            push3(&mut args, "--ro-bind", file_mask, &path);
        }
    }
    // Sockets outside the emptied directories, after the root binds so a
    // root cannot expose one again. A file bound over a socket leaves
    // nothing to connect to (`ECONNREFUSED`).
    for socket in &ipc.sockets {
        push3(&mut args, "--ro-bind", file_mask, socket);
    }
    for name in IPC_ENV_VARS {
        args.extend(["--unsetenv".into(), (*name).into()]);
    }
    if !policy.allow_network {
        args.push("--unshare-net".into());
    }
    args.push("--chdir".into());
    args.push(inner.cwd.display().to_string());
    args.push("--".into());
    args.push(inner.program);
    args.extend(inner.args);
    SpawnSpec {
        program: bwrap.display().to_string(),
        args,
        cwd: inner.cwd,
        env: inner.env,
    }
}

/// Anchor a root's `.git` and keep its code-execution paths read-only.
///
/// bubblewrap cannot deny by name, so the anchor is a mount: a `.git`
/// directory is bound onto itself (a mount point cannot be renamed or
/// removed from inside the namespace), then `hooks` and `config` are bound
/// read-only on top. A missing `hooks` directory gets a read-only tmpfs
/// (bubblewrap creates the empty directory, as `git init` would). A `.git`
/// file is bound read-only. Symlinked or absent entries are skipped:
/// bubblewrap refuses symlink destinations, and mounting on a missing
/// `.git` would create one on the host.
fn protect_git_dir(args: &mut Vec<String>, git: &Path) {
    let Ok(meta) = std::fs::symlink_metadata(git) else {
        return;
    };
    let git_s = git.display().to_string();
    if meta.is_file() {
        args.extend(["--ro-bind".into(), git_s.clone(), git_s]);
        return;
    }
    if !meta.is_dir() {
        return;
    }
    args.extend(["--bind".into(), git_s.clone(), git_s]);
    for entry in GIT_PROTECTED {
        let path = git.join(entry);
        let path_s = path.display().to_string();
        match std::fs::symlink_metadata(&path) {
            Ok(meta) if !meta.file_type().is_symlink() => {
                args.extend(["--ro-bind".into(), path_s.clone(), path_s]);
            }
            Err(_) if *entry == "hooks" => {
                args.extend([
                    "--tmpfs".into(),
                    path_s.clone(),
                    "--remount-ro".into(),
                    path_s,
                ]);
            }
            _ => {}
        }
    }
}

/// Existing paths bubblewrap must mask: the deny paths, and blocked file
/// names found under the writable roots. bubblewrap cannot mask by
/// pattern, so this is a spawn-time snapshot: files outside the scan
/// bounds or created later stay readable by bash (see the module docs;
/// the in-tool `path_policy` check covers only the file tools). Masks
/// inside an already-masked directory are dropped (the outer mask hides
/// them, and nothing can be mounted inside an unreadable tmpfs).
fn bubblewrap_read_masks(policy: &SandboxPolicy, roots: &[PathBuf]) -> Vec<PathBuf> {
    let denies = read_denies(policy, roots);
    let mut masks: Vec<PathBuf> = denies
        .paths
        .iter()
        .filter(|path| std::fs::symlink_metadata(path).is_ok_and(|m| !m.file_type().is_symlink()))
        .cloned()
        .collect();
    // bubblewrap cannot mount inside a masked directory, so a private
    // directory with open subtrees is masked entry by entry around them
    // (its entry names stay listable).
    for (dir, open) in &denies.carved {
        mask_around(dir, open, &mut masks);
    }
    let mut budget = MASK_SCAN_LIMIT;
    for root in roots {
        scan_blocked_names(&denies, root, 0, &mut budget, &mut masks);
    }
    masks.sort();
    masks.dedup();
    let mut kept: Vec<PathBuf> = Vec::with_capacity(masks.len());
    for mask in masks {
        if !kept
            .iter()
            .any(|outer| mask != *outer && mask.starts_with(outer))
        {
            kept.push(mask);
        }
    }
    kept
}

/// Mask every entry of `dir` except the `open` subtrees (descending into
/// entries that contain one).
fn mask_around(dir: &Path, open: &[PathBuf], out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if open.contains(&path) {
            continue;
        }
        let is_real_dir = entry.file_type().is_ok_and(|t| t.is_dir());
        if is_real_dir && open.iter().any(|o| o.starts_with(&path)) {
            mask_around(&path, open, out);
        } else {
            out.push(path);
        }
    }
}

fn scan_blocked_names(
    denies: &ReadDenies,
    dir: &Path,
    depth: usize,
    budget: &mut usize,
    out: &mut Vec<PathBuf>,
) {
    if depth > MASK_SCAN_MAX_DEPTH || *budget == 0 {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if *budget == 0 {
            return;
        }
        *budget -= 1;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            if !MASK_SCAN_SKIP.contains(&name.as_ref()) {
                scan_blocked_names(denies, &entry.path(), depth + 1, budget, out);
            }
        } else if kind.is_file() && name_denied(denies, &name) {
            out.push(entry.path());
        }
    }
}

/// An empty, mode-0000 file owned by this user, bound over masked files
/// so reading them fails with `EACCES`. Lives in a private per-user
/// directory (`$XDG_RUNTIME_DIR`, else the temp dir); `None` (fall back
/// to `/dev/null`, which reads as empty) if it cannot be set up safely.
#[cfg(target_os = "linux")]
fn deny_placeholder() -> Option<PathBuf> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt};
    static PLACEHOLDER: std::sync::OnceLock<Option<PathBuf>> = std::sync::OnceLock::new();
    PLACEHOLDER
        .get_or_init(|| {
            let uid = current_uid()?;
            let base = std::env::var_os("XDG_RUNTIME_DIR")
                .map(PathBuf::from)
                .filter(|dir| dir.is_absolute())
                .unwrap_or_else(std::env::temp_dir);
            let dir = base.join(format!("chatshell-sandbox-{uid}"));
            let _ = std::fs::DirBuilder::new().mode(0o700).create(&dir);
            let dir_meta = std::fs::symlink_metadata(&dir).ok()?;
            if !dir_meta.is_dir() || dir_meta.uid() != uid || dir_meta.mode() & 0o077 != 0 {
                return None;
            }
            let file = dir.join("deny-placeholder");
            let _ = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o000)
                .open(&file);
            let meta = std::fs::symlink_metadata(&file).ok()?;
            if !meta.is_file() || meta.uid() != uid || meta.len() != 0 {
                return None;
            }
            if meta.permissions().mode() & 0o777 != 0 {
                std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).ok()?;
            }
            Some(file)
        })
        .clone()
}

#[cfg(not(target_os = "linux"))]
fn deny_placeholder() -> Option<PathBuf> {
    None
}

/// Directories of host IPC endpoints, emptied in the jail (when they
/// exist). `/run/user/<uid>` and `$XDG_RUNTIME_DIR` are added per user.
const IPC_DIRS: &[&str] = &["/run/dbus", "/var/run/dbus", "/tmp/.X11-unix"];

/// Host sockets masked in the jail (when they exist), beside the ones the
/// [`IPC_SOCKET_VARS`] name.
const IPC_SOCKETS: &[&str] = &[
    "/run/docker.sock",
    "/var/run/docker.sock",
    "/run/podman/podman.sock",
    "/run/containerd/containerd.sock",
    "/run/snapd.socket",
];

/// Variables naming a socket: `SSH_AUTH_SOCK` is a path, the D-Bus
/// addresses carry `unix:path=`, `DOCKER_HOST` `unix://`.
const IPC_SOCKET_VARS: &[&str] = &[
    "SSH_AUTH_SOCK",
    "DBUS_SESSION_BUS_ADDRESS",
    "DBUS_SYSTEM_BUS_ADDRESS",
    "DOCKER_HOST",
];

/// Variables removed from the jail's environment: they point programs at
/// the endpoints masked above (or at abstract sockets no mount can hide).
const IPC_ENV_VARS: &[&str] = &[
    "DBUS_SESSION_BUS_ADDRESS",
    "DBUS_SYSTEM_BUS_ADDRESS",
    "SSH_AUTH_SOCK",
    "SSH_AGENT_PID",
    "GPG_AGENT_INFO",
    "WAYLAND_DISPLAY",
    "DISPLAY",
];

/// Host IPC endpoints the jail hides. A read-only bind does not stop
/// `connect()` on a socket, and `--unshare-net` covers only abstract
/// sockets, so every reachable socket file is a way out of the jail: the
/// session bus runs `systemd-run --user` outside it and reads the Secret
/// Service; the SSH and GPG agents sign with keys whose files are masked;
/// a container socket controls the host.
#[derive(Debug, Default, PartialEq, Eq)]
struct IpcMasks {
    /// Emptied with a tmpfs.
    dirs: Vec<PathBuf>,
    /// Covered with the deny placeholder.
    sockets: Vec<PathBuf>,
}

/// The existing endpoints to hide, for this environment and user.
fn ipc_masks(env: &dyn Fn(&str) -> Option<std::ffi::OsString>, uid: Option<u32>) -> IpcMasks {
    let existing_dir = |path: PathBuf| {
        let path = path.canonicalize().ok()?;
        (path.is_dir() && path != Path::new("/")).then_some(path)
    };
    let mut dirs: Vec<PathBuf> = IPC_DIRS.iter().map(PathBuf::from).collect();
    dirs.extend(uid.map(|uid| PathBuf::from(format!("/run/user/{uid}"))));
    dirs.extend(
        env("XDG_RUNTIME_DIR")
            .map(PathBuf::from)
            .filter(|dir| dir.is_absolute()),
    );
    let mut dirs: Vec<PathBuf> = dirs.into_iter().filter_map(existing_dir).collect();
    dirs.sort();
    dirs.dedup();

    let mut sockets: Vec<PathBuf> = IPC_SOCKETS.iter().map(PathBuf::from).collect();
    for name in IPC_SOCKET_VARS {
        let Some(value) = env(name) else { continue };
        sockets.extend(socket_paths(&value.to_string_lossy()));
    }
    let mut sockets: Vec<PathBuf> = sockets
        .into_iter()
        .filter_map(|path| path.canonicalize().ok())
        .filter(|path| is_socket(path) && !dirs.iter().any(|dir| path.starts_with(dir)))
        .collect();
    sockets.sort();
    sockets.dedup();
    IpcMasks { dirs, sockets }
}

/// Socket paths in a variable's value: a plain absolute path, the
/// `unix:path=` entries of a D-Bus address list, or a `unix://` URL.
fn socket_paths(value: &str) -> Vec<PathBuf> {
    if let Some(path) = value.strip_prefix("unix://") {
        return vec![PathBuf::from(path)];
    }
    if value.starts_with('/') {
        return vec![PathBuf::from(value)];
    }
    value
        .split(';')
        .filter_map(|address| address.strip_prefix("unix:"))
        .flat_map(|params| params.split(','))
        .filter_map(|param| param.strip_prefix("path="))
        .map(PathBuf::from)
        .collect()
}

#[cfg(unix)]
fn is_socket(path: &Path) -> bool {
    use std::os::unix::fs::FileTypeExt;
    std::fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_socket())
}

#[cfg(not(unix))]
fn is_socket(_path: &Path) -> bool {
    false
}

/// The calling process's uid: `/proc/self` is owned by it (Linux only, the
/// one platform that runs bubblewrap).
#[cfg(target_os = "linux")]
fn current_uid() -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata("/proc/self").ok().map(|m| m.uid())
}

#[cfg(not(target_os = "linux"))]
fn current_uid() -> Option<u32> {
    None
}

// ---------------------------------------------------------------------------
// Windows MXC
// ---------------------------------------------------------------------------

/// The concrete launch request for `policy`: deny patterns expanded to
/// existing paths (snapshot semantics, like the bubblewrap masks).
pub fn mxc_launch(
    policy: &SandboxPolicy,
    inner: &SpawnSpec,
) -> Result<crate::mxc_launch::MxcLaunch, SandboxError> {
    let roots = canonical_roots(&policy.writable_roots)?;
    Ok(build_mxc_launch(policy, &roots, inner))
}

fn build_mxc_launch(
    policy: &SandboxPolicy,
    roots: &[PathBuf],
    inner: &SpawnSpec,
) -> crate::mxc_launch::MxcLaunch {
    let existing = |paths: Vec<PathBuf>| -> Vec<PathBuf> {
        paths.into_iter().filter(|path| path.exists()).collect()
    };
    let git_protected = roots.iter().flat_map(|root| {
        GIT_PROTECTED
            .iter()
            .map(move |entry| root.join(GIT_DIR).join(entry))
    });
    crate::mxc_launch::MxcLaunch {
        command: std::iter::once(inner.program.clone())
            .chain(inner.args.iter().cloned())
            .collect(),
        cwd: inner.cwd.clone(),
        writable_roots: roots.to_vec(),
        read_only: existing(
            home_write_denied_paths(policy.home.as_deref())
                .into_iter()
                .chain(git_protected)
                .collect(),
        ),
        denied: existing(bubblewrap_read_masks(policy, roots)),
        allow_network: policy.allow_network,
    }
}

fn mxc_spec(
    helper: &Path,
    policy: &SandboxPolicy,
    roots: &[PathBuf],
    inner: SpawnSpec,
) -> Result<SpawnSpec, SandboxError> {
    let launch = build_mxc_launch(policy, roots, &inner);
    // MXC needs an explicit child environment; an inheriting spec passes
    // the host environment through unchanged.
    let mut env = inner
        .env
        .clone()
        .unwrap_or_else(|| std::env::vars().collect());
    crate::mxc_launch::encode(&launch, &mut env)
        .map_err(|e| SandboxError::Launch(e.to_string()))?;
    Ok(SpawnSpec {
        program: helper.display().to_string(),
        args: vec![crate::mxc_launch::MXC_HELPER_FLAG.to_string()],
        cwd: inner.cwd,
        env: Some(env),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(root: &Path, network: bool) -> SandboxPolicy {
        SandboxPolicy {
            writable_roots: vec![root.to_path_buf()],
            allow_network: network,
            home: Some(PathBuf::from("/Users/tester")),
            private_dirs: Vec::new(),
            private_exceptions: Vec::new(),
            temp_scratch: None,
        }
    }

    fn inner(cwd: &Path) -> SpawnSpec {
        SpawnSpec::new("bash", cwd)
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn seatbelt_passes_paths_only_as_parameters() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let spec = wrap(
            &SandboxBackend::Seatbelt,
            &policy(&root, false),
            inner(&root),
        )
        .unwrap();
        assert_eq!(spec.program, SANDBOX_EXEC);
        let profile = &spec.args[1];
        assert!(!profile.contains(&root.display().to_string()));
        assert!(!profile.contains("/Users/tester"));
        assert!(
            spec.args
                .iter()
                .any(|arg| arg == &format!("WRITABLE_ROOT_0={}", root.display()))
        );
        let dash = spec.args.iter().position(|a| a == "--").unwrap();
        assert_eq!(spec.args[dash + 1], "bash");
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn seatbelt_network_rules_follow_policy() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let off = wrap(
            &SandboxBackend::Seatbelt,
            &policy(&root, false),
            inner(&root),
        )
        .unwrap();
        assert!(off.args[1].contains("localhost:*"));
        assert!(!off.args[1].contains("(allow network*)"));
        let on = wrap(
            &SandboxBackend::Seatbelt,
            &policy(&root, true),
            inner(&root),
        )
        .unwrap();
        assert!(on.args[1].contains("(allow network*)"));
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn seatbelt_profile_has_anchor_and_read_denies() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let spec = wrap(
            &SandboxBackend::Seatbelt,
            &policy(&root, false),
            inner(&root),
        )
        .unwrap();
        let profile = &spec.args[1];
        assert!(profile.contains("(deny file-write-unlink (literal (param \"ANCHOR_"));
        // Project secrets files and tool credentials are readable to
        // programs (masking covers their values); the protected list is not.
        assert!(!profile.contains(r#"\.env"#), "{profile}");
        let param = |value: &str| spec.args.iter().any(|a| a.ends_with(&format!("={value}")));
        assert!(!param("/Users/tester/.aws"));
        assert!(!param("/Users/tester/.npmrc"));
        assert!(param("/Users/tester/.gnupg"));
        assert!(param("/Users/tester/.bash_history"));
        // `~/.ssh` is closed except its config, known hosts and public keys.
        assert!(param("/Users/tester/.ssh"));
        assert!(param("/Users/tester/.ssh/config"));
        assert!(param("/Users/tester/.ssh/known_hosts"));
        assert!(profile.contains("(require-not (subpath (param \"READ_OPEN_"));
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn invalid_roots_are_rejected() {
        let backend = SandboxBackend::Seatbelt;
        let mut p = policy(Path::new("relative"), false);
        assert!(matches!(
            wrap(&backend, &p, inner(Path::new("/"))),
            Err(SandboxError::InvalidRoot(_))
        ));
        p.writable_roots = vec![PathBuf::from("/")];
        assert_eq!(
            wrap(&backend, &p, inner(Path::new("/"))),
            Err(SandboxError::RootIsFilesystemRoot)
        );
        p.writable_roots = vec![PathBuf::from("/definitely/not/here")];
        assert!(wrap(&backend, &p, inner(Path::new("/"))).is_err());
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn bubblewrap_argv_binds_roots_and_masks_secrets() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("app")).unwrap();
        std::fs::write(root.join("app/.env"), "SECRET=1").unwrap();
        let backend = SandboxBackend::Bubblewrap(PathBuf::from("/usr/bin/bwrap"));
        let spec = wrap(&backend, &policy(&root, false), inner(&root)).unwrap();
        assert_eq!(spec.program, "/usr/bin/bwrap");
        let args = spec.args.join(" ");
        let root_s = root.display().to_string();
        assert!(args.contains(&format!("--bind {root_s} {root_s}")));
        // A project `.env` stays readable: dev servers load it.
        assert!(!args.contains(&format!("{root_s}/app/.env")), "{args}");
        assert!(args.contains("--unshare-net"));
        let on = wrap(&backend, &policy(&root, true), inner(&root)).unwrap();
        assert!(!on.args.iter().any(|a| a == "--unshare-net"));
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn seatbelt_anchors_git_by_name() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let spec = wrap(
            &SandboxBackend::Seatbelt,
            &policy(&root, false),
            inner(&root),
        )
        .unwrap();
        let profile = &spec.args[1];
        let git = root.join(".git");
        let param = spec
            .args
            .iter()
            .find_map(|arg| {
                arg.strip_suffix(&format!("={}", git.display()))
                    .filter(|name| name.starts_with("GIT_ANCHOR_"))
            })
            .expect("git anchor parameter");
        let rule = format!("(deny file-write* (literal (param \"{param}\")))");
        let rule_at = profile.find(&rule).expect("git anchor rule");
        let allow_at = profile.find("(allow file-write* (subpath").unwrap();
        assert!(rule_at > allow_at, "anchor must follow the allows");
        for protected in ["hooks", "config"] {
            let path = format!("={}", git.join(protected).display());
            assert!(spec.args.iter().any(|a| a.ends_with(&path)), "{protected}");
        }
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn bubblewrap_anchors_git_directory_and_isolates_pids() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::write(root.join(".git/config"), "").unwrap();
        let backend = SandboxBackend::Bubblewrap(PathBuf::from("/usr/bin/bwrap"));
        let spec = wrap(&backend, &policy(&root, false), inner(&root)).unwrap();
        let args = spec.args.join(" ");
        let git = root.join(".git").display().to_string();
        let anchor = format!("--bind {git} {git}");
        let hooks = format!("--tmpfs {git}/hooks --remount-ro {git}/hooks");
        let config = format!("--ro-bind {git}/config {git}/config");
        let root_bind = args
            .find(&format!("--bind {0} {0} ", root.display()))
            .unwrap();
        let anchor_at = args.find(&anchor).expect("git self-bind");
        let hooks_at = args.find(&hooks).expect("read-only hooks tmpfs");
        let config_at = args.find(&config).expect("read-only config");
        assert!(root_bind < anchor_at && anchor_at < hooks_at && anchor_at < config_at);
        assert!(spec.args.iter().any(|a| a == "--unshare-pid"));
        let pid = spec.args.iter().position(|a| a == "--unshare-pid").unwrap();
        let proc = spec.args.iter().position(|a| a == "--proc").unwrap();
        assert!(pid < proc);
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn seatbelt_hides_other_process_environments_and_the_keychain() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let spec = wrap(
            &SandboxBackend::Seatbelt,
            &policy(&root, true),
            inner(&root),
        )
        .unwrap();
        let profile = &spec.args[1];
        let allow = profile.find("(allow sysctl-read)\n").unwrap();
        let deny = profile
            .find(r#"(deny sysctl-read (sysctl-name-regex #"procargs"))"#)
            .expect("procargs deny");
        let pid_deny = profile.find("(deny process-info-pidinfo)").unwrap();
        let pid_allow = profile
            .find("(allow process-info-pidinfo (target same-sandbox))")
            .unwrap();
        assert!(allow < deny && pid_deny < pid_allow);
        // The keychain service is reachable only with network.
        assert!(profile.contains("com.apple.SecurityServer"));
        let off = wrap(
            &SandboxBackend::Seatbelt,
            &policy(&root, false),
            inner(&root),
        )
        .unwrap();
        assert!(!off.args[1].contains("com.apple.SecurityServer"));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn keychain_files_open_only_with_network() {
        let root = tempfile::tempdir().unwrap();
        let root = root.path().canonicalize().unwrap();
        let keychains = resolved(Path::new("/Users/tester/Library/Keychains"));
        let off = read_denies(&policy(&root, false), std::slice::from_ref(&root));
        assert!(off.paths.contains(&keychains));
        let on = read_denies(&policy(&root, true), std::slice::from_ref(&root));
        assert!(!on.paths.contains(&keychains));
        // Browser data stays closed either way.
        assert!(on.paths.iter().any(|p| p.ends_with("Library/Safari")));
    }

    // Seatbelt socket list over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn ipc_sockets_named_only_by_the_login_shell_are_denied_too() {
        let vars = |pairs: &[(&str, &str)]| -> Vec<(String, String)> {
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        };
        let jail = Some(vars(&[("PATH", "/bin")]));
        let source = vars(&[("SSH_AUTH_SOCK", "/opt/agent.sock"), ("DOCKER_HOST", "")]);
        assert_eq!(
            ipc_env_values(&jail, &source, "SSH_AUTH_SOCK"),
            vec!["/opt/agent.sock"]
        );
        assert!(ipc_env_values(&jail, &source, "DOCKER_HOST").is_empty());
        let both = Some(vars(&[("SSH_AUTH_SOCK", "/opt/agent.sock")]));
        assert_eq!(ipc_env_values(&both, &source, "SSH_AUTH_SOCK").len(), 1);
        let env = |name: &str| ipc_env_values(&jail, &source, name);
        let denied = seatbelt_ipc_sockets(None, &env);
        assert!(
            denied.contains(&PathBuf::from("/opt/agent.sock")),
            "{denied:?}"
        );
    }

    // Seatbelt argument builder over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn seatbelt_denies_host_ipc_sockets_and_unsets_their_variables() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut spawn = inner(&root);
        spawn.env = Some(vec![
            ("PATH".into(), "/usr/bin:/bin".into()),
            ("SSH_AUTH_SOCK".into(), "/opt/agents/agent.sock".into()),
            (
                "DOCKER_HOST".into(),
                "unix:///opt/engine/docker.sock".into(),
            ),
            ("GPG_AGENT_INFO".into(), "/opt/gpg".into()),
        ]);
        for network in [false, true] {
            let spec = wrap(
                &SandboxBackend::Seatbelt,
                &policy(&root, network),
                spawn.clone(),
            )
            .unwrap();
            let profile = &spec.args[1];
            assert!(profile.contains(SEATBELT_LAUNCHD_SOCKETS), "{profile}");
            let denied: Vec<&str> = spec
                .args
                .iter()
                .filter_map(|a| a.strip_prefix("IPC_DENY_"))
                .filter_map(|a| a.split_once('=').map(|(_, path)| path))
                .collect();
            for path in [
                "/Users/tester/.docker/run",
                "/Users/tester/.orbstack/run",
                "/Users/tester/.gnupg",
                "/var/run/docker.sock",
                "/opt/agents/agent.sock",
                "/opt/engine/docker.sock",
            ] {
                assert!(denied.contains(&path), "{path} not in {denied:?}");
            }
            // The denies follow the network allows, so they win.
            let allow = profile.rfind("(allow network").unwrap();
            let deny = profile
                .find("(deny network-outbound (remote unix-socket")
                .unwrap();
            assert!(allow < deny, "{profile}");
            let env = spec.env.unwrap();
            assert!(env.iter().any(|(k, _)| k == "PATH"), "{env:?}");
            for name in ["SSH_AUTH_SOCK", "GPG_AGENT_INFO"] {
                assert!(!env.iter().any(|(k, _)| k == name), "{name}: {env:?}");
            }
        }
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn bubblewrap_starts_a_new_session() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let backend = SandboxBackend::Bubblewrap(PathBuf::from("/usr/bin/bwrap"));
        let spec = wrap(&backend, &policy(&root, false), inner(&root)).unwrap();
        let session = spec.args.iter().position(|a| a == "--new-session");
        let dash = spec.args.iter().position(|a| a == "--").unwrap();
        assert!(session.is_some_and(|at| at < dash), "{:?}", spec.args);
    }

    #[test]
    fn socket_paths_come_from_paths_bus_addresses_and_unix_urls() {
        assert_eq!(
            socket_paths("/tmp/ssh-x/agent.1"),
            [PathBuf::from("/tmp/ssh-x/agent.1")]
        );
        assert_eq!(
            socket_paths("unix:path=/run/user/1000/bus,guid=ab;unix:abstract=/tmp/dbus-x"),
            [PathBuf::from("/run/user/1000/bus")]
        );
        assert_eq!(
            socket_paths("unix:///run/docker.sock"),
            [PathBuf::from("/run/docker.sock")]
        );
        assert!(socket_paths("tcp://127.0.0.1:2375").is_empty());
        assert!(socket_paths("unix:abstract=/tmp/dbus-x").is_empty());
    }

    // Unix sockets and POSIX paths.
    #[cfg(unix)]
    #[test]
    fn ipc_masks_empty_the_runtime_dir_and_cover_named_sockets() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let runtime = base.join("runtime");
        let agents = base.join("agents");
        std::fs::create_dir_all(&runtime).unwrap();
        std::fs::create_dir_all(&agents).unwrap();
        let _bus = std::os::unix::net::UnixListener::bind(runtime.join("bus")).unwrap();
        let _agent = std::os::unix::net::UnixListener::bind(agents.join("agent.1")).unwrap();
        std::fs::write(agents.join("not-a-socket"), "").unwrap();
        let env = |name: &str| -> Option<std::ffi::OsString> {
            match name {
                "XDG_RUNTIME_DIR" => Some(runtime.clone().into()),
                "DBUS_SESSION_BUS_ADDRESS" => {
                    Some(format!("unix:path={}", runtime.join("bus").display()).into())
                }
                "SSH_AUTH_SOCK" => Some(agents.join("agent.1").into()),
                "DOCKER_HOST" => {
                    Some(format!("unix://{}", agents.join("not-a-socket").display()).into())
                }
                _ => None,
            }
        };
        let masks = ipc_masks(&env, None);
        assert!(masks.dirs.contains(&runtime), "{masks:?}");
        // The bus sits in the emptied runtime dir: no separate mask. A
        // variable naming something that is not a socket masks nothing.
        assert!(masks.sockets.contains(&agents.join("agent.1")), "{masks:?}");
        assert!(
            !masks.sockets.iter().any(|s| s.starts_with(&runtime)),
            "{masks:?}"
        );
        assert!(
            !masks.sockets.contains(&agents.join("not-a-socket")),
            "{masks:?}"
        );
        // `/` is never emptied, and a relative runtime dir is ignored.
        let root = |name: &str| (name == "XDG_RUNTIME_DIR").then(|| "/".into());
        assert!(!ipc_masks(&root, None).dirs.contains(&PathBuf::from("/")));
        let relative = |name: &str| (name == "XDG_RUNTIME_DIR").then(|| ".".into());
        let cwd = std::env::current_dir().unwrap().canonicalize().unwrap();
        assert!(!ipc_masks(&relative, None).dirs.contains(&cwd));
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn bubblewrap_unsets_the_ipc_variables() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let backend = SandboxBackend::Bubblewrap(PathBuf::from("/usr/bin/bwrap"));
        let args = wrap(&backend, &policy(&root, true), inner(&root))
            .unwrap()
            .args;
        let dash = args.iter().position(|a| a == "--").unwrap();
        for name in [
            "DBUS_SESSION_BUS_ADDRESS",
            "SSH_AUTH_SOCK",
            "GPG_AGENT_INFO",
        ] {
            assert!(
                args[..dash]
                    .windows(2)
                    .any(|w| w[0] == "--unsetenv" && w[1] == name),
                "{name}: {args:?}"
            );
        }
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn bubblewrap_binds_git_file_read_only_and_skips_missing_git() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let backend = SandboxBackend::Bubblewrap(PathBuf::from("/usr/bin/bwrap"));
        let spec = wrap(&backend, &policy(&root, false), inner(&root)).unwrap();
        assert!(!spec.args.join(" ").contains(".git"));
        std::fs::write(root.join(".git"), "gitdir: /elsewhere\n").unwrap();
        let spec = wrap(&backend, &policy(&root, false), inner(&root)).unwrap();
        let git = root.join(".git").display().to_string();
        let args = spec.args.join(" ");
        assert!(args.contains(&format!("--ro-bind {git} {git}")), "{args}");
        assert!(!args.contains(&format!("{git}/hooks")), "{args}");
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn private_dirs_are_denied_unless_they_contain_a_root() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let root = base.join("work");
        std::fs::create_dir_all(&root).unwrap();
        let mut p = policy(&root, false);
        p.private_dirs = vec![base.join("app-data"), base.clone()];
        let spec = wrap(&SandboxBackend::Seatbelt, &p, inner(&root)).unwrap();
        let app_data = format!("={}", base.join("app-data").display());
        assert!(
            spec.args
                .iter()
                .any(|a| a.starts_with("READ_DENY_") && a.ends_with(&app_data))
        );
        // `base` contains the writable root: denying it would make the
        // workspace unreadable, so it is skipped.
        let base_deny = format!("={}", base.display());
        assert!(
            !spec
                .args
                .iter()
                .any(|a| a.starts_with("READ_DENY_") && a.ends_with(&base_deny))
        );
    }

    #[test]
    fn private_exceptions_are_carved_out_of_the_seatbelt_deny() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let root = base.join("work");
        std::fs::create_dir_all(&root).unwrap();
        let app_data = base.join("app-data");
        let skills = app_data.join("skills");
        let mut p = policy(&root, false);
        p.private_dirs = vec![app_data.clone()];
        p.private_exceptions = vec![skills.clone(), base.join("unrelated")];
        let profile = seatbelt_profile(&p, &[root], &None);
        let param = |prefix: &str, path: &Path| {
            profile
                .params
                .iter()
                .find(|(n, p)| n.starts_with(prefix) && p == path)
                .map(|(n, _)| n.clone())
                .unwrap()
        };
        let deny = param("READ_DENY", &app_data);
        let open = param("READ_OPEN", &skills);
        assert!(
            profile.profile.contains(&format!(
                "(deny file-read* (require-all (subpath (param \"{deny}\")) (require-not (subpath (param \"{open}\")))))"
            )),
            "{}",
            profile.profile
        );
        // No plain deny of the whole directory, and nothing is allowed.
        assert!(
            !profile
                .profile
                .contains(&format!("(deny file-read* (subpath (param \"{deny}\")))"))
        );
        assert!(
            !profile
                .profile
                .contains("(allow file-read* (subpath (param \"READ_OPEN")
        );
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn bubblewrap_masks_around_private_exceptions() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let root = base.join("work");
        let app_data = base.join("app-data");
        let skills = app_data.join("skills");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(skills.join("notes")).unwrap();
        std::fs::create_dir_all(app_data.join("logs")).unwrap();
        std::fs::write(app_data.join("data.db"), "x").unwrap();
        let mut p = policy(&root, false);
        p.private_dirs = vec![app_data.clone()];
        p.private_exceptions = vec![skills.clone()];
        let masks = bubblewrap_read_masks(&p, &[root]);
        assert!(masks.contains(&app_data.join("data.db")), "{masks:?}");
        assert!(masks.contains(&app_data.join("logs")), "{masks:?}");
        assert!(!masks.iter().any(|m| m.starts_with(&skills)), "{masks:?}");
        assert!(!masks.contains(&app_data), "{masks:?}");
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn bubblewrap_masks_fail_reads_loudly() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let home = base.join("home");
        let root = base.join("work");
        std::fs::create_dir_all(home.join(".ssh")).unwrap();
        std::fs::write(home.join(".ssh/id_ed25519"), "KEY").unwrap();
        std::fs::write(home.join(".ssh/id_ed25519.pub"), "PUB").unwrap();
        std::fs::write(home.join(".ssh/config"), "Host *").unwrap();
        std::fs::create_dir_all(home.join(".gnupg/private-keys-v1.d")).unwrap();
        std::fs::write(home.join(".bash_history"), "export KEY=1").unwrap();
        std::fs::create_dir_all(home.join(".aws")).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join(".env.test"), "SECRET=1").unwrap();
        let mut p = policy(&root, false);
        p.home = Some(home.clone());
        // Nested under the `~/.gnupg` mask: must be dropped.
        p.private_dirs = vec![home.join(".gnupg/private-keys-v1.d")];
        let backend = SandboxBackend::Bubblewrap(PathBuf::from("/usr/bin/bwrap"));
        let spec = wrap(&backend, &p, inner(&root)).unwrap();
        let args = spec.args.join(" ");
        let file_mask = deny_placeholder()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "/dev/null".into());
        let gnupg = home.join(".gnupg").display().to_string();
        assert!(
            args.contains(&format!("--perms 0000 --tmpfs {gnupg} ")),
            "{args}"
        );
        assert!(!args.contains(&format!("{gnupg}/private")), "{args}");
        // `~/.ssh`: the private key is masked, its public key and config
        // stay readable.
        let key = home.join(".ssh/id_ed25519").display().to_string();
        assert!(
            args.contains(&format!("--ro-bind {file_mask} {key} ")),
            "{args}"
        );
        assert!(!args.contains(".ssh/id_ed25519.pub"), "{args}");
        assert!(!args.contains(".ssh/config"), "{args}");
        let history = home.join(".bash_history").display().to_string();
        assert!(
            args.contains(&format!("--ro-bind {file_mask} {history}")),
            "{args}"
        );
        // Tool credentials and project secrets files are readable.
        assert!(
            !args.contains(&home.join(".aws").display().to_string()),
            "{args}"
        );
        assert!(!args.contains(".env.test"), "{args}");
    }

    /// CX-10: one fixture tree, the same verdicts from Seatbelt (path
    /// parameters), bubblewrap (masks) and MXC (denied paths).
    #[cfg(unix)]
    #[test]
    fn the_protected_list_is_the_same_on_every_backend() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path().canonicalize().unwrap();
        let home = base.join("home");
        let root = base.join("project");
        for d in [".ssh", ".gnupg", ".aws", ".config/gh"] {
            std::fs::create_dir_all(home.join(d)).unwrap();
        }
        std::fs::create_dir_all(&root).unwrap();
        for f in [
            ".ssh/id_ed25519",
            ".ssh/id_ed25519.pub",
            ".ssh/deploy.pem",
            ".ssh/config",
            ".ssh/known_hosts",
            ".gnupg/pubring.kbx",
            ".aws/credentials",
            ".npmrc",
            ".bash_history",
            ".zshrc",
            ".config/gh/hosts.yml",
        ] {
            std::fs::write(home.join(f), "x").unwrap();
        }
        std::fs::write(root.join(".env"), "x").unwrap();
        let mut p = policy(&root, false);
        p.home = Some(home.clone());
        let roots = [root.clone()];

        let closed = [
            home.join(".ssh/id_ed25519"),
            home.join(".ssh/deploy.pem"),
            home.join(".gnupg/pubring.kbx"),
            home.join(".bash_history"),
        ];
        let open = [
            home.join(".ssh/id_ed25519.pub"),
            home.join(".ssh/config"),
            home.join(".ssh/known_hosts"),
            home.join(".aws/credentials"),
            home.join(".npmrc"),
            home.join(".zshrc"),
            home.join(".config/gh/hosts.yml"),
            root.join(".env"),
        ];

        // Seatbelt: a path is closed when a deny parameter covers it and no
        // open parameter (a carved exception) does.
        let built = seatbelt_profile(&p, &roots, &None);
        let params = |prefix: &str| -> Vec<PathBuf> {
            built
                .params
                .iter()
                .filter(|(name, _)| name.starts_with(prefix))
                .map(|(_, path)| path.clone())
                .collect()
        };
        let (denied, reopened) = (params("READ_DENY"), params("READ_OPEN"));
        let seatbelt_closed = |path: &Path| {
            denied.iter().any(|d| path.starts_with(d))
                && !reopened.iter().any(|o| path.starts_with(o))
        };
        // bubblewrap and MXC: masked paths and everything below them.
        let masks = bubblewrap_read_masks(&p, &roots);
        let masked = |path: &Path| masks.iter().any(|m| path.starts_with(m));
        let mxc = build_mxc_launch(&p, &roots, &inner(&root));
        let mxc_closed = |path: &Path| mxc.denied.iter().any(|m| path.starts_with(m));

        for path in &closed {
            assert!(seatbelt_closed(path), "seatbelt open: {}", path.display());
            assert!(masked(path), "bubblewrap open: {}", path.display());
            assert!(mxc_closed(path), "mxc open: {}", path.display());
        }
        for path in &open {
            assert!(
                !seatbelt_closed(path),
                "seatbelt closed: {}",
                path.display()
            );
            assert!(!masked(path), "bubblewrap closed: {}", path.display());
            assert!(!mxc_closed(path), "mxc closed: {}", path.display());
        }
    }

    #[test]
    fn regex_escape_covers_metacharacters() {
        assert_eq!(sbpl_regex_escape(".env.local"), r"\.env\.local");
        assert_eq!(sbpl_regex_escape("a+b"), r"a\+b");
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn bubblewrap_binds_the_scratch_over_tmp() {
        let dir = tempfile::tempdir_in(dirs::home_dir().unwrap()).unwrap();
        let root = dir.path().canonicalize().unwrap();
        let scratch = root.join("scratch");
        std::fs::create_dir_all(&scratch).unwrap();
        let backend = SandboxBackend::Bubblewrap(PathBuf::from("/usr/bin/bwrap"));
        let mut p = policy(&root, false);
        p.writable_roots.push(scratch.clone());
        p.temp_scratch = Some(scratch.clone());
        let args = wrap(&backend, &p, inner(&root)).unwrap().args.join(" ");
        assert!(args.contains(&format!("--bind {} /tmp", scratch.display())));
        // An alias, never a writable-root bind of /tmp itself.
        assert!(!args.contains("--bind /tmp /tmp"));
        // Without the channel, /tmp stays as the read-only base shows it.
        p.temp_scratch = None;
        let args = wrap(&backend, &p, inner(&root)).unwrap().args.join(" ");
        assert!(!args.contains(" /tmp "));
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn the_tmp_overlay_never_hides_a_root_under_tmp() {
        let dir = tempfile::tempdir_in("/tmp").unwrap();
        let root = dir.path().canonicalize().unwrap();
        let backend = SandboxBackend::Bubblewrap(PathBuf::from("/usr/bin/bwrap"));
        let mut p = policy(&root, false);
        p.temp_scratch = Some(root.clone());
        let args = wrap(&backend, &p, inner(&root)).unwrap().args;
        // Compare whole arguments: on Linux the root's own `--bind R R`
        // starts with the text `--bind R /tmp`.
        assert!(
            !args.windows(3).any(|w| w[0] == "--bind" && w[2] == "/tmp"),
            "nothing may be bound over /tmp: {args:?}"
        );
        if cfg!(target_os = "linux") {
            assert!(!temp_channel_available(std::slice::from_ref(&root)));
            let policy = SandboxPolicy::for_bash(None, &root, false);
            assert_eq!(policy.temp_scratch, None);
            assert_eq!(describe_temp_channel(&policy), None);
        }
    }

    // Seatbelt and bubblewrap argument builders over POSIX paths.
    #[cfg(unix)]
    #[test]
    fn seatbelt_allows_the_resolved_tmp_with_the_channel() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let mut p = policy(&root, false);
        p.temp_scratch = Some(root.clone());
        let spec = wrap(&SandboxBackend::Seatbelt, &p, inner(&root)).unwrap();
        let tmp = resolved(Path::new("/tmp")).display().to_string();
        assert!(
            spec.args
                .iter()
                .any(|a| a.starts_with("TEMP_ROOT_") && a.ends_with(&format!("={tmp}")))
        );
        assert!(spec.args[1].contains("(allow file-write* (subpath (param \"TEMP_ROOT_"));
        p.temp_scratch = None;
        let spec = wrap(&SandboxBackend::Seatbelt, &p, inner(&root)).unwrap();
        assert!(!spec.args[1].contains("TEMP_ROOT"));
    }

    #[test]
    fn the_temp_channel_follows_the_platform() {
        let home = dirs::home_dir().unwrap();
        let policy = SandboxPolicy::for_bash(None, &home.join("scratch"), false);
        if cfg!(any(target_os = "macos", target_os = "linux")) {
            assert_eq!(policy.temp_scratch, Some(home.join("scratch")));
            assert!(describe_temp_channel(&policy).is_some());
        } else {
            assert_eq!(policy.temp_scratch, None);
        }
        // The channel is never a writable root.
        assert!(!policy.writable_roots.iter().any(|r| r.starts_with("/tmp")));
    }

    #[test]
    fn mxc_spec_relaunches_the_helper_with_the_request_in_env() {
        let dir = tempfile::tempdir().unwrap();
        // Roots reach MXC simplified (`\\?\C:\x` -> `C:\x`).
        let root = simplify_verbatim(dir.path().canonicalize().unwrap());
        std::fs::create_dir_all(root.join(".git/hooks")).unwrap();
        std::fs::write(root.join(".env"), "SECRET=1").unwrap();
        let backend = SandboxBackend::Mxc {
            helper: PathBuf::from(r"C:\Program Files\ChatShell\chatshell.exe"),
        };
        let mut inner = inner(&root);
        inner.env = Some(vec![("PATH".into(), "/bin".into())]);
        let spec = wrap(&backend, &policy(&root, false), inner).unwrap();
        assert_eq!(spec.program, r"C:\Program Files\ChatShell\chatshell.exe");
        assert_eq!(
            spec.args,
            vec![crate::mxc_launch::MXC_HELPER_FLAG.to_string()]
        );
        let mut env: std::collections::HashMap<String, String> =
            spec.env.unwrap().into_iter().collect();
        let launch = crate::mxc_launch::decode(&mut env).unwrap();
        assert_eq!(env.get("PATH").map(String::as_str), Some("/bin"));
        assert_eq!(launch.command, vec!["bash".to_string()]);
        assert_eq!(launch.writable_roots, vec![root.clone()]);
        assert!(launch.read_only.contains(&root.join(".git/hooks")));
        // A project `.env` stays readable to programs.
        assert!(!launch.denied.contains(&root.join(".env")));
        assert!(!launch.allow_network);
    }

    #[cfg(windows)]
    #[test]
    fn a_drive_root_is_a_filesystem_root() {
        let drive = std::env::var("SystemDrive").unwrap_or_else(|_| "C:".to_string());
        let root = PathBuf::from(format!("{drive}\\"));
        let mut p = policy(&root, false);
        p.writable_roots = vec![root.clone()];
        let backend = SandboxBackend::Mxc {
            helper: PathBuf::from(r"C:\x\chatshell.exe"),
        };
        assert_eq!(
            wrap(&backend, &p, inner(&root)),
            Err(SandboxError::RootIsFilesystemRoot)
        );
    }

    #[test]
    fn mxc_launch_lists_only_existing_paths() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let launch = mxc_launch(&policy(&root, true), &inner(&root)).unwrap();
        assert!(launch.read_only.iter().all(|path| path.exists()));
        assert!(launch.denied.iter().all(|path| path.exists()));
        assert!(launch.allow_network);
    }

    #[test]
    fn verbatim_drive_paths_are_simplified() {
        assert_eq!(
            simplify_verbatim(PathBuf::from(r"\\?\C:\work")),
            PathBuf::from(r"C:\work")
        );
        assert_eq!(
            simplify_verbatim(PathBuf::from(r"\\?\UNC\server\share")),
            PathBuf::from(r"\\?\UNC\server\share")
        );
        assert_eq!(
            simplify_verbatim(PathBuf::from("/tmp/work")),
            PathBuf::from("/tmp/work")
        );
    }
}
