//! Portable translation of a [`MxcLaunch`] into a native MXC request.
//!
//! Profile (requirements FR-23), identical in shape to Seatbelt/bubblewrap:
//! - reads: every mounted local volume root read-only (recursive), minus
//!   `denied` (letters with no usable volume are left out, see
//!   [`select_read_roots`]);
//! - writes: the writable roots, minus the `read_only` carveouts
//!   (BaseContainer lets a more specific path override an ancestor grant);
//! - network: loopback only (both directions, so local dev servers work)
//!   unless `allow_network`.
//!
//! Denied files are widened to every hard-link name of the same file
//! (requirements FR-25): an allowed alias must not read a denied file.

use anyhow::{Result, bail, ensure};
use chatshell_agent_core::mxc_launch::MxcLaunch;
use mxc_sdk::mxc_common::cmdline::{CommandLineContext, cmdline_from_argv_for_context};
use mxc_sdk::mxc_common::models::{
    BaseProcessUiConfig, ContainerPolicy, ExecutionRequest, NetworkAction, NetworkCidr,
    NetworkEgressPolicy, NetworkIngressPolicy, NetworkPeer, NetworkRule, UiPolicy,
};
use std::collections::BTreeSet;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};

/// Variables the Windows process container refuses to start without.
const REQUIRED_ENV: &[&str] = &["SYSTEMROOT", "LOCALAPPDATA"];

/// Host facts the translation needs (supplied by the Windows module, or by
/// tests).
pub struct Host<'a> {
    /// Local volume roots readable by default (network shares excluded).
    pub read_roots: &'a [PathBuf],
    /// Every hard-link name of `path` (including `path`), or just `path`
    /// when the platform cannot enumerate them.
    pub hardlink_names: &'a dyn Fn(&Path) -> Vec<PathBuf>,
}

/// Build the native request. `env` is the command's environment as
/// `KEY=VALUE` entries (transport variables already removed).
pub fn build_request(
    launch: &MxcLaunch,
    env: Vec<String>,
    host: &Host<'_>,
) -> Result<ExecutionRequest> {
    ensure!(!launch.command.is_empty(), "sandbox command is empty");
    ensure!(
        launch.cwd.is_absolute(),
        "sandbox working directory must be absolute"
    );
    for required in REQUIRED_ENV {
        let present = env.iter().any(|entry| {
            entry
                .split_once('=')
                .is_some_and(|(key, value)| key.eq_ignore_ascii_case(required) && !value.is_empty())
        });
        if !present {
            bail!("the sandboxed environment is missing {required}");
        }
    }

    let writable: BTreeSet<PathBuf> = launch.writable_roots.iter().cloned().collect();
    let denied: BTreeSet<PathBuf> = launch
        .denied
        .iter()
        .flat_map(|path| {
            let mut names = (host.hardlink_names)(path);
            names.push(path.clone());
            names
        })
        .collect();
    let read_only: BTreeSet<PathBuf> = host
        .read_roots
        .iter()
        .chain(launch.read_only.iter())
        .filter(|path| !writable.contains(*path) && !denied.contains(*path))
        .cloned()
        .collect();
    let writable: BTreeSet<PathBuf> = writable
        .into_iter()
        .filter(|path| !denied.contains(path))
        .collect();

    let loopback = NetworkRule {
        to: vec![
            NetworkPeer {
                cidr: NetworkCidr {
                    address: Ipv4Addr::new(127, 0, 0, 0).into(),
                    prefix_length: 8,
                },
                except: Vec::new(),
            },
            NetworkPeer {
                cidr: NetworkCidr {
                    address: Ipv6Addr::LOCALHOST.into(),
                    prefix_length: 128,
                },
                except: Vec::new(),
            },
        ],
        ports: Vec::new(),
    };
    let egress = if launch.allow_network {
        NetworkEgressPolicy {
            default: NetworkAction::Allow,
            ..Default::default()
        }
    } else {
        NetworkEgressPolicy {
            default: NetworkAction::Deny,
            allow: vec![loopback],
            ..Default::default()
        }
    };

    Ok(ExecutionRequest {
        script_code: cmdline_from_argv_for_context(
            &launch.command,
            CommandLineContext::WindowsCreateProcess,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?,
        working_directory: unicode(&launch.cwd)?,
        env: Some(env),
        policy: ContainerPolicy {
            capabilities: vec!["registryRead".to_owned()],
            readwrite_paths: unicode_all(&writable)?,
            readonly_paths: unicode_all(&read_only)?,
            denied_paths: unicode_all(&denied)?,
            network_egress: Some(egress),
            network_ingress: Some(NetworkIngressPolicy {
                default: NetworkAction::Deny,
                host_loopback: NetworkAction::Allow,
            }),
            network_specified: true,
            network_mode_specified: true,
            // Shells need Win32k and desktop handles during startup; clipboard,
            // input injection, and system control stay restricted.
            ui: UiPolicy {
                disable: false,
                ..Default::default()
            },
            base_process_ui: BaseProcessUiConfig {
                isolation: "desktop".to_owned(),
                ..Default::default()
            },
            ..Default::default()
        },
        ..Default::default()
    })
}

/// How the host reports one drive letter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DriveState {
    /// A local volume that is mounted and readable.
    Ready,
    /// A network drive: never granted by default.
    Remote,
    /// A local letter with no usable volume behind it: an empty optical
    /// drive or card reader, a file system Windows cannot read, a locked
    /// volume, a dangling `subst`. The process security environment refuses
    /// to start when such a root is granted (`ERROR_INVALID_DRIVE`).
    Unavailable,
}

/// Default read roots for a launch.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct ReadRoots {
    /// Roots to grant read-only.
    pub granted: Vec<PathBuf>,
    /// Local roots left out because no usable volume is behind them; only
    /// reported in launch errors.
    pub skipped: Vec<PathBuf>,
}

/// Choose the default read roots: every ready local drive, plus the root
/// of `cwd` when it is not among them (a share, or a drive that is not
/// ready; the latter still fails the launch, which then names it).
pub fn select_read_roots(
    drives: impl IntoIterator<Item = (PathBuf, DriveState)>,
    cwd: &Path,
) -> ReadRoots {
    let mut roots = ReadRoots::default();
    for (root, state) in drives {
        match state {
            DriveState::Ready => roots.granted.push(root),
            DriveState::Unavailable => roots.skipped.push(root),
            DriveState::Remote => {}
        }
    }
    if let Some(cwd_root) = cwd.ancestors().last()
        && !roots.granted.iter().any(|root| root == cwd_root)
    {
        roots.skipped.retain(|root| root != cwd_root);
        roots.granted.push(cwd_root.to_path_buf());
    }
    roots
}

impl ReadRoots {
    /// One line for launch errors: which volumes were granted and skipped.
    pub fn describe(&self) -> String {
        let list = |paths: &[PathBuf]| {
            paths
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mut text = format!("volumes granted: {}", list(&self.granted));
        if !self.skipped.is_empty() {
            text.push_str(&format!(
                "; skipped as unavailable: {}",
                list(&self.skipped)
            ));
        }
        text
    }
}

fn unicode(path: &Path) -> Result<String> {
    path.to_str()
        .map(str::to_owned)
        .ok_or_else(|| anyhow::anyhow!("sandbox paths must be Unicode: {}", path.display()))
}

fn unicode_all(paths: &BTreeSet<PathBuf>) -> Result<Vec<String>> {
    paths.iter().map(|path| unicode(path)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launch(allow_network: bool) -> MxcLaunch {
        MxcLaunch {
            command: vec!["bash".into(), "--noprofile".into()],
            cwd: PathBuf::from("/work"),
            writable_roots: vec![PathBuf::from("/work"), PathBuf::from("/scratch")],
            read_only: vec![PathBuf::from("/work/.git/hooks")],
            denied: vec![PathBuf::from("/work/.env")],
            allow_network,
        }
    }

    fn env() -> Vec<String> {
        vec![
            "SYSTEMROOT=C:\\Windows".into(),
            "LOCALAPPDATA=C:\\Users\\me\\AppData\\Local".into(),
            "PATH=C:\\bin".into(),
        ]
    }

    fn build(launch: &MxcLaunch, aliases: &dyn Fn(&Path) -> Vec<PathBuf>) -> ExecutionRequest {
        let roots = vec![PathBuf::from("/")];
        build_request(
            launch,
            env(),
            &Host {
                read_roots: &roots,
                hardlink_names: aliases,
            },
        )
        .unwrap()
    }

    fn no_aliases(_: &Path) -> Vec<PathBuf> {
        Vec::new()
    }

    #[test]
    fn profile_matches_the_canonical_shape() {
        let request = build(&launch(false), &no_aliases);
        let policy = &request.policy;
        assert_eq!(policy.readwrite_paths, vec!["/scratch", "/work"]);
        assert_eq!(policy.readonly_paths, vec!["/", "/work/.git/hooks"]);
        assert_eq!(policy.denied_paths, vec!["/work/.env"]);
        assert_eq!(request.working_directory, "/work");
        assert_eq!(request.script_code, "bash --noprofile");
        assert_eq!(request.env.as_ref().unwrap().len(), 3);
    }

    #[test]
    fn network_is_loopback_only_unless_allowed() {
        let blocked = build(&launch(false), &no_aliases);
        let egress = blocked.policy.network_egress.as_ref().unwrap();
        assert_eq!(egress.default, NetworkAction::Deny);
        assert_eq!(egress.allow.len(), 1);
        assert_eq!(egress.allow[0].to.len(), 2);
        let ingress = blocked.policy.network_ingress.as_ref().unwrap();
        assert_eq!(ingress.default, NetworkAction::Deny);
        assert_eq!(ingress.host_loopback, NetworkAction::Allow);

        let open = build(&launch(true), &no_aliases);
        let egress = open.policy.network_egress.as_ref().unwrap();
        assert_eq!(egress.default, NetworkAction::Allow);
        assert!(egress.allow.is_empty());
    }

    #[test]
    fn hardlink_aliases_of_denied_files_are_denied_too() {
        let aliases = |path: &Path| -> Vec<PathBuf> {
            if path == Path::new("/work/.env") {
                vec![PathBuf::from("/work/notes.txt")]
            } else {
                Vec::new()
            }
        };
        let request = build(&launch(false), &aliases);
        assert_eq!(
            request.policy.denied_paths,
            vec!["/work/.env", "/work/notes.txt"]
        );
    }

    #[test]
    fn missing_startup_variables_fail_before_launch() {
        let roots = vec![PathBuf::from("/")];
        let error = build_request(
            &launch(false),
            vec!["PATH=C:\\bin".into()],
            &Host {
                read_roots: &roots,
                hardlink_names: &no_aliases,
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("SYSTEMROOT"), "{error}");
    }

    fn drives(entries: &[(&str, DriveState)]) -> Vec<(PathBuf, DriveState)> {
        entries
            .iter()
            .map(|(root, state)| (PathBuf::from(root), *state))
            .collect()
    }

    #[test]
    fn unavailable_and_network_drives_are_not_granted() {
        // Issue #7: an empty optical drive made every sandboxed launch fail.
        let roots = select_read_roots(
            drives(&[
                ("/c", DriveState::Ready),
                ("/f", DriveState::Unavailable),
                ("/n", DriveState::Remote),
                ("/z", DriveState::Ready),
            ]),
            Path::new("/c/work"),
        );
        // The cwd root (`/` off Windows) is always added.
        assert_eq!(
            roots.granted,
            vec![PathBuf::from("/c"), PathBuf::from("/z"), "/".into()]
        );
        assert_eq!(roots.skipped, vec![PathBuf::from("/f")]);
    }

    #[test]
    fn the_working_directory_root_is_granted_even_when_unavailable() {
        let roots = select_read_roots(
            drives(&[("/", DriveState::Unavailable), ("/z", DriveState::Ready)]),
            Path::new("/work"),
        );
        assert_eq!(roots.granted, vec![PathBuf::from("/z"), PathBuf::from("/")]);
        assert!(roots.skipped.is_empty());
    }

    #[test]
    fn the_working_directory_root_is_not_granted_twice() {
        let roots = select_read_roots(drives(&[("/", DriveState::Ready)]), Path::new("/work"));
        assert_eq!(roots.granted, vec![PathBuf::from("/")]);
    }

    #[test]
    fn the_description_names_granted_and_skipped_volumes() {
        let roots = ReadRoots {
            granted: vec!["C:\\".into(), "Z:\\".into()],
            skipped: vec!["F:\\".into()],
        };
        assert_eq!(
            roots.describe(),
            "volumes granted: C:\\, Z:\\; skipped as unavailable: F:\\"
        );
        let roots = ReadRoots {
            granted: vec!["C:\\".into()],
            skipped: Vec::new(),
        };
        assert_eq!(roots.describe(), "volumes granted: C:\\");
    }

    #[test]
    fn denied_paths_never_appear_as_grants() {
        let mut odd = launch(false);
        odd.denied.push(PathBuf::from("/scratch"));
        let request = build(&odd, &no_aliases);
        assert!(
            !request
                .policy
                .readwrite_paths
                .contains(&"/scratch".to_string())
        );
        assert!(
            request
                .policy
                .denied_paths
                .contains(&"/scratch".to_string())
        );
    }
}
