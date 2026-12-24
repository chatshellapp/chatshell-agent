//! Windows-only parts: the PSEC availability probe, host facts for the
//! policy translation (local volumes, hard-link names), and the helper's
//! launch through `BaseContainerRunner`.
//!
//! The probe shape follows codex's `mxc-sandbox` crate (Apache-2.0): create
//! and close an empty PSEC without launching anything, instead of trusting
//! an OS build number or the SDK's broad `platform_support()` (which also
//! reports the AppContainer backends this crate never uses).

use std::collections::HashMap;
use std::ffi::OsString;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use flatbuffers::FlatBufferBuilder;
use mxc_sdk::mxc_common::logger::{Logger, Mode};
use mxc_sdk::mxc_common::models::ContainerPolicy;
use mxc_sdk::mxc_common::sandbox_process::{SandboxBackend as _, StdioMode};
use mxc_sdk::mxc_common::ui_policy::resolve_ui_restrictions;
use mxc_sdk::process_container_common::base_container_runner::BaseContainerRunner;
use mxc_sdk::process_container_common::job_object::to_job_object_uilimit_mask;
use mxc_sdk::process_container_common::{
    PROCESS_SECURITY_ENVIRONMENT_FLAG_NONE, ProcessSecurityEnvironmentApi,
    SecurityEnvironmentStartupInfo,
};
use mxc_sdk::process_security_environment_spec::process_security_environment_layout::{
    EndpointPolicyT, FilterAction, NetworkPolicyT, ProcessSecurityEnvironmentT, SchemaVersionT,
    finish_process_security_environment_buffer,
};
use windows_sys::Win32::Foundation::{GetLastError, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::{
    FindClose, FindFirstFileNameW, FindNextFileNameW, GetDriveTypeW, GetLogicalDrives,
    GetVolumeInformationW,
};
use windows_sys::Win32::System::Diagnostics::Debug::{SEM_FAILCRITICALERRORS, SetThreadErrorMode};
use windows_sys::Win32::System::WindowsProgramming::{DRIVE_NO_ROOT_DIR, DRIVE_REMOTE};

use crate::policy::{DriveState, Host, ReadRoots, build_request, select_read_roots};

pub(crate) fn is_available() -> bool {
    static USABLE: OnceLock<bool> = OnceLock::new();
    *USABLE.get_or_init(|| psec_probe() && BaseContainerRunner::supports_native_denied_paths())
}

/// Create and close an empty PSEC (no grants, egress denied, no process).
fn psec_probe() -> bool {
    let policy = ContainerPolicy::default();
    let mut egress = EndpointPolicyT::default();
    egress.default_action = FilterAction::deny;
    let mut network = NetworkPolicyT::default();
    network.egress = Some(Box::new(egress));
    let mut spec = ProcessSecurityEnvironmentT::default();
    spec.version = SchemaVersionT { major: 1, minor: 0 };
    spec.disallow_win32k_system_calls = policy.ui.disable;
    spec.ui_restrictions = u64::from(to_job_object_uilimit_mask(&resolve_ui_restrictions(
        &policy.ui,
        &policy.base_process_ui,
    )));
    spec.network_policy = Some(Box::new(network));
    let mut builder = FlatBufferBuilder::with_capacity(1024);
    let spec = spec.pack(&mut builder);
    finish_process_security_environment_buffer(&mut builder, spec);
    ProcessSecurityEnvironmentApi::load()
        .and_then(|api| {
            api.create(
                builder.finished_data(),
                PROCESS_SECURITY_ENVIRONMENT_FLAG_NONE,
            )
        })
        .and_then(|environment| {
            let startup =
                SecurityEnvironmentStartupInfo::new(Default::default(), environment.raw(), &[]);
            environment.close();
            startup.map(drop)
        })
        .is_ok()
}

/// Helper body: decode the request from the environment, build the native
/// policy, run the command with inherited stdio, and return its exit code.
pub(crate) fn run() -> Result<i32> {
    ensure!(
        is_available(),
        "the Windows process security environment is unavailable"
    );
    let mut env = std::env::vars_os()
        .map(|(key, value)| {
            let key = key
                .into_string()
                .map_err(|_| anyhow::anyhow!("environment variable names must be Unicode"))?;
            let value = value
                .into_string()
                .map_err(|_| anyhow::anyhow!("environment variable values must be Unicode"))?;
            Ok((key, value))
        })
        .collect::<Result<HashMap<_, _>>>()?;
    let launch = chatshell_agent_core::mxc_launch::decode(&mut env)
        .map_err(|_| anyhow::anyhow!("invalid sandbox launch request"))?;
    let read_roots = local_read_roots(&launch.cwd)?;
    let request = build_request(
        &launch,
        env.into_iter()
            .map(|(key, value)| format!("{key}={value}"))
            .collect(),
        &Host {
            read_roots: &read_roots.granted,
            hardlink_names: &hardlink_names,
        },
    )?;
    let mut logger = Logger::new(Mode::Buffer);
    // The SDK's diagnostic buffer may contain command or environment data;
    // only the launch error is surfaced. `extended_error` carries the raw
    // Win32 result, which MXC's diagnostic label can replace (it calls every
    // failed launch under `WindowsApps` a packaged-app refusal).
    let mut child = BaseContainerRunner::new()
        .spawn(&request, &mut logger, StdioMode::Inherit)
        .map_err(|error| {
            let detail = if error.extended_error.is_empty() {
                String::new()
            } else {
                format!(" [{}]", error.extended_error)
            };
            anyhow::anyhow!(
                "{}{detail} ({})",
                error.error_message,
                read_roots.describe()
            )
        })?;
    child.wait().context("waiting for the sandboxed command")
}

/// Default read roots: every local drive letter with a usable volume,
/// plus the root of `cwd` (see [`select_read_roots`]).
fn local_read_roots(cwd: &Path) -> Result<ReadRoots> {
    let mask = unsafe { GetLogicalDrives() };
    ensure!(
        mask != 0,
        "cannot enumerate volumes: {}",
        std::io::Error::last_os_error()
    );
    let drives = (0..26u8)
        .filter(|index| mask & (1 << index) != 0)
        .map(|index| {
            let root = PathBuf::from(format!("{}:\\", (b'A' + index) as char));
            let state = drive_state(&root);
            (root, state)
        });
    Ok(select_read_roots(drives, cwd))
}

/// Classify one drive root. Network drives are never probed (a dead share
/// can stall); a local one counts only if its volume answers, which an empty
/// optical drive or card reader (`ERROR_NOT_READY`) or a file system
/// Windows cannot read (`ERROR_UNRECOGNIZED_VOLUME`) does not.
fn drive_state(root: &Path) -> DriveState {
    let wide: Vec<u16> = root.as_os_str().encode_wide().chain([0]).collect();
    match unsafe { GetDriveTypeW(wide.as_ptr()) } {
        DRIVE_REMOTE => DriveState::Remote,
        DRIVE_NO_ROOT_DIR => DriveState::Unavailable,
        _ => {
            // No "insert a disk" dialog from legacy drivers while probing.
            let mut previous = 0;
            unsafe { SetThreadErrorMode(SEM_FAILCRITICALERRORS, &mut previous) };
            let ready = unsafe {
                GetVolumeInformationW(
                    wide.as_ptr(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                )
            } != 0;
            unsafe { SetThreadErrorMode(previous, std::ptr::null_mut()) };
            if ready {
                DriveState::Ready
            } else {
                DriveState::Unavailable
            }
        }
    }
}

/// Every hard-link name of `path` (requirements FR-25): MXC grants are
/// per name, so an allowed alias could otherwise read a denied file.
/// Directories and files that cannot be queried yield no extra names.
fn hardlink_names(path: &Path) -> Vec<PathBuf> {
    let Some(volume) = path.ancestors().last() else {
        return Vec::new();
    };
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut buffer = vec![0u16; 32_768];
    let mut names = Vec::new();
    let mut length = buffer.len() as u32;
    let handle: HANDLE =
        unsafe { FindFirstFileNameW(wide.as_ptr(), 0, &mut length, buffer.as_mut_ptr()) };
    if handle == INVALID_HANDLE_VALUE {
        let _ = unsafe { GetLastError() };
        return names;
    }
    loop {
        // Names are volume-relative (`\dir\file`) and NUL-terminated.
        let end = buffer
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(length as usize);
        let relative = OsString::from_wide(&buffer[..end]);
        let relative = relative.to_string_lossy();
        names.push(volume.join(relative.trim_start_matches('\\')));
        length = buffer.len() as u32;
        if unsafe { FindNextFileNameW(handle, &mut length, buffer.as_mut_ptr()) } == 0 {
            break;
        }
    }
    unsafe { FindClose(handle) };
    names
}
