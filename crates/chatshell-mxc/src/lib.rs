//! Windows MXC sandbox backend for the bash tool (requirements Phase 4).
//!
//! The bash session is launched as `<helper> --__chatshell-mxc` with a
//! [`MxcLaunch`] request in launcher-only environment variables (built by
//! `chatshell_agent_core::sandbox`). [`run_helper`] decodes it, translates
//! it into a native MXC request ([`policy::build_request`]), and runs the
//! command inside a process security environment (PSEC) with the helper's
//! own stdio, so the bash stdin/stdout protocol passes straight through.
//!
//! Only PSEC (`BaseContainerRunner`) is used: never MXC's AppContainer
//! dispatcher, ACL edits (native PSEC never mutates host ACLs), sandbox
//! users, or elevation. [`is_available`] is a runtime create/close probe,
//! not a build number check.

pub mod policy;
#[cfg(windows)]
mod windows;

pub use chatshell_agent_core::mxc_launch::{MXC_HELPER_FLAG, MxcLaunch};

/// Whether this machine can run the sandbox: PSEC can be created and can
/// enforce deny paths (the read-blocklist depends on them). Cached once per
/// process. Always false off Windows.
pub fn is_available() -> bool {
    #[cfg(windows)]
    {
        windows::is_available()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Entry point for `<exe> --__chatshell-mxc`: run the encoded request and
/// exit with the sandboxed command's exit code. Never returns.
pub fn run_helper() -> ! {
    #[cfg(windows)]
    {
        match windows::run() {
            Ok(code) => std::process::exit(code),
            Err(error) => {
                // Never print the request: it carries environment values.
                eprintln!("ChatShell sandbox could not start: {error:#}");
                std::process::exit(126);
            }
        }
    }
    #[cfg(not(windows))]
    {
        eprintln!("The ChatShell MXC sandbox requires Windows");
        std::process::exit(126);
    }
}

/// True when the process was started as the MXC helper.
pub fn is_helper_invocation() -> bool {
    std::env::args_os()
        .nth(1)
        .is_some_and(|arg| arg == MXC_HELPER_FLAG)
}
