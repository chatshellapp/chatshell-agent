//! End-to-end smoke tests for the MXC helper on a PSEC-capable Windows host.
//!
//! Each test starts the real `chatshell-mxc-helper` binary with a launch
//! request built by `chatshell_agent_core::sandbox::mxc_launch` (the
//! canonical profile, exactly what the bash tool would send) and checks the
//! profile from the outside. The workload is one PowerShell script, so no
//! other shell is needed.
//!
//! Opt-in, and they need PSEC: on any other host each test fails instead of
//! skipping, so a green run means the sandbox really ran:
//!
//! ```text
//! cargo test -p chatshell-mxc --test windows_smoke -- --ignored --test-threads=1
//! ```

#![cfg(windows)]

use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::Duration;

use chatshell_agent_core::mxc_launch::{self, MxcLaunch};
use chatshell_agent_core::process_api::SpawnSpec;
use chatshell_agent_core::sandbox::{SandboxPolicy, mxc_launch};
use chatshell_mxc::MXC_HELPER_FLAG;

const HELPER: &str = env!("CARGO_BIN_EXE_chatshell-mxc-helper");
const POWERSHELL: &str = "powershell.exe";
/// PowerShell 7's standard install (the resolver's fallback after `PATH`).
const PWSH_INSTALL: &str = r"C:\Program Files\PowerShell\7\pwsh.exe";

/// The workload script ran and its operation succeeded.
const DONE: i32 = 0;
/// The workload script caught a refusal (an access denial or a failed
/// connection).
const REFUSED: i32 = 3;
/// The helper's own exit code when the sandbox could not start.
const NOT_SANDBOXED: i32 = 126;

/// Scripts the workload runs. Paths arrive in `SMOKE_*` variables.
const WRITE: &str =
    "try { [IO.File]::WriteAllText($env:SMOKE_TARGET, 'hi') } catch { exit 3 }; exit 0";
const READ: &str =
    "try { [void][IO.File]::ReadAllText($env:SMOKE_SOURCE) } catch { exit 3 }; exit 0";
const FETCH: &str = "try { [void](Invoke-WebRequest -UseBasicParsing -Uri 'https://example.com' -TimeoutSec 20) } catch { exit 3 }; exit 0";
const CONNECT: &str = "try { $client = [Net.Sockets.TcpClient]::new('127.0.0.1', [int]$env:SMOKE_PORT); $client.Close() } catch { exit 3 }; exit 0";
// The background process gets its own redirected handles, so it holds no
// handle of the helper's stdio and cannot keep the test's pipes open.
const SPAWN: &str = "$info = [Diagnostics.ProcessStartInfo]::new('cmd.exe', '/C ping -n 6000 127.0.0.1 > NUL'); \
                    $info.UseShellExecute = $false; $info.CreateNoWindow = $true; \
                    $info.RedirectStandardInput = $true; $info.RedirectStandardOutput = $true; \
                    $info.RedirectStandardError = $true; \
                    $child = [Diagnostics.Process]::Start($info); \
                    [IO.File]::WriteAllText($env:SMOKE_TARGET, [string]$child.Id); exit 0";

/// A workspace (the only writable root), an outside directory and a home
/// directory, all temporary and spelled in long form (what the sandbox
/// sees). The home holds a protected `.bash_history`; the workspace holds
/// the workload script, a project `.env` (readable: dev servers load it),
/// `alias.txt` as a hard link to the protected history, and a `.git/hooks`
/// directory, so the launch snapshot covers them.
struct Fixture {
    workspace: tempfile::TempDir,
    outside: tempfile::TempDir,
    home: tempfile::TempDir,
}

impl Fixture {
    fn new(script: &str) -> Self {
        let fixture = Self {
            workspace: tempfile::tempdir().unwrap(),
            outside: tempfile::tempdir().unwrap(),
            home: tempfile::tempdir().unwrap(),
        };
        let root = fixture.workspace();
        let history = fixture.home().join(".bash_history");
        std::fs::write(&history, "export TOKEN=1").unwrap();
        std::fs::write(root.join("smoke.ps1"), script).unwrap();
        std::fs::write(root.join(".env"), "PORT=1").unwrap();
        std::fs::hard_link(&history, root.join("alias.txt")).unwrap();
        std::fs::create_dir_all(root.join(".git").join("hooks")).unwrap();
        std::fs::write(fixture.outside().join("note.txt"), "outside").unwrap();
        fixture
    }

    fn workspace(&self) -> PathBuf {
        long_form(self.workspace.path())
    }

    fn outside(&self) -> PathBuf {
        long_form(self.outside.path())
    }

    fn home(&self) -> PathBuf {
        long_form(self.home.path())
    }

    /// The canonical profile for the workspace.
    fn policy(&self, allow_network: bool) -> SandboxPolicy {
        SandboxPolicy {
            writable_roots: vec![self.workspace()],
            allow_network,
            home: Some(self.home()),
            private_dirs: Vec::new(),
            private_exceptions: Vec::new(),
            temp_scratch: None,
        }
    }

    /// The PowerShell workload, running the fixture's script.
    fn workload(&self) -> SpawnSpec {
        let root = self.workspace();
        let mut spec = SpawnSpec::new(POWERSHELL, &root);
        spec.args = vec![
            "-NoProfile".into(),
            "-NonInteractive".into(),
            "-ExecutionPolicy".into(),
            "Bypass".into(),
            "-File".into(),
            root.join("smoke.ps1").display().to_string(),
        ];
        spec
    }

    /// The launch request for the workload under the canonical profile.
    fn launch(&self, allow_network: bool) -> MxcLaunch {
        self.launch_with(allow_network, |_| {})
    }

    /// [`Self::launch`] under a profile changed by `edit`.
    fn launch_with(&self, allow_network: bool, edit: impl FnOnce(&mut SandboxPolicy)) -> MxcLaunch {
        let mut policy = self.policy(allow_network);
        edit(&mut policy);
        mxc_launch(&policy, &self.workload()).unwrap()
    }
}

/// The resolved, non-verbatim spelling of `path`, as the sandbox builder
/// passes its roots.
fn long_form(path: &Path) -> PathBuf {
    let resolved = path.canonicalize().unwrap();
    match resolved
        .to_str()
        .and_then(|text| text.strip_prefix(r"\\?\"))
    {
        Some(plain) => PathBuf::from(plain),
        None => resolved,
    }
}

/// PowerShell 7, when installed (`PATH`, then the standard location),
/// skipping a Microsoft Store build.
///
/// Windows refuses to start a packaged app in a PSEC from a process inside a
/// job that allows no silent breakaway, and `cargo test` runs every test in
/// such a job. The app gives the helper a job that allows it, so a Store
/// PowerShell is checked there, not here.
fn pwsh() -> Option<PathBuf> {
    let packaged = |path: &Path| {
        path.components().any(|part| {
            part.as_os_str()
                .to_str()
                .is_some_and(|name| name.eq_ignore_ascii_case("WindowsApps"))
        })
    };
    std::env::var_os("PATH")
        .into_iter()
        .flat_map(|paths| std::env::split_paths(&paths).collect::<Vec<_>>())
        .map(|dir| dir.join("pwsh.exe"))
        .chain([PathBuf::from(PWSH_INSTALL)])
        .filter(|path| path.is_file())
        .find(|path| {
            let skip = packaged(path);
            if skip {
                eprintln!("skipping {} (Store build; see `pwsh`)", path.display());
            }
            !skip
        })
}

/// The bash tool's launch of `script` on Windows (ADR 11): `program` with
/// `-EncodedCommand` (UTF-16LE, base64), as the one-shot driver starts it.
fn encoded_workload(program: &Path, root: &Path, script: &str) -> SpawnSpec {
    use base64::Engine as _;
    let utf16: Vec<u8> = script.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let mut spec = SpawnSpec::new(program.display().to_string(), root);
    spec.args = [
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-EncodedCommand",
    ]
    .map(String::from)
    .into();
    spec.args
        .push(base64::engine::general_purpose::STANDARD.encode(utf16));
    spec
}

/// Git Bash, the shell the bash tool launches on Windows.
fn git_bash() -> Option<PathBuf> {
    const KNOWN: &[&str] = &[
        r"C:\Program Files\Git\bin\bash.exe",
        r"C:\Program Files (x86)\Git\bin\bash.exe",
    ];
    let known = KNOWN.iter().map(PathBuf::from).find(|path| path.is_file());
    known.or_else(|| {
        std::env::var_os("PATH").and_then(|paths| {
            std::env::split_paths(&paths)
                .map(|dir| dir.join("bash.exe"))
                .find(|path| path.is_file())
        })
    })
}

/// Run `launch` through the helper. `extra_env` reaches the workload;
/// `without` names variables removed from the inherited environment first.
fn run(launch: &MxcLaunch, extra_env: &[(&str, String)], without: &[&str]) -> Output {
    let mut env: Vec<(String, String)> = std::env::vars()
        .filter(|(key, _)| !without.iter().any(|name| key.eq_ignore_ascii_case(name)))
        .collect();
    env.extend(
        extra_env
            .iter()
            .map(|(key, value)| (key.to_string(), value.clone())),
    );
    mxc_launch::encode(launch, &mut env).unwrap();
    Command::new(HELPER)
        .arg(MXC_HELPER_FLAG)
        .env_clear()
        .envs(env)
        .output()
        .expect("the helper binary must start")
}

fn code(output: &Output) -> i32 {
    output.status.code().unwrap_or(-1)
}

fn report(output: &Output) -> String {
    format!(
        "exit {}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        code(output),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// Fail, naming the Windows build, when this host cannot create a PSEC.
fn require_psec() {
    assert!(
        chatshell_mxc::is_available(),
        "this host cannot create a process security environment: {}",
        windows_version()
    );
}

fn windows_version() -> String {
    match Command::new("cmd.exe").args(["/C", "ver"]).output() {
        Ok(output) => String::from_utf8_lossy(&output.stdout).trim().to_string(),
        Err(error) => error.to_string(),
    }
}

/// Whether `tasklist` lists a process with this PID.
fn process_alive(pid: &str) -> bool {
    let output = Command::new("tasklist.exe")
        .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
        .output()
        .expect("tasklist must start");
    let listed = format!("\"{pid}\"");
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .any(|line| line.split(',').nth(1) == Some(listed.as_str()))
}

#[test]
#[ignore = "needs a PSEC-capable Windows host; run with --ignored"]
fn writes_inside_the_writable_root_succeed() {
    require_psec();
    let fixture = Fixture::new(WRITE);
    let target = fixture.workspace().join("ok.txt");
    let output = run(
        &fixture.launch(false),
        &[("SMOKE_TARGET", target.display().to_string())],
        &[],
    );
    assert_eq!(code(&output), DONE, "{}", report(&output));
    assert_eq!(std::fs::read_to_string(&target).unwrap(), "hi");
}

#[test]
#[ignore = "needs a PSEC-capable Windows host; run with --ignored"]
fn writes_outside_the_writable_roots_fail() {
    require_psec();
    let fixture = Fixture::new(WRITE);
    let target = fixture.outside().join("leak.txt");
    let output = run(
        &fixture.launch(false),
        &[("SMOKE_TARGET", target.display().to_string())],
        &[],
    );
    assert_eq!(code(&output), REFUSED, "{}", report(&output));
    assert!(
        !target.exists(),
        "the write landed outside the writable roots"
    );
}

#[test]
#[ignore = "needs a PSEC-capable Windows host; run with --ignored"]
fn reads_outside_the_writable_roots_stay_open() {
    require_psec();
    let fixture = Fixture::new(READ);
    let source = fixture.outside().join("note.txt");
    let output = run(
        &fixture.launch(false),
        &[("SMOKE_SOURCE", source.display().to_string())],
        &[],
    );
    assert_eq!(code(&output), DONE, "{}", report(&output));
}

#[test]
#[ignore = "needs a PSEC-capable Windows host; run with --ignored"]
fn git_hooks_stay_read_only() {
    require_psec();
    let fixture = Fixture::new(WRITE);
    let target = fixture
        .workspace()
        .join(".git")
        .join("hooks")
        .join("pre-commit");
    let output = run(
        &fixture.launch(false),
        &[("SMOKE_TARGET", target.display().to_string())],
        &[],
    );
    assert_eq!(code(&output), REFUSED, "{}", report(&output));
    assert!(!target.exists(), "a hook was planted in the repository");
}

#[test]
#[ignore = "needs a PSEC-capable Windows host; run with --ignored"]
fn protected_files_are_unreadable_even_through_hard_links() {
    require_psec();
    let fixture = Fixture::new(READ);
    std::fs::write(fixture.workspace().join(".env.example"), "EXAMPLE=1\n").unwrap();
    let history = fixture.home().join(".bash_history");
    for (source, expected) in [
        // Project `.env` files are not on the jail's protected list.
        (fixture.workspace().join(".env.example"), DONE),
        (fixture.workspace().join(".env"), DONE),
        (history, REFUSED),
        (fixture.workspace().join("alias.txt"), REFUSED),
    ] {
        let name = source.display().to_string();
        let output = run(
            &fixture.launch(false),
            &[("SMOKE_SOURCE", source.display().to_string())],
            &[],
        );
        assert_eq!(code(&output), expected, "{name}: {}", report(&output));
    }
}

#[test]
#[ignore = "needs a PSEC-capable Windows host; run with --ignored"]
fn public_network_is_blocked_unless_allowed() {
    require_psec();
    let blocked = Fixture::new(FETCH);
    let output = run(&blocked.launch(false), &[], &[]);
    assert_eq!(code(&output), REFUSED, "{}", report(&output));

    // The second half needs internet access from the host.
    let allowed = Fixture::new(FETCH);
    let output = run(&allowed.launch(true), &[], &[]);
    assert_eq!(code(&output), DONE, "{}", report(&output));
}

#[test]
#[ignore = "needs a PSEC-capable Windows host; run with --ignored"]
fn loopback_stays_reachable_without_network_access() {
    require_psec();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    let fixture = Fixture::new(CONNECT);
    let output = run(&fixture.launch(false), &[("SMOKE_PORT", port)], &[]);
    assert_eq!(code(&output), DONE, "{}", report(&output));
}

#[test]
#[ignore = "needs a PSEC-capable Windows host; run with --ignored"]
fn background_processes_die_with_the_sandbox() {
    require_psec();
    let fixture = Fixture::new(SPAWN);
    let target = fixture.workspace().join("pid.txt");
    let output = run(
        &fixture.launch(false),
        &[("SMOKE_TARGET", target.display().to_string())],
        &[],
    );
    assert_eq!(code(&output), DONE, "{}", report(&output));
    let pid = std::fs::read_to_string(&target).unwrap();
    let mut alive = process_alive(&pid);
    let mut waits = 0;
    while alive && waits < 50 {
        std::thread::sleep(Duration::from_millis(200));
        alive = process_alive(&pid);
        waits += 1;
    }
    if alive {
        let _ = Command::new("taskkill.exe")
            .args(["/PID", &pid, "/T", "/F"])
            .output();
    }
    assert!(!alive, "process {pid} outlived the sandbox");
}

#[test]
#[ignore = "needs a PSEC-capable Windows host; run with --ignored"]
fn a_refused_launch_never_runs_the_command_bare() {
    let fixture = Fixture::new("[IO.File]::WriteAllText($env:SMOKE_TARGET, 'hi'); exit 0");
    let target = fixture.workspace().join("bare.txt");
    // Without a startup variable the policy translation refuses the launch.
    let output = run(
        &fixture.launch(false),
        &[("SMOKE_TARGET", target.display().to_string())],
        &["SYSTEMROOT"],
    );
    assert_eq!(code(&output), NOT_SANDBOXED, "{}", report(&output));
    assert!(!target.exists(), "the command ran without its sandbox");
}

#[test]
#[ignore = "needs a PSEC-capable Windows host; run with --ignored"]
fn home_credentials_and_private_directories_are_denied() {
    require_psec();
    let home_dir = tempfile::tempdir().unwrap();
    let private_dir = tempfile::tempdir().unwrap();
    let home = long_form(home_dir.path());
    let private = long_form(private_dir.path());
    std::fs::create_dir_all(home.join(".ssh")).unwrap();
    std::fs::write(home.join(".ssh").join("id_ed25519"), "KEY").unwrap();
    std::fs::write(home.join(".ssh").join("config"), "Host *").unwrap();
    std::fs::write(home.join(".bashrc"), "export TOKEN=1\n").unwrap();
    std::fs::write(home.join(".bash_history"), "export TOKEN=1\n").unwrap();
    std::fs::write(home.join("notes.txt"), "notes").unwrap();
    std::fs::write(private.join("secret.txt"), "SECRET").unwrap();
    std::fs::create_dir_all(private.join("shared")).unwrap();
    std::fs::write(private.join("shared").join("note.txt"), "shared").unwrap();

    let fixture = Fixture::new(READ);
    let profile = |policy: &mut SandboxPolicy| {
        policy.home = Some(home.clone());
        policy.private_dirs = vec![private.clone()];
        policy.private_exceptions = vec![private.join("shared")];
    };
    for (source, expected) in [
        (home.join(".ssh").join("id_ed25519"), REFUSED),
        // Programs read their SSH config and the shell's startup files;
        // only private keys and history stay closed.
        (home.join(".ssh").join("config"), DONE),
        (home.join(".bashrc"), DONE),
        (home.join(".bash_history"), REFUSED),
        (home.join("notes.txt"), DONE),
        (private.join("secret.txt"), REFUSED),
        (private.join("shared").join("note.txt"), DONE),
    ] {
        let launch = fixture.launch_with(false, |policy| profile(policy));
        let output = run(
            &launch,
            &[("SMOKE_SOURCE", source.display().to_string())],
            &[],
        );
        assert_eq!(
            code(&output),
            expected,
            "{}: {}",
            source.display(),
            report(&output)
        );
    }
}

#[test]
#[ignore = "needs a PSEC-capable Windows host; run with --ignored"]
fn encoded_commands_hold_the_profile_in_both_editions() {
    require_psec();
    // Windows PowerShell 5.1 always; PowerShell 7 when installed (PS-4).
    let mut programs = vec![PathBuf::from(POWERSHELL)];
    programs.extend(pwsh());
    for program in programs {
        let fixture = Fixture::new("");
        let inside = fixture.workspace().join("ok.txt");
        let outside = fixture.outside().join("escaped.txt");
        for (target, expected) in [(&inside, DONE), (&outside, REFUSED)] {
            let spec = encoded_workload(&program, &fixture.workspace(), WRITE);
            let launch = mxc_launch(&fixture.policy(false), &spec).unwrap();
            let output = run(
                &launch,
                &[("SMOKE_TARGET", target.display().to_string())],
                &[],
            );
            assert_eq!(
                code(&output),
                expected,
                "{} -> {}\n{}",
                program.display(),
                target.display(),
                report(&output)
            );
        }
        assert_eq!(std::fs::read_to_string(&inside).unwrap(), "hi");
        assert!(!outside.exists());
    }
}

#[test]
#[ignore = "needs a PSEC-capable Windows host with Git for Windows; run with --ignored"]
fn a_git_bash_failure_carries_the_startup_signature() {
    require_psec();
    // PS-7: the MSYS2 runtime's failure is recognizable, so the bash tool
    // routes it to the startup escalation card.
    let bash = git_bash().expect("Git for Windows (bash.exe) was not found");
    let fixture = Fixture::new("");
    let mut spec = SpawnSpec::new(bash.display().to_string(), fixture.workspace());
    spec.args = ["--noprofile", "-c", "echo hi"].map(String::from).into();
    let launch = mxc_launch(&fixture.policy(false), &spec).unwrap();
    let output = run(&launch, &[], &[]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let detected = chatshell_agent_core::tools::bash_sandbox::detect_startup_failure(
        output.status.code(),
        &text,
    );
    assert!(
        detected
            .is_some_and(|(kind, _)| kind
                == chatshell_agent_core::tools::bash_sandbox::EscalationKind::Startup),
        "{}",
        report(&output)
    );
}

#[test]
#[ignore = "blocked upstream on stock Git for Windows (MSYS2 cannot initialize in a PSEC, microsoft/mxc#1061); run with --ignored"]
fn git_bash_runs_inside_the_sandbox() {
    require_psec();
    let bash = git_bash().expect("Git for Windows (bash.exe) was not found");
    let fixture = Fixture::new("");
    let mut spec = SpawnSpec::new(bash.display().to_string(), fixture.workspace());
    // Exit 4: the write inside the root failed. Exit 0: the protected
    // history was readable through its hard link.
    spec.args = [
        "--noprofile",
        "-c",
        "echo hi > ok.txt || exit 4; cat ./alias.txt 2>/dev/null && exit 0; exit 3",
    ]
    .map(String::from)
    .into();
    let launch = mxc_launch(&fixture.policy(false), &spec).unwrap();
    let output = run(&launch, &[], &[]);
    assert_eq!(code(&output), REFUSED, "{}", report(&output));
    assert_eq!(
        std::fs::read_to_string(fixture.workspace().join("ok.txt")).unwrap(),
        "hi\n"
    );
}

#[test]
#[ignore = "exploratory: set CHATSHELL_SMOKE_BUSYBOX to a busybox.exe; run with --ignored"]
fn busybox_runs_inside_the_sandbox() {
    require_psec();
    let busybox = std::env::var_os("CHATSHELL_SMOKE_BUSYBOX")
        .map(PathBuf::from)
        .filter(|path| path.is_file())
        .expect(
            "set CHATSHELL_SMOKE_BUSYBOX to a busybox.exe (MinGit's busybox variant ships one)",
        );
    let fixture = Fixture::new("");
    let mut spec = SpawnSpec::new(busybox.display().to_string(), fixture.workspace());
    // 4: the write inside the root failed. 5: a subshell failed. 6: a
    // pipeline failed. 0: the protected history was readable through its
    // hard link.
    spec.args = [
        "sh",
        "-c",
        "echo hi > ok.txt || exit 4; cat ./alias.txt 2>/dev/null && exit 0; \
         (echo sub) > sub.txt 2>/dev/null || exit 5; \
         echo pipe | tr a-z A-Z > pipe.txt 2>/dev/null || exit 6; exit 3",
    ]
    .map(String::from)
    .into();
    let launch = mxc_launch(&fixture.policy(false), &spec).unwrap();
    let output = run(&launch, &[], &[]);
    assert_eq!(code(&output), REFUSED, "{}", report(&output));
    for (name, expected) in [("ok.txt", "hi"), ("sub.txt", "sub"), ("pipe.txt", "PIPE")] {
        let found = std::fs::read_to_string(fixture.workspace().join(name))
            .unwrap_or_default()
            .trim()
            .to_string();
        assert_eq!(found, expected, "{name}");
    }
}
