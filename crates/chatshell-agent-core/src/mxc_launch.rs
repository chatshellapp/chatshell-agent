//! Launch request for the Windows MXC sandbox helper.
//!
//! The bash session is started as `<helper exe> --__chatshell-mxc`; the
//! helper (Windows only, `chatshell-mxc` crate) reads this request, builds
//! the native PSEC policy, and runs the real command inside it with the
//! helper's own stdio, so the persistent stdin/stdout protocol is unchanged.
//!
//! The request travels in launcher-only environment variables (chunked so
//! the Windows command line stays free for the workload); the helper removes
//! them before starting the sandboxed process. Everything here is portable
//! so translation and transport are unit-tested on every platform.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

/// First argument that turns the app executable into the MXC helper.
pub const MXC_HELPER_FLAG: &str = "--__chatshell-mxc";

const CHUNK_COUNT_KEY: &str = "CHATSHELL_MXC_REQUEST_CHUNKS";
const CHUNK_KEY_PREFIX: &str = "CHATSHELL_MXC_REQUEST_";

/// Maximum serialized request size.
pub const MAX_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
/// Maximum size of one environment chunk (well under Windows' 32,767
/// character limit per variable).
pub const MAX_CHUNK_BYTES: usize = 16 * 1024;

/// What the sandboxed command may do, in concrete paths: the platform
/// translation of [`crate::sandbox::SandboxPolicy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MxcLaunch {
    /// Program and arguments to run inside the sandbox.
    pub command: Vec<String>,
    /// Working directory of the sandboxed process.
    pub cwd: PathBuf,
    /// Directories the command may write (recursively).
    pub writable_roots: Vec<PathBuf>,
    /// Paths inside writable roots (or elsewhere) that stay read-only.
    pub read_only: Vec<PathBuf>,
    /// Existing files and directories the command may not read. Pattern
    /// rules are expanded to concrete paths before launch (snapshot).
    pub denied: Vec<PathBuf>,
    /// Allow non-loopback network access.
    pub allow_network: bool,
}

/// Why a launch request cannot be transported.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TransportError {
    #[error("MXC launch request is {0} bytes, over the {MAX_PAYLOAD_BYTES}-byte limit")]
    TooLarge(usize),
    #[error("MXC launch request is missing or incomplete")]
    Missing,
    #[error("MXC launch request is malformed: {0}")]
    Malformed(String),
}

/// Add `launch` to `env` as launcher-only chunk variables. Any stale
/// chunks already in `env` are replaced.
pub fn encode(launch: &MxcLaunch, env: &mut Vec<(String, String)>) -> Result<(), TransportError> {
    let payload =
        serde_json::to_string(launch).map_err(|e| TransportError::Malformed(e.to_string()))?;
    if payload.len() > MAX_PAYLOAD_BYTES {
        return Err(TransportError::TooLarge(payload.len()));
    }
    env.retain(|(key, _)| !is_transport_key(key));
    let mut chunks = 0usize;
    let mut rest = payload.as_str();
    while !rest.is_empty() {
        let mut end = rest.len().min(MAX_CHUNK_BYTES);
        while !rest.is_char_boundary(end) {
            end -= 1;
        }
        env.push((
            format!("{CHUNK_KEY_PREFIX}{chunks}"),
            rest[..end].to_string(),
        ));
        rest = &rest[end..];
        chunks += 1;
    }
    env.push((CHUNK_COUNT_KEY.to_string(), chunks.to_string()));
    Ok(())
}

/// Read the request from `env` and remove every transport variable, so
/// the remainder is exactly the environment for the sandboxed command.
pub fn decode(env: &mut HashMap<String, String>) -> Result<MxcLaunch, TransportError> {
    let count = take(env, CHUNK_COUNT_KEY)
        .and_then(|value| value.parse::<usize>().ok())
        .ok_or(TransportError::Missing)?;
    let mut payload = String::new();
    for index in 0..count {
        let chunk =
            take(env, &format!("{CHUNK_KEY_PREFIX}{index}")).ok_or(TransportError::Missing)?;
        payload.push_str(&chunk);
        if payload.len() > MAX_PAYLOAD_BYTES {
            return Err(TransportError::TooLarge(payload.len()));
        }
    }
    env.retain(|key, _| !is_transport_key(key));
    serde_json::from_str(&payload).map_err(|e| TransportError::Malformed(e.to_string()))
}

fn is_transport_key(key: &str) -> bool {
    key.to_ascii_uppercase().starts_with(CHUNK_KEY_PREFIX)
}

/// Remove `key` (case-insensitively, as Windows treats names).
fn take(env: &mut HashMap<String, String>, key: &str) -> Option<String> {
    let found = env.keys().find(|k| k.eq_ignore_ascii_case(key))?.clone();
    env.remove(&found)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launch() -> MxcLaunch {
        MxcLaunch {
            command: vec!["bash".into()],
            cwd: PathBuf::from(r"C:\work"),
            writable_roots: vec![PathBuf::from(r"C:\work"), PathBuf::from(r"C:\scratch")],
            read_only: vec![PathBuf::from(r"C:\work\.git\hooks")],
            denied: vec![PathBuf::from(r"C:\work\.env")],
            allow_network: false,
        }
    }

    #[test]
    fn round_trips_and_scrubs_transport_variables() {
        let mut env = vec![("PATH".to_string(), r"C:\bin".to_string())];
        encode(&launch(), &mut env).unwrap();
        let mut map: HashMap<String, String> = env.into_iter().collect();
        assert_eq!(decode(&mut map).unwrap(), launch());
        assert_eq!(map.len(), 1, "only the command's own env remains: {map:?}");
        assert_eq!(map["PATH"], r"C:\bin");
    }

    #[test]
    fn large_requests_are_chunked() {
        let mut big = launch();
        big.denied = (0..2000)
            .map(|i| PathBuf::from(format!(r"C:\work\pkg{i}\.env")))
            .collect();
        let mut env = Vec::new();
        encode(&big, &mut env).unwrap();
        assert!(env.iter().all(|(_, value)| value.len() <= MAX_CHUNK_BYTES));
        assert!(env.len() > 2);
        let mut map: HashMap<String, String> = env.into_iter().collect();
        assert_eq!(decode(&mut map).unwrap(), big);
    }

    #[test]
    fn multibyte_paths_survive_chunk_boundaries() {
        let mut wide = launch();
        wide.denied = (0..3000)
            .map(|i| {
                // Chinese, Japanese and Korean folder names, all three
                // bytes a character in UTF-8.
                let folder = ["工作", "作業", "작업"][i % 3];
                PathBuf::from(format!(r"C:\{folder}\{i}\.env"))
            })
            .collect();
        let mut env = Vec::new();
        encode(&wide, &mut env).unwrap();
        let mut map: HashMap<String, String> = env.into_iter().collect();
        assert_eq!(decode(&mut map).unwrap(), wide);
    }

    #[test]
    fn missing_chunks_are_rejected() {
        let mut env = Vec::new();
        encode(&launch(), &mut env).unwrap();
        let mut map: HashMap<String, String> = env
            .into_iter()
            .filter(|(key, _)| key != "CHATSHELL_MXC_REQUEST_0")
            .collect();
        assert_eq!(decode(&mut map), Err(TransportError::Missing));
        let mut empty = HashMap::new();
        assert_eq!(decode(&mut empty), Err(TransportError::Missing));
    }

    #[test]
    fn re_encoding_replaces_stale_chunks() {
        let mut env = Vec::new();
        encode(&launch(), &mut env).unwrap();
        let mut other = launch();
        other.allow_network = true;
        encode(&other, &mut env).unwrap();
        let mut map: HashMap<String, String> = env.into_iter().collect();
        assert_eq!(decode(&mut map).unwrap(), other);
    }
}
