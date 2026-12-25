//! Kill shell tool for LLM agents
//!
//! Terminates the current persistent bash session. A new session will be
//! created automatically on the next `bash` tool call.

use rig::tool::Tool;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::bash::SharedBashSession;

#[derive(Debug, Clone, Deserialize)]
pub struct KillShellArgs {}

#[derive(Debug, thiserror::Error)]
#[error("KillShell error: {0}")]
pub struct KillShellError(String);

#[derive(Clone, Serialize, Deserialize)]
pub struct KillShellTool {
    #[serde(skip)]
    session: SharedBashSession,
    /// The bash tool runs PowerShell (Windows, ADR 11): there is no
    /// persistent shell, only the carried directory and the background
    /// processes of earlier commands.
    #[serde(skip)]
    powershell: bool,
}

impl std::fmt::Debug for KillShellTool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KillShellTool").finish()
    }
}

impl KillShellTool {
    pub fn new(session: SharedBashSession) -> Self {
        Self {
            session,
            powershell: false,
        }
    }

    /// Describe and report the PowerShell session (Windows).
    pub fn for_powershell(mut self, powershell: bool) -> Self {
        self.powershell = powershell;
        self
    }
}

impl Tool for KillShellTool {
    const NAME: &'static str = "kill_shell";

    type Error = KillShellError;
    type Args = KillShellArgs;
    type Output = String;

    /// The message reaches the model, not rig's generic "the tool failed".
    fn map_error(&self, error: Self::Error) -> rig::tool::ToolExecutionError {
        rig::tool::ToolExecutionError::other(error.0)
    }

    fn description(&self) -> String {
        if self.powershell {
            return "Reset the PowerShell session: stop background processes started by earlier \
                    commands and return the working directory to the launch directory."
                .to_string();
        }
        "Terminate the current bash session. All state (environment variables, \
                working directory, background processes) will be lost. A new session will be \
                created automatically on the next bash command."
            .to_string()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({
            "type": "object",
            "properties": {},
            "required": []
        })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        _args: Self::Args,
    ) -> Result<Self::Output, Self::Error> {
        tracing::info!("🔧 [tool-call] kill_shell");

        let mut guard = self.session.lock().await;

        if guard.kill().await {
            tracing::info!("🖥️ [kill_shell] Session terminated");
            Ok(if self.powershell {
                "PowerShell session reset: background processes stopped, directory back to the \
                 launch directory."
                    .to_string()
            } else {
                "Bash session terminated.".to_string()
            })
        } else if self.powershell {
            Ok("No active PowerShell session.".to_string())
        } else {
            Ok("No active bash session.".to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(unix)]
    use crate::tools::bash::{BashArgs, BashTool};
    use rig::tool::ToolContext;
    use std::sync::Arc;

    /// Spawn a real bash session through the public path: run one command via
    /// BashTool so it lazily creates the session inside the shared handle.
    #[cfg(unix)]
    async fn live_session() -> SharedBashSession {
        let cwd = std::env::temp_dir().to_string_lossy().to_string();
        let tool: BashTool = BashTool::with_session(
            Arc::new(tokio::sync::Mutex::new(Default::default())),
            Some(cwd),
        );
        let handle = tool.session_handle();
        let mut context = ToolContext::new();
        tool.call(
            &mut context,
            BashArgs {
                command: Some("true".to_string()),
                timeout: None,
                description: None,
                workdir: None,
                ..BashArgs::default()
            },
        )
        .await
        .unwrap();
        handle
    }

    #[test]
    fn schema_advertises_no_arguments() {
        let tool = KillShellTool::new(Arc::new(tokio::sync::Mutex::new(Default::default())));
        assert_eq!(<KillShellTool as Tool>::NAME, "kill_shell");
        let params = tool.parameters();
        assert!(
            params["properties"].as_object().unwrap().is_empty(),
            "kill_shell takes no arguments: {params}"
        );
    }

    // Spawns bash (macOS and Linux; Windows runs PowerShell).
    #[cfg(unix)]
    #[tokio::test]
    async fn terminates_an_active_session_and_empties_the_slot() {
        let session = live_session().await;
        let tool = KillShellTool::new(session.clone());
        let mut context = ToolContext::new();

        let output = tool.call(&mut context, KillShellArgs {}).await.unwrap();

        assert_eq!(output, "Bash session terminated.");
        assert!(
            !session.lock().await.is_live(),
            "the shared slot must be emptied so the next bash call spawns fresh"
        );
    }

    #[tokio::test]
    async fn without_an_active_session_it_reports_none() {
        let tool = KillShellTool::new(Arc::new(tokio::sync::Mutex::new(Default::default())));
        let mut context = ToolContext::new();

        let output = tool.call(&mut context, KillShellArgs {}).await.unwrap();

        assert_eq!(output, "No active bash session.");
    }
}
