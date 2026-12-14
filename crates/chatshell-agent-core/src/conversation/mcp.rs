//! A turn's MCP servers: connected through the session host's
//! [`McpConnectionManager`] before the turn's gate is built (the tools'
//! annotations feed it), registered as the turn's MCP tools, and reported
//! to the host as they connect, fail or report progress.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use rig::tool::DynamicTool;

use crate::mcp::McpConnectionManager;
use crate::permission::McpToolHints;
use crate::store::models::Tool;
use crate::tool_registry::{load_mcp_tools, mcp_turn_tools};
use crate::tools::SpillTarget;

/// The MCP servers a turn may use.
#[derive(Clone)]
pub struct TurnMcp {
    pub manager: Arc<McpConnectionManager>,
    /// The conversation's enabled servers (`tools` rows; others skipped).
    pub servers: Vec<Tool>,
    /// Where the servers' tool definitions are written for `mcp_schema`.
    pub definitions_dir: PathBuf,
    /// Where long resource reads spill to.
    pub resource_spill: Option<SpillTarget>,
}

impl std::fmt::Debug for TurnMcp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TurnMcp")
            .field(
                "servers",
                &self.servers.iter().map(|s| &s.name).collect::<Vec<_>>(),
            )
            .field("definitions_dir", &self.definitions_dir)
            .finish()
    }
}

/// What a turn's MCP servers report to the host.
#[derive(Debug, Clone, PartialEq)]
pub enum McpTurnEvent {
    /// The turn waits for these servers (no fresh connection to reuse);
    /// each is reported again by `Settled` as it connects or fails.
    Waiting { server_names: Vec<String> },
    /// A server the turn waited for connected or failed.
    Settled { server_name: String },
    /// Servers the turn could not use: rejected credentials (after any
    /// silent refresh; `(id, name)`, the user signs in again) and any other
    /// failure (names). Reported once, before the model runs.
    Unavailable {
        needs_auth: Vec<(String, String)>,
        unreachable: Vec<String>,
    },
    /// Servers that connected for this turn (their ids).
    Connected { server_ids: Vec<String> },
    /// A server rejected the credentials during a call; its connection is
    /// dropped and the user signs in again.
    AuthFailed {
        server_id: String,
        server_name: String,
    },
    /// A server reported progress on a call.
    Progress {
        server: String,
        tool: String,
        progress: f64,
        total: Option<f64>,
        message: Option<String>,
    },
}

/// The prepared MCP side of a turn.
pub(crate) struct PreparedMcp {
    pub tools: Vec<DynamicTool>,
    pub hints: HashMap<String, McpToolHints>,
    pub server_names: Vec<String>,
}

/// Connect the turn's servers and build its MCP tools.
pub(crate) async fn prepare(
    mcp: &TurnMcp,
    emit: Arc<dyn Fn(McpTurnEvent) + Send + Sync>,
) -> PreparedMcp {
    let mut prepared = PreparedMcp {
        tools: Vec::new(),
        hints: HashMap::new(),
        server_names: mcp
            .servers
            .iter()
            .filter(|s| s.r#type == "mcp" && s.is_enabled)
            .map(|s| s.name.clone())
            .collect(),
    };
    let mut waiting = Vec::new();
    for server in mcp
        .servers
        .iter()
        .filter(|s| s.r#type == "mcp" && s.is_enabled)
    {
        if !mcp.manager.has_fresh_connection(&server.id).await {
            waiting.push(server.name.clone());
        }
    }
    if !waiting.is_empty() {
        emit(McpTurnEvent::Waiting {
            server_names: waiting.clone(),
        });
    }
    let settled_emit = emit.clone();
    let on_ready = move |server: &Tool| {
        if waiting.contains(&server.name) {
            settled_emit(McpTurnEvent::Settled {
                server_name: server.name.clone(),
            });
        }
    };
    let Some(loaded) = load_mcp_tools(&mcp.manager, &mcp.servers, &on_ready).await else {
        return prepared;
    };
    if !loaded.needs_auth.is_empty() || !loaded.unreachable.is_empty() {
        emit(McpTurnEvent::Unavailable {
            needs_auth: loaded.needs_auth.clone(),
            unreachable: loaded.unreachable.clone(),
        });
    }
    if !loaded.server_name_to_id.is_empty() {
        let mut server_ids: Vec<String> = loaded.server_name_to_id.values().cloned().collect();
        server_ids.sort();
        emit(McpTurnEvent::Connected { server_ids });
    }
    prepared.hints = loaded.tool_hints.clone();

    let mut tools = mcp_turn_tools(&loaded, &mcp.definitions_dir, mcp.resource_spill.clone());
    if let Some(tool_use) = tools.tool_use.take() {
        let manager = mcp.manager.clone();
        let ids = loaded.server_name_to_id.clone();
        let auth_emit = emit.clone();
        let progress_emit = emit.clone();
        tools.tool_use = Some(
            tool_use
                .with_auth_failure_notifier(Arc::new(move |server_name: &str| {
                    let Some(server_id) = ids.get(server_name).cloned() else {
                        return;
                    };
                    let manager = manager.clone();
                    let dropped = server_id.clone();
                    tokio::spawn(async move { manager.disconnect(&dropped).await });
                    auth_emit(McpTurnEvent::AuthFailed {
                        server_id,
                        server_name: server_name.to_string(),
                    });
                }))
                .with_progress_notifier(Arc::new(move |server, tool, update| {
                    progress_emit(McpTurnEvent::Progress {
                        server: server.to_string(),
                        tool: tool.to_string(),
                        progress: update.progress,
                        total: update.total,
                        message: update.message.clone(),
                    });
                })),
        );
    }
    prepared.tools = tools.into_dynamic();
    prepared
}
