//! The MCP connection manager for the mobile apps: core's pool (freshness
//! checks, pre-warm, OAuth refresh with per-server locks, tool list changes)
//! over the shared store's `tools` rows. Turns connect their servers through
//! it (`ChatShellSession.start_turn`); the composer reads prompts and
//! resources through it.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use chatshell_agent_core::mcp::{
    McpConnectionManager, McpServerIcon, McpTokenCipher, McpToolsChanged, StoreTokenStore,
    list_all_prompts_bounded,
};
use chatshell_agent_core::process_model::sanitize_server_name;
use chatshell_agent_core::store::Database;
use chatshell_agent_core::store::models::{McpTransportType, Tool};

use crate::RUNTIME;
use crate::store::ChatShellStore;
use crate::{
    AgentError, McpElicitationHandler, McpPromptArgumentInfo, McpPromptInfo, McpResourceCatalog,
    McpResourceInfo, McpResourceTemplateInfo, McpToolInfo,
};

/// Why a token could not be sealed or opened.
#[derive(Debug, thiserror::Error, uniffi::Error)]
pub enum McpSealError {
    #[error("{message}")]
    Failed { message: String },
}

impl From<uniffi::UnexpectedUniFFICallbackError> for McpSealError {
    fn from(error: uniffi::UnexpectedUniFFICallbackError) -> Self {
        Self::Failed {
            message: error.reason,
        }
    }
}

/// Seals and opens the tokens stored in `tools.auth_token` (the app's
/// synced master key).
#[uniffi::export(with_foreign)]
pub trait McpTokenSealer: Send + Sync {
    fn seal_token(&self, plaintext: String) -> Result<String, McpSealError>;
    fn open_token(&self, sealed: String) -> Result<String, McpSealError>;
}

struct ForeignSealer(Arc<dyn McpTokenSealer>);

impl McpTokenCipher for ForeignSealer {
    fn seal(&self, plaintext: &str) -> anyhow::Result<String> {
        self.0
            .seal_token(plaintext.to_string())
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    fn open(&self, sealed: &str) -> anyhow::Result<String> {
        self.0
            .open_token(sealed.to_string())
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

/// Told when a server reports that its tool list changed (re-listed and
/// applied already).
#[uniffi::export(with_foreign)]
pub trait McpToolsChangedListener: Send + Sync {
    fn tools_changed(&self, server_id: String, server_name: String, tool_count: u32);
}

/// Told when a server's icon was resolved or changed; read the icons again
/// with `McpManager::server_icons`.
#[uniffi::export(with_foreign)]
pub trait McpServerIconListener: Send + Sync {
    fn icon_changed(&self, server_id: String);
}

/// A server's icon, ready for the platform image decoder.
#[derive(Debug, Clone, uniffi::Record)]
pub struct McpServerIconInfo {
    pub server_id: String,
    /// The key tool calls name the server by (`mcp_call_server_key`).
    pub server_key: String,
    /// `data:image/...;base64,...` (SVG icons arrive rasterized as PNG).
    pub data_url: String,
}

/// Whether a server could be reached for the settings list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum McpServerState {
    Connected,
    /// The server rejected the credentials: sign in again.
    NeedsAuth,
    Failed,
}

/// What a server offers, for the settings list; `state` says whether it
/// could be reached (the lists are empty otherwise).
#[derive(Debug, Clone, uniffi::Record)]
pub struct McpServerOverview {
    pub state: McpServerState,
    pub error: Option<String>,
    pub tools: Vec<McpToolInfo>,
    pub resources: Vec<McpResourceInfo>,
    pub templates: Vec<McpResourceTemplateInfo>,
    pub prompts: Vec<McpPromptInfo>,
}

/// The app's MCP connections, shared by every conversation.
#[derive(uniffi::Object)]
pub struct McpManager {
    pub(crate) inner: Arc<McpConnectionManager>,
    pub(crate) db: Database,
    pub(crate) definitions_dir: PathBuf,
}

#[uniffi::export]
impl McpManager {
    /// `sealer` seals stored tokens; refreshed grants are written back to
    /// `store`. With `elicitation`, servers may ask the user for input
    /// during calls. `definitions_dir` holds the servers' tool definitions
    /// that `mcp_schema` reads.
    #[uniffi::constructor]
    pub fn new(
        store: Arc<ChatShellStore>,
        sealer: Arc<dyn McpTokenSealer>,
        elicitation: Option<Arc<dyn McpElicitationHandler>>,
        definitions_dir: String,
    ) -> Arc<Self> {
        let db = store.db();
        let inner = Arc::new(McpConnectionManager::new());
        inner.set_token_cipher(Arc::new(ForeignSealer(sealer)));
        inner.set_token_store(Arc::new(StoreTokenStore::new(db.clone())));
        // UIImage and BitmapFactory decode rasters; a server's SVG icon is
        // rasterized here only when it offers no raster one.
        inner.set_prefer_raster_icons(true);
        if let Some(handler) = elicitation {
            inner.set_elicitation_prompter(crate::mcp::elicitation_prompter(handler));
        }
        Arc::new(Self {
            inner,
            db,
            definitions_dir: PathBuf::from(definitions_dir),
        })
    }

    /// Report servers' tool list changes to `listener`.
    pub fn set_tools_changed_listener(&self, listener: Arc<dyn McpToolsChangedListener>) {
        self.inner
            .set_tools_changed_hook(Arc::new(move |change: McpToolsChanged| {
                listener.tools_changed(
                    change.server_id,
                    change.server_name,
                    change.tools.len() as u32,
                );
            }));
    }

    /// Cache resolved server icons in `dir` (and load the ones there), so
    /// icons show before their servers reconnect.
    pub fn set_icon_cache_dir(&self, dir: String) {
        self.inner.set_icon_cache_dir(PathBuf::from(dir));
    }

    /// Report resolved or changed server icons to `listener`.
    pub fn set_icon_listener(&self, listener: Arc<dyn McpServerIconListener>) {
        self.inner
            .set_icon_hook(Arc::new(move |icon: McpServerIcon| {
                listener.icon_changed(icon.server_id);
            }));
    }

    /// Every server icon resolved so far, keyed for matching tool calls.
    /// Icons of servers no longer stored are left out.
    pub async fn server_icons(&self) -> Vec<McpServerIconInfo> {
        let icons = self.inner.server_icons();
        if icons.is_empty() {
            return Vec::new();
        }
        let db = self.db.clone();
        let ids: Vec<String> = icons.iter().map(|i| i.server_id.clone()).collect();
        let servers = run(async move { db.get_tools_by_ids(&ids).await })
            .await
            .unwrap_or_default();
        icons
            .into_iter()
            .filter_map(|icon| {
                let server = servers.iter().find(|s| s.id == icon.server_id)?;
                Some(McpServerIconInfo {
                    server_key: sanitize_server_name(&server.name),
                    data_url: crate::mcp_icon::platform_data_url(&icon.data_url)?,
                    server_id: icon.server_id,
                })
            })
            .collect()
    }

    /// Drop a deleted server's icon.
    pub fn forget_icon(&self, server_id: String) {
        self.inner.forget_server_icon(&server_id);
    }

    /// Connect to a server (or reuse its connection) and list what it
    /// offers. Never fails: an unreachable server reads as `Failed` or
    /// `NeedsAuth` with the error.
    pub async fn inspect(&self, server_id: String) -> McpServerOverview {
        let manager = self.inner.clone();
        let db = self.db.clone();
        let result = run(async move {
            let server = load_server(&db, &server_id).await?;
            let connection = match manager.get_or_connect(&server).await {
                Ok(connection) => connection,
                Err(e) => {
                    let state = if chatshell_agent_core::mcp::auth_error::is_auth_error(&e) {
                        McpServerState::NeedsAuth
                    } else {
                        McpServerState::Failed
                    };
                    return Ok(failed_overview(state, format!("{e:#}")));
                }
            };
            let prompts = list_all_prompts_bounded(&connection.client, &server.name)
                .await
                .unwrap_or_else(|e| {
                    tracing::warn!(
                        "⚠️ [mcp] Listing prompts of '{}' failed: {e:#}",
                        server.name
                    );
                    Vec::new()
                });
            Ok(McpServerOverview {
                state: McpServerState::Connected,
                error: None,
                tools: connection
                    .mcp_tools
                    .iter()
                    .map(|t| chatshell_agent_core::mcp::McpToolInfo::from_tool(t).into())
                    .collect(),
                resources: connection
                    .resources
                    .iter()
                    .map(|r| resource_info(r.into()))
                    .collect(),
                templates: connection
                    .resource_templates
                    .iter()
                    .map(|t| template_info(t.into()))
                    .collect(),
                prompts: prompts.into_iter().map(prompt_info).collect(),
            })
        })
        .await;
        result.unwrap_or_else(|e| failed_overview(McpServerState::Failed, e.to_string()))
    }

    /// Check or open these servers' connections in the background, so the
    /// next send finds them ready.
    pub fn prewarm(&self, server_ids: Vec<String>) {
        let manager = self.inner.clone();
        let db = self.db.clone();
        RUNTIME.spawn(async move {
            match db.get_tools_by_ids(&server_ids).await {
                Ok(servers) => manager.prewarm(
                    servers
                        .into_iter()
                        .filter(|s| s.r#type == "mcp" && s.is_enabled)
                        .collect(),
                ),
                Err(e) => tracing::warn!("⚠️ [mcp] Pre-warm could not read servers: {e:#}"),
            }
        });
    }

    /// Drop a server's connection (edited, disabled, deleted or signed out).
    pub fn forget(&self, server_id: String) {
        let manager = self.inner.clone();
        RUNTIME.spawn(async move { manager.disconnect(&server_id).await });
    }

    /// The server's prompts, for the composer (empty when it offers none).
    pub async fn list_prompts(&self, server_id: String) -> Result<Vec<McpPromptInfo>, AgentError> {
        let manager = self.inner.clone();
        let db = self.db.clone();
        run(async move {
            let server = load_server(&db, &server_id).await?;
            let connection = manager.get_or_connect(&server).await?;
            list_all_prompts_bounded(&connection.client, &server.name).await
        })
        .await
        .map(|prompts| prompts.into_iter().map(prompt_info).collect())
    }

    /// One prompt rendered for the composer (the user reviews it before
    /// sending). Arguments are scanned first.
    pub async fn get_prompt(
        &self,
        server_id: String,
        name: String,
        arguments: HashMap<String, String>,
    ) -> Result<String, AgentError> {
        let manager = self.inner.clone();
        let db = self.db.clone();
        run(async move {
            let server = load_server(&db, &server_id).await?;
            let connection = manager.get_or_connect(&server).await?;
            let handler = connection.handler();
            chatshell_agent_core::mcp::get_prompt_text(
                &connection.client,
                &name,
                arguments.into_iter().collect::<BTreeMap<_, _>>(),
                Some(&handler),
            )
            .await
        })
        .await
    }

    /// The server's resources and resource templates, for the composer.
    pub async fn resources(&self, server_id: String) -> Result<McpResourceCatalog, AgentError> {
        let manager = self.inner.clone();
        let db = self.db.clone();
        run(async move {
            let server = load_server(&db, &server_id).await?;
            let connection = manager.get_or_connect(&server).await?;
            Ok(McpResourceCatalog {
                resources: connection
                    .resources
                    .iter()
                    .map(|r| resource_info(r.into()))
                    .collect(),
                templates: connection
                    .resource_templates
                    .iter()
                    .map(|t| template_info(t.into()))
                    .collect(),
            })
        })
        .await
    }
}

impl McpManager {
    /// The turn's MCP side for `server_ids` (rows read now; disabled and
    /// missing servers are skipped). Blocks while the rows are read.
    pub(crate) fn turn_mcp(
        &self,
        server_ids: Vec<String>,
    ) -> chatshell_agent_core::conversation::mcp::TurnMcp {
        let db = self.db.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        RUNTIME.spawn(async move {
            let _ = tx.send(db.get_tools_by_ids(&server_ids).await);
        });
        // The phones reach HTTP servers only (iOS `isReachableFromiOS`,
        // Android `isReachable`); a stdio server is desktop's.
        let servers = match rx.recv() {
            Ok(Ok(servers)) => servers
                .into_iter()
                .filter(|server| {
                    server.get_transport_type() == McpTransportType::Http
                        && server.endpoint.as_deref().is_some_and(|e| !e.is_empty())
                })
                .collect(),
            Ok(Err(e)) => {
                tracing::warn!("⚠️ [mcp] Could not read the turn's servers: {e:#}");
                Vec::new()
            }
            Err(_) => Vec::new(),
        };
        chatshell_agent_core::conversation::mcp::TurnMcp {
            manager: self.inner.clone(),
            servers,
            definitions_dir: self.definitions_dir.clone(),
            resource_spill: None,
        }
    }
}

fn failed_overview(state: McpServerState, error: String) -> McpServerOverview {
    McpServerOverview {
        state,
        error: Some(error),
        tools: Vec::new(),
        resources: Vec::new(),
        templates: Vec::new(),
        prompts: Vec::new(),
    }
}

fn resource_info(info: chatshell_agent_core::mcp::McpResourceInfo) -> McpResourceInfo {
    McpResourceInfo {
        uri: info.uri,
        name: info.name,
        description: info.description,
        mime_type: info.mime_type,
    }
}

fn template_info(
    info: chatshell_agent_core::mcp::McpResourceTemplateInfo,
) -> McpResourceTemplateInfo {
    McpResourceTemplateInfo {
        uri_template: info.uri_template,
        name: info.name,
        description: info.description,
        mime_type: info.mime_type,
    }
}

fn prompt_info(p: chatshell_agent_core::mcp::McpPromptInfo) -> McpPromptInfo {
    McpPromptInfo {
        name: p.name,
        title: p.title,
        description: p.description,
        arguments: p
            .arguments
            .into_iter()
            .map(|a| McpPromptArgumentInfo {
                name: a.name,
                title: a.title,
                description: a.description,
                required: a.required,
            })
            .collect(),
    }
}

async fn load_server(db: &Database, server_id: &str) -> anyhow::Result<Tool> {
    db.get_tool(server_id).await
}

/// Run `future` on the shared runtime (rmcp needs tokio) and await it here.
async fn run<T, F>(future: F) -> Result<T, AgentError>
where
    T: Send + 'static,
    F: std::future::Future<Output = anyhow::Result<T>> + Send + 'static,
{
    let (tx, rx) = tokio::sync::oneshot::channel();
    RUNTIME.spawn(async move {
        let _ = tx.send(future.await);
    });
    rx.await
        .map_err(|e| AgentError::Provider {
            message: e.to_string(),
        })?
        .map_err(|e| AgentError::Provider {
            message: format!("{e:#}"),
        })
}
