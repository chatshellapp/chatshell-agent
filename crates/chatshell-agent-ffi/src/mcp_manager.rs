//! The MCP connection manager for the mobile apps: core's pool (freshness
//! checks, pre-warm, OAuth refresh with per-server locks, tool list changes)
//! over the shared store's `tools` rows. Turns connect their servers through
//! it (`ChatShellSession.start_turn`); the composer reads prompts and
//! resources through it.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use chatshell_agent_core::mcp::{
    McpConnectionManager, McpTokenCipher, McpToolsChanged, StoreTokenStore,
    list_all_prompts_bounded,
};
use chatshell_agent_core::store::Database;
use chatshell_agent_core::store::models::{McpTransportType, Tool};

use crate::RUNTIME;
use crate::store::ChatShellStore;
use crate::{
    AgentError, McpElicitationHandler, McpPromptArgumentInfo, McpPromptInfo, McpResourceCatalog,
    McpResourceInfo, McpResourceTemplateInfo,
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
        .map(|prompts| {
            prompts
                .into_iter()
                .map(|p| McpPromptInfo {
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
                })
                .collect()
        })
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
                    .map(|r| McpResourceInfo {
                        uri: r.uri.clone(),
                        name: r.name.clone(),
                        description: r.description.clone(),
                        mime_type: r.mime_type.clone(),
                    })
                    .collect(),
                templates: connection
                    .resource_templates
                    .iter()
                    .map(|t| McpResourceTemplateInfo {
                        uri_template: t.uri_template.clone(),
                        name: t.name.clone(),
                        description: t.description.clone(),
                        mime_type: t.mime_type.clone(),
                    })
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
