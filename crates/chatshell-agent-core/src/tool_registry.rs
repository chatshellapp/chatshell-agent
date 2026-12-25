//! The tools a turn offers the model, assembled from what the conversation
//! enabled. Shared by all three apps: desktop's agent builder registers the
//! results with its own tools, and the FFI session with the mobile apps'
//! platform tools.
//!
//! MCP: the enabled servers connect through the [`McpConnectionManager`]
//! (cached connections serve at once), then `mcp_schema` carries the
//! catalog (and names the servers that could not be used, by cause),
//! `mcp_tool_use` routes calls to the right server, and
//! `mcp_resource_read` reads the resources servers list.
//!
//! Skills: `skill` carries the catalog of the enabled skills.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use rig::tool::{DynamicTool, ToolContext, ToolExecutionError, ToolOutput};
use rig::tool::{IntoToolOutput, Tool as RigTool};
use rmcp::model::{Resource, ResourceTemplate, Tool as RmcpTool};
use tokio::sync::RwLock;

use crate::mcp::{McpConnectionManager, sync_tool_definitions};
use crate::permission::McpToolHints;
use crate::store::models::Tool;
use crate::tools::{
    McpClientEntry, McpResourceReadTool, McpSchemaTool, McpServerCatalog, McpToolUseTool,
    SkillCatalogEntry, SkillTool, SpillTarget,
};

/// The enabled MCP servers after connecting them for a turn.
pub struct LoadedMcpTools {
    /// One (tools, client) per connected server.
    pub server_tools: Vec<(Vec<RmcpTool>, McpClientEntry)>,
    /// MCP tool name (`search`, and `server/search`) to its server's name.
    pub tool_name_to_server_name: HashMap<String, String>,
    /// Servers whose credentials were rejected (after any silent refresh):
    /// (id, name). The user signs in again.
    pub needs_auth: Vec<(String, String)>,
    /// Names of servers that failed for any other reason.
    pub unreachable: Vec<String>,
    /// Connected server name to its id (for failures during the run).
    pub server_name_to_id: HashMap<String, String>,
    /// Annotation hints per `server/tool` for the permission gate.
    pub tool_hints: HashMap<String, McpToolHints>,
    /// Server name to (resources, resource templates).
    pub server_resources: HashMap<String, (Vec<Resource>, Vec<ResourceTemplate>)>,
}

/// Connect `servers` (enabled MCP rows; others are skipped) for a send and
/// sort the outcome. `on_ready` runs as each server is done, connected or
/// not. `None` when there is nothing to report.
pub async fn load_mcp_tools(
    manager: &Arc<McpConnectionManager>,
    servers: &[Tool],
    on_ready: &(dyn Fn(&Tool) + Send + Sync),
) -> Option<LoadedMcpTools> {
    let enabled: Vec<Tool> = servers
        .iter()
        .filter(|t| t.r#type == "mcp" && t.is_enabled)
        .cloned()
        .collect();
    if enabled.is_empty() {
        return None;
    }
    let result = match manager.connect_multiple_for_send(&enabled, on_ready).await {
        Ok(result) => result,
        Err(e) => {
            tracing::warn!("⚠️ [mcp] Failed to connect to MCP servers: {e:#}");
            return None;
        }
    };

    let mut needs_auth = Vec::new();
    let mut unreachable = Vec::new();
    for failure in &result.failures {
        if failure.needs_auth {
            needs_auth.push((failure.tool_id.clone(), failure.tool_name.clone()));
        } else {
            unreachable.push(failure.tool_name.clone());
        }
    }
    if !needs_auth.is_empty() {
        tracing::warn!(
            "🔐 [mcp] {} server(s) need sign-in: {needs_auth:?}",
            needs_auth.len()
        );
    }
    if result.connections.is_empty() && result.failures.is_empty() {
        return None;
    }

    let mut loaded = LoadedMcpTools {
        server_tools: Vec::new(),
        tool_name_to_server_name: HashMap::new(),
        needs_auth,
        unreachable,
        server_name_to_id: HashMap::new(),
        tool_hints: HashMap::new(),
        server_resources: HashMap::new(),
    };
    for (conn, tools) in result.connections {
        let name = conn.tool.name.clone();
        loaded
            .server_name_to_id
            .insert(name.clone(), conn.tool.id.clone());
        loaded.server_resources.insert(
            name.clone(),
            (conn.resources.clone(), conn.resource_templates.clone()),
        );
        let trusted = conn
            .tool
            .parse_mcp_config()
            .and_then(|c| c.trust_annotations)
            .unwrap_or(false);
        for t in &tools {
            if let Some(hints) = mcp_tool_hints(t, trusted) {
                loaded
                    .tool_hints
                    .insert(McpToolHints::key(&name, &t.name), hints);
            }
            loaded
                .tool_name_to_server_name
                .insert(format!("{}/{}", name, t.name), name.clone());
            loaded
                .tool_name_to_server_name
                .insert(t.name.to_string(), name.clone());
        }
        loaded.server_tools.push((
            tools,
            McpClientEntry {
                server_name: name,
                progress: conn.progress_dispatcher(),
                handler: conn.handler(),
                call_options: conn.call_options,
                peer: conn.client,
            },
        ));
    }
    Some(loaded)
}

/// Gate hints from a tool's annotations; `None` when it declares neither
/// `readOnlyHint` nor `destructiveHint` (unannotated behavior).
pub fn mcp_tool_hints(tool: &RmcpTool, trusted: bool) -> Option<McpToolHints> {
    let annotations = tool.annotations.as_ref()?;
    let read_only = annotations.read_only_hint == Some(true);
    let destructive = annotations.destructive_hint == Some(true);
    (read_only || destructive).then_some(McpToolHints {
        read_only,
        destructive,
        trusted,
    })
}

/// The MCP tools for a turn. `tool_use` is the caller's to finish (auth
/// failure and progress notifiers) before registering.
#[derive(Default)]
pub struct McpTurnTools {
    pub schema: Option<McpSchemaTool>,
    pub resource_read: Option<McpResourceReadTool>,
    pub tool_use: Option<McpToolUseTool>,
}

/// Build the MCP tools from `loaded`. Each connected server's tool
/// definitions are written under `definitions_dir` (what `mcp_schema` reads
/// on request). When every selected server failed, `mcp_schema` is
/// registered alone, so the model learns why without a dead-end tool.
pub fn mcp_turn_tools(
    loaded: &LoadedMcpTools,
    definitions_dir: &Path,
    resource_spill: Option<SpillTarget>,
) -> McpTurnTools {
    if let Err(e) = std::fs::create_dir_all(definitions_dir) {
        tracing::warn!("⚠️ [mcp] Failed to create the tool definitions dir: {e}");
    }
    let mut client_map: HashMap<String, McpClientEntry> = HashMap::new();
    let mut catalogs: Vec<McpServerCatalog> = Vec::new();
    let mut resource_servers: HashMap<String, McpClientEntry> = HashMap::new();
    for (tools, entry) in &loaded.server_tools {
        let server_name = entry.server_name.clone();
        let (resources, templates) = loaded
            .server_resources
            .get(&server_name)
            .cloned()
            .unwrap_or_default();
        if tools.is_empty() && resources.is_empty() && templates.is_empty() {
            continue;
        }
        if !resources.is_empty() || !templates.is_empty() {
            resource_servers.insert(server_name.clone(), entry.clone());
        }
        if let Err(e) = sync_tool_definitions(definitions_dir, &server_name, tools) {
            tracing::warn!("⚠️ [mcp] Failed to write tool definitions for '{server_name}': {e}");
            continue;
        }
        let mut catalog_tools = Vec::new();
        for tool in tools {
            let description = tool.description.as_deref().unwrap_or("No description");
            client_map.insert(format!("{}/{}", server_name, tool.name), entry.clone());
            catalog_tools.push((tool.name.to_string(), description.to_string()));
        }
        catalogs.push(McpServerCatalog {
            name: server_name,
            tools: catalog_tools,
            resources: resources
                .iter()
                .map(|r| (r.uri.clone(), r.name.clone()))
                .collect(),
            resource_templates: templates
                .iter()
                .map(|t| (t.uri_template.clone(), t.name.clone()))
                .collect(),
        });
    }

    let mut out = McpTurnTools::default();
    let needs_auth: Vec<String> = loaded.needs_auth.iter().map(|(_, n)| n.clone()).collect();
    if !catalogs.is_empty() || !needs_auth.is_empty() || !loaded.unreachable.is_empty() {
        out.schema = Some(
            McpSchemaTool::new(catalogs, definitions_dir.to_string_lossy().to_string())
                .with_unavailable(needs_auth, loaded.unreachable.clone()),
        );
        if !resource_servers.is_empty() {
            let mut tool = McpResourceReadTool::new(Arc::new(resource_servers));
            if let Some(spill) = resource_spill {
                tool = tool.with_spill_target(spill);
            }
            out.resource_read = Some(tool);
        }
    }
    if !client_map.is_empty() {
        out.tool_use = Some(McpToolUseTool::new(Arc::new(RwLock::new(client_map))));
    }
    out
}

impl McpTurnTools {
    /// The tools as rig dynamic tools, for a turn built from a request.
    pub fn into_dynamic(self) -> Vec<DynamicTool> {
        let mut tools = Vec::new();
        if let Some(schema) = self.schema {
            tools.push(dynamic_tool(schema));
        }
        if let Some(resource_read) = self.resource_read {
            tools.push(dynamic_tool(resource_read));
        }
        if let Some(tool_use) = self.tool_use {
            tools.push(dynamic_tool(tool_use));
        }
        tools
    }
}

/// Pin a tool callback's signature: its future borrows the dispatch
/// context for as long as the call runs.
fn tool_callback<F>(callback: F) -> F
where
    F: for<'a> Fn(
            &'a mut ToolContext,
            serde_json::Value,
        )
            -> rig::wasm_compat::WasmBoxedFuture<'a, Result<ToolOutput, ToolExecutionError>>
        + Send
        + Sync
        + 'static,
{
    callback
}

/// A rig tool as a dynamic tool: same name, description, schema and call.
pub fn dynamic_tool<T>(tool: T) -> DynamicTool
where
    T: RigTool + Clone + 'static,
{
    let description = tool.description();
    let parameters = tool.parameters();
    let name = rig::message::ToolName::new(T::NAME).expect("a rig tool has a name");
    DynamicTool::new_with_context(
        name,
        description,
        parameters,
        tool_callback(move |context, arguments| {
            let tool = tool.clone();
            Box::pin(async move {
                let args: T::Args = serde_json::from_value(arguments).map_err(|e| {
                    ToolExecutionError::other(format!("invalid arguments for `{}`: {e}", T::NAME))
                })?;
                let output = tool
                    .call(context, args)
                    .await
                    .map_err(|error| tool.map_error(error))?;
                output.into_tool_output()
            })
        }),
    )
}

/// The `skill` tool over the enabled skills; `None` when there are none.
pub fn skill_tool(catalog: Vec<SkillCatalogEntry>) -> Option<SkillTool> {
    (!catalog.is_empty()).then(|| SkillTool::new(catalog))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmcp::model::ToolAnnotations;

    fn tool(name: &str, annotations: Option<ToolAnnotations>) -> RmcpTool {
        let mut t = RmcpTool::new(
            name.to_string(),
            "d".to_string(),
            Arc::new(serde_json::Map::new()),
        );
        t.annotations = annotations;
        t
    }

    #[test]
    fn hints_come_from_declared_annotations_only() {
        assert!(mcp_tool_hints(&tool("plain", None), true).is_none());
        let mut read_only = ToolAnnotations::default();
        read_only.read_only_hint = Some(true);
        let hints = mcp_tool_hints(&tool("r", Some(read_only)), true).unwrap();
        assert!(hints.read_only && !hints.destructive && hints.trusted);
        let mut destructive = ToolAnnotations::default();
        destructive.destructive_hint = Some(true);
        let hints = mcp_tool_hints(&tool("w", Some(destructive)), false).unwrap();
        assert!(hints.destructive && !hints.trusted);
    }

    #[test]
    fn failed_servers_alone_still_get_the_catalog_tool() {
        let dir = tempfile::tempdir().unwrap();
        let loaded = LoadedMcpTools {
            server_tools: Vec::new(),
            tool_name_to_server_name: HashMap::new(),
            needs_auth: vec![("id-1".into(), "Linear".into())],
            unreachable: vec!["Down".into()],
            server_name_to_id: HashMap::new(),
            tool_hints: HashMap::new(),
            server_resources: HashMap::new(),
        };
        let tools = mcp_turn_tools(&loaded, dir.path(), None);
        assert!(tools.schema.is_some(), "the model learns why");
        assert!(tools.tool_use.is_none(), "no dead-end tool");
        assert!(tools.resource_read.is_none());
    }

    #[test]
    fn no_skills_no_skill_tool() {
        assert!(skill_tool(Vec::new()).is_none());
        assert!(
            skill_tool(vec![SkillCatalogEntry::on_disk(
                "pdf".into(),
                Some("d".into()),
                "pdf".into(),
            )])
            .is_some()
        );
    }
}

/// The local tools a turn offers (bash and its `kill_shell`, read, edit,
/// write, grep, glob) and how each is set up. Today only desktop has a
/// workspace to offer them on.
#[derive(Clone, Default)]
pub struct LocalTools {
    pub bash: bool,
    /// Offered only with `bash`, whose session it shares.
    pub kill_shell: bool,
    pub read: bool,
    pub edit: bool,
    pub write: bool,
    pub grep: bool,
    pub glob: bool,
    /// Confines file tools to the project; bash records it for path checks.
    pub project_root: Option<std::path::PathBuf>,
    pub bash_working_directory: Option<String>,
    /// The conversation's shared shell session.
    pub bash_session: Option<crate::tools::SharedBashSession>,
    pub bash_abort_notify: Option<Arc<tokio::sync::Notify>>,
    pub bash_temp_files: Option<crate::tools::TempFileList>,
    /// Environment policy of the shell tool (`None`: inherit the host).
    pub bash_env_policy: Option<crate::shell_env::EnvPolicy>,
    pub bash_spill_target: Option<crate::tools::SpillTarget>,
    pub bash_sandbox: Option<crate::tools::bash_sandbox::BashSandbox>,
    pub bash_shell: Option<crate::shell_resolver::ShellProfile>,
    pub read_image_question: Option<Arc<dyn crate::tools::ImageQuestionResponder>>,
    pub read_main_model_vision: Option<bool>,
    pub read_url_fetcher: Option<Arc<dyn crate::tools::UrlByteFetcher>>,
    pub read_references: Option<Arc<dyn crate::tools::ReferenceResolver>>,
    pub grep_working_directory: Option<String>,
    pub glob_working_directory: Option<String>,
    /// Snapshots edit and write take before changing a file.
    pub file_history: Option<Arc<crate::file_history::FileHistory>>,
}

impl LocalTools {
    pub fn any(&self) -> bool {
        self.bash || self.read || self.edit || self.write || self.grep || self.glob
    }
}

/// The enabled local tools, in the order the model sees them.
pub fn local_tools(config: &LocalTools) -> Vec<DynamicTool> {
    use crate::tools::{
        BashTool, EditTool, GlobTool, GrepTool, KillShellTool, ReadTool, WriteTool,
    };
    let mut tools = Vec::new();
    if config.bash {
        let mut bash = match (&config.bash_session, &config.bash_working_directory) {
            (Some(session), dir) => BashTool::<crate::process_api::TokioSpawner>::with_session(
                session.clone(),
                dir.clone(),
            ),
            (None, Some(dir)) => BashTool::with_working_directory(dir.clone()),
            (None, None) => BashTool::new(),
        };
        if let Some(notify) = &config.bash_abort_notify {
            bash = bash.with_abort_notify(notify.clone());
        }
        if let Some(tracker) = &config.bash_temp_files {
            bash = bash.with_temp_file_tracker(tracker.clone());
        }
        if let Some(root) = &config.project_root {
            bash = bash.with_project_root(root.clone());
        }
        if let Some(policy) = &config.bash_env_policy {
            bash = bash.with_env_policy(policy.clone());
        }
        if let Some(sandbox) = &config.bash_sandbox {
            bash = bash.with_sandbox(sandbox.clone());
        }
        if let Some(target) = &config.bash_spill_target {
            bash = bash.with_spill_target(target.clone());
        }
        if let Some(shell) = &config.bash_shell {
            bash = bash.with_shell(shell.clone());
        }
        let session = bash.session_handle();
        tools.push(dynamic_tool(bash));
        if config.kill_shell {
            let powershell = config
                .bash_shell
                .as_ref()
                .is_some_and(|shell| shell.dialect().is_powershell());
            tools.push(dynamic_tool(
                KillShellTool::new(session).for_powershell(powershell),
            ));
        }
    }
    if config.read {
        let mut read = match &config.project_root {
            Some(root) => ReadTool::with_project_root(root.clone()),
            None => ReadTool::new(),
        };
        if let Some(responder) = &config.read_image_question {
            read = read.with_image_question(responder.clone());
        }
        if let Some(supports) = config.read_main_model_vision {
            read = read.with_main_model_vision(supports);
        }
        if let Some(fetcher) = &config.read_url_fetcher {
            read = read.with_url_fetcher(fetcher.clone());
        }
        if let Some(references) = &config.read_references {
            read = read.with_reference_resolver(references.clone());
        }
        tools.push(dynamic_tool(read));
    }
    if config.edit {
        let mut edit = match &config.project_root {
            Some(root) => EditTool::with_project_root(root.clone()),
            None => EditTool::new(),
        };
        if let Some(history) = &config.file_history {
            edit = edit.with_file_history(history.clone());
        }
        tools.push(dynamic_tool(edit));
    }
    if config.write {
        let mut write = match &config.project_root {
            Some(root) => WriteTool::with_project_root(root.clone()),
            None => WriteTool::new(),
        };
        if let Some(history) = &config.file_history {
            write = write.with_file_history(history.clone());
        }
        tools.push(dynamic_tool(write));
    }
    if config.grep {
        let mut grep = match &config.grep_working_directory {
            Some(dir) => GrepTool::with_working_directory(dir.clone()),
            None => GrepTool::new(),
        };
        if let Some(root) = &config.project_root {
            grep = grep.with_project_root(root.clone());
        }
        tools.push(dynamic_tool(grep));
    }
    if config.glob {
        let mut glob = match &config.glob_working_directory {
            Some(dir) => GlobTool::with_working_directory(dir.clone()),
            None => GlobTool::new(),
        };
        if let Some(root) = &config.project_root {
            glob = glob.with_project_root(root.clone());
        }
        tools.push(dynamic_tool(glob));
    }
    tools
}

#[cfg(test)]
mod local_tools_tests {
    use super::*;

    fn names(config: &LocalTools) -> Vec<String> {
        local_tools(config)
            .iter()
            .map(|tool| tool.name().to_string())
            .collect()
    }

    #[test]
    fn local_tools_come_in_model_order_with_kill_shell_after_bash() {
        let all = LocalTools {
            bash: true,
            kill_shell: true,
            read: true,
            edit: true,
            write: true,
            grep: true,
            glob: true,
            ..LocalTools::default()
        };
        assert_eq!(
            names(&all),
            [
                "bash",
                "kill_shell",
                "read",
                "edit",
                "write",
                "grep",
                "glob"
            ]
        );
        // kill_shell needs bash's session.
        let without_bash = LocalTools {
            kill_shell: true,
            read: true,
            ..LocalTools::default()
        };
        assert_eq!(names(&without_bash), ["read"]);
        assert!(without_bash.any());
        assert!(names(&LocalTools::default()).is_empty());
    }
}
