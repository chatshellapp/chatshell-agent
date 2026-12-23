//! Which tool calls of one model reply may run side by side.
//!
//! rig orders a reply's calls by what each touches
//! ([`Touches`], enabled with `ordered_by_footprint`): a call waits only for
//! the earlier calls it conflicts with, so calls that only read run
//! together, and a call that may change anything runs alone, in call order.
//!
//! The footprint is decided here, by tool name, like
//! [`PermissionTier::for_tool`](crate::permission::PermissionTier::for_tool):
//! a short list of tools that only read is [`Touches::Reads`]; every other
//! tool, including one this list does not know, may change anything
//! ([`Touches::default`]) and so runs alone.
//!
//! Tools are registered as rig [`DynamicTool`]s, which state no footprint.
//! [`register`] wraps each one so rig sees the footprint chosen here.

use rig::AgentBuilder;
use rig::effect::{EffectKind, HandlerDescriptor, HandlerKey, family};
use rig::serve::{Dispatch, Reply, Serve};
use rig::tool::server::ToolServer;
use rig::tool::{DynamicTool, RegisteredTool};
use rig_core::tool::{Scope, Touches};

/// Calls of one model reply that may run at once. Only calls whose
/// footprints do not conflict share the slots; see [`footprint`].
pub const MAX_PARALLEL_TOOL_CALLS: usize = 8;

/// Tools whose calls only read: the workspace, an attachment, a skill, an
/// MCP catalog or resource, or the web. None of them changes anything
/// another call of the reply can see.
const READ_ONLY_TOOLS: &[&str] = &[
    "web_search",
    "web_fetch",
    "read",
    "grep",
    "glob",
    "skill",
    "mcp_schema",
    "mcp_resource_read",
];

/// What a call of `tool_name` may read and change. Only the name decides:
/// the arguments of a read-only tool never make it write.
pub fn footprint(tool_name: &str) -> Touches {
    if READ_ONLY_TOOLS.contains(&tool_name) {
        Touches::Reads(Scope::Anything)
    } else {
        Touches::default()
    }
}

/// Add `tools` to `builder`, each with its [`footprint`].
pub fn register(builder: AgentBuilder, tools: Vec<DynamicTool>) -> AgentBuilder {
    if tools.is_empty() {
        return builder;
    }
    let server = tools
        .into_iter()
        .map(|tool| {
            RegisteredTool::from_handler(Footprinted(tool))
                .expect("a dynamic tool serves the tool family")
        })
        .fold(ToolServer::new(), ToolServer::registered_tool);
    builder.tool_server_handle(server.run())
}

/// A dynamic tool served as is, with the footprint of its name.
struct Footprinted(DynamicTool);

impl Serve for Footprinted {
    type Family = family::Tool;

    fn descriptor(&self) -> HandlerDescriptor {
        self.0.descriptor()
    }

    fn key(&self) -> HandlerKey {
        self.0.key()
    }

    async fn serve(&self, kind: EffectKind, dispatch: Dispatch) -> Reply {
        self.0.serve(kind, dispatch).await
    }

    fn footprint(&self, kind: &EffectKind) -> Option<Touches> {
        match kind {
            EffectKind::ToolCall { name, .. } => Some(footprint(name)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_only_tools_share_and_others_run_alone() {
        for tool in READ_ONLY_TOOLS {
            assert!(footprint(tool).reads_only(), "{tool}");
        }
        for tool in [
            "bash",
            "edit",
            "write",
            "ask_user",
            "kill_shell",
            "bash_output",
            "mcp_tool_use",
            "some_platform_tool",
        ] {
            assert_eq!(footprint(tool), Touches::default(), "{tool}");
        }
    }

    #[test]
    fn readers_conflict_only_with_writers() {
        let read = footprint("web_fetch");
        let write = footprint("bash");
        assert!(!read.conflicts_with(&footprint("web_search")));
        assert!(read.conflicts_with(&write));
        assert!(write.conflicts_with(&footprint("edit")));
    }
}
