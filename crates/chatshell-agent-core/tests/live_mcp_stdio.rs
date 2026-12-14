//! Live check of desktop's STDIO MCP path in the core: the manager spawns
//! `npx -y @modelcontextprotocol/server-everything` (resolving `npx`
//! through the shell PATH), the tool registry builds the turn's MCP tools,
//! and `mcp_tool_use` runs the server's `echo`. Skipped unless
//! `CHATSHELL_LIVE=1`:
//!
//!     CHATSHELL_LIVE=1 cargo test -p chatshell-agent-core --test live_mcp_stdio -- --nocapture

use std::sync::Arc;

use chatshell_agent_core::mcp::McpConnectionManager;
use chatshell_agent_core::store::models::Tool;
use chatshell_agent_core::tool_registry::{load_mcp_tools, mcp_turn_tools};
use chatshell_agent_core::tools::mcp_tool_use::McpToolUseArgs;
use rig::tool::Tool as _;

fn everything_over_stdio() -> Tool {
    Tool {
        id: "srv-everything".into(),
        name: "everything".into(),
        r#type: "mcp".into(),
        endpoint: None,
        config: Some(
            serde_json::json!({
                "transport": "stdio",
                "command": "npx",
                "args": ["-y", "@modelcontextprotocol/server-everything"],
            })
            .to_string(),
        ),
        description: None,
        is_enabled: true,
        auth_token: None,
        created_at: "2026-12-14T00:00:00Z".into(),
        updated_at: "2026-12-14T00:00:00Z".into(),
    }
}

#[tokio::test]
async fn live_stdio_everything_echo_through_the_turn_tools() {
    if std::env::var("CHATSHELL_LIVE").as_deref() != Ok("1") {
        return;
    }
    let manager = Arc::new(McpConnectionManager::new());
    let servers = vec![everything_over_stdio()];
    let loaded = load_mcp_tools(&manager, &servers, &|_| {})
        .await
        .expect("the server is selected");
    assert!(
        loaded.needs_auth.is_empty() && loaded.unreachable.is_empty(),
        "connected"
    );
    let names: Vec<String> = loaded.server_tools[0]
        .0
        .iter()
        .map(|t| t.name.to_string())
        .collect();
    println!("  tools: {names:?}");
    assert!(names.iter().any(|n| n == "echo"));

    let dir = tempfile::tempdir().unwrap();
    let tools = mcp_turn_tools(&loaded, dir.path(), None);
    assert!(tools.schema.is_some(), "mcp_schema is offered");
    let tool_use = tools.tool_use.expect("mcp_tool_use is offered");
    let output = tool_use
        .call(
            &mut rig::agent::tool::ToolContext::default(),
            McpToolUseArgs {
                server: "everything".into(),
                tool: "echo".into(),
                arguments: serde_json::json!({ "message": "stdio-5521" }),
            },
        )
        .await
        .expect("the echo runs");
    println!("  output: {output}");
    assert!(output.contains("stdio-5521"));

    manager.disconnect("srv-everything").await;
}
