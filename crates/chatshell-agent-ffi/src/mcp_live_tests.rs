//! Live check of server icons and the settings overview against a real
//! remote MCP server. Skipped unless `CHATSHELL_MCP_LIVE_URL` names one:
//!
//! ```sh
//! CHATSHELL_MCP_LIVE_URL=https://mcp.context7.com/mcp \
//!   cargo test -p chatshell-agent-ffi --lib mcp_live -- --ignored --nocapture
//! ```

use std::sync::Arc;
use std::time::Duration;

use base64::Engine;

use crate::mcp_manager::{
    McpManager, McpSealError, McpServerIconListener, McpServerState, McpTokenSealer,
};
use crate::store::{StoredTool, open_chat_shell_store};

struct PlainSealer;
impl McpTokenSealer for PlainSealer {
    fn seal_token(&self, plaintext: String) -> Result<String, McpSealError> {
        Ok(plaintext)
    }
    fn open_token(&self, sealed: String) -> Result<String, McpSealError> {
        Ok(sealed)
    }
}

struct IconSignal(tokio::sync::mpsc::UnboundedSender<String>);
impl McpServerIconListener for IconSignal {
    fn icon_changed(&self, server_id: String) {
        let _ = self.0.send(server_id);
    }
}

#[tokio::test]
#[ignore = "network: set CHATSHELL_MCP_LIVE_URL"]
async fn mcp_live_server_icon_and_overview() {
    let Ok(url) = std::env::var("CHATSHELL_MCP_LIVE_URL") else {
        eprintln!("CHATSHELL_MCP_LIVE_URL not set; skipping");
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let store = open_chat_shell_store(dir.path().join("app.db").to_string_lossy().into()).unwrap();
    let manager = McpManager::new(
        store.clone(),
        Arc::new(PlainSealer),
        None,
        dir.path().join("mcp-tools").to_string_lossy().into_owned(),
    );
    let icon_dir = dir.path().join("mcp-icons");
    manager.set_icon_cache_dir(icon_dir.to_string_lossy().into_owned());
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    manager.set_icon_listener(Arc::new(IconSignal(tx)));

    let now = "2026-12-21T00:00:00Z".to_string();
    store
        .put_mcp_tool(StoredTool {
            id: "srv-live".into(),
            name: "Live Server".into(),
            tool_type: "mcp".into(),
            endpoint: Some(url.clone()),
            config: Some(r#"{"transport":"http"}"#.into()),
            description: None,
            is_enabled: Some(true),
            auth_token: None,
            created_at: now.clone(),
            updated_at: now,
        })
        .unwrap();

    let overview = manager.inspect("srv-live".into()).await;
    assert_eq!(
        overview.state,
        McpServerState::Connected,
        "{:?}",
        overview.error
    );
    eprintln!(
        "{url}: {} tools, {} resources, {} templates, {} prompts",
        overview.tools.len(),
        overview.resources.len(),
        overview.templates.len(),
        overview.prompts.len()
    );
    for tool in &overview.tools {
        eprintln!("  tool {}", tool.name);
    }
    for resource in &overview.resources {
        eprintln!("  resource {} <{}>", resource.name, resource.uri);
    }
    for template in &overview.templates {
        eprintln!("  template {} <{}>", template.name, template.uri_template);
    }
    for prompt in &overview.prompts {
        let args: Vec<_> = prompt.arguments.iter().map(|a| a.name.as_str()).collect();
        eprintln!("  prompt {} ({})", prompt.name, args.join(", "));
    }
    assert!(!overview.tools.is_empty());

    let reported = tokio::time::timeout(Duration::from_secs(20), rx.recv())
        .await
        .expect("icon reported within 20 s")
        .unwrap();
    assert_eq!(reported, "srv-live");

    let icons = manager.server_icons().await;
    assert_eq!(icons.len(), 1);
    let icon = &icons[0];
    assert_eq!(icon.server_key, "Live-Server");
    let (mime, payload) = icon
        .data_url
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(";base64,"))
        .unwrap();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(payload)
        .unwrap();
    eprintln!("icon: {mime}, {} bytes", bytes.len());
    assert_ne!(mime, "image/svg+xml", "phones get a raster image");
    if mime == "image/png" {
        assert!(bytes.starts_with(b"\x89PNG\r\n\x1a\n"));
    }
    let preview = dir.path().join("icon.png");
    std::fs::write(&preview, &bytes).unwrap();
    if let Ok(keep) = std::env::var("CHATSHELL_MCP_LIVE_ICON_OUT") {
        std::fs::write(&keep, &bytes).unwrap();
        eprintln!("icon written to {keep}");
    }

    // The resolved icon is cached on disk for the next launch.
    assert!(icon_dir.join("srv-live.json").exists());

    // A call on the server finds the icon by its key.
    let key = crate::process_model::mcp_call_server_key(
        "mcp_tool_use".into(),
        Some(r#"{"server":"Live Server","tool":"x"}"#.into()),
    );
    assert_eq!(key.as_deref(), Some(icon.server_key.as_str()));
}
