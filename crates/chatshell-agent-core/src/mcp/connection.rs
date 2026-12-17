//! MCP HTTP transport construction, shared by the connection manager and
//! the settings screens' connection test.

use std::collections::HashMap;

use anyhow::{Context, Result};
use rmcp::RoleClient;
use rmcp::service::RunningService;
use rmcp::transport::streamable_http_client::{
    StreamableHttpClientTransport, StreamableHttpClientTransportConfig,
};

use super::handler::ChatShellClientHandler;
use super::listing::list_all_tools_bounded;
use super::types::McpToolInfo;

/// A running MCP client session with ChatShell's notification handler.
pub type McpClientService = RunningService<RoleClient, ChatShellClientHandler>;

/// Configuration for connecting to an MCP server via HTTP.
pub struct McpHttpConfig {
    pub endpoint: String,
    /// Bearer token for the `Authorization` header. The caller is responsible
    /// for obtaining this (plaintext, keychain, OAuth, etc.).
    pub auth_token: Option<String>,
    /// Additional HTTP headers to send with every request.
    pub custom_headers: HashMap<String, String>,
    /// Handshake (FR-16): legacy `initialize` unless the user opted this
    /// server into the 2026-07-28 revision.
    pub protocol: super::handler::McpProtocolMode,
}

/// Connect to the server `config` describes, list its tools and
/// disconnect: the settings screens' "Test" button. The handshake is the
/// one a chat makes (same token, headers and protocol), so a passing test
/// means a turn can reach the server.
pub async fn test_http_server(config: &McpHttpConfig) -> Result<Vec<McpToolInfo>> {
    tracing::info!("Testing MCP server over HTTP: {}", config.endpoint);
    let handler = ChatShellClientHandler::new(&config.endpoint, None)
        .with_client_version(env!("CARGO_PKG_VERSION"));
    let running_service = connect_http_service(config, handler).await?;
    let tools = list_all_tools_bounded(running_service.peer(), &config.endpoint).await;
    let _ = running_service.cancel().await;
    Ok(tools?.iter().map(McpToolInfo::from_tool).collect())
}

/// Establish a Streamable HTTP MCP session and return the raw running
/// service. This is the shared transport-construction layer: the
/// connection manager and [`test_http_server`] both use it, so every app
/// builds identical clients, headers, auth, and client identity.
pub async fn connect_http_service(
    config: &McpHttpConfig,
    handler: ChatShellClientHandler,
) -> Result<McpClientService> {
    let http_client = if config.custom_headers.is_empty() {
        reqwest::Client::new()
    } else {
        let mut header_map = reqwest::header::HeaderMap::new();
        for (k, v) in &config.custom_headers {
            if let (Ok(name), Ok(val)) = (
                reqwest::header::HeaderName::from_bytes(k.as_bytes()),
                reqwest::header::HeaderValue::from_str(v),
            ) {
                header_map.insert(name, val);
            }
        }
        reqwest::Client::builder()
            .default_headers(header_map)
            .build()
            .context("Failed to build HTTP client with custom headers")?
    };

    let mut transport_config =
        StreamableHttpClientTransportConfig::with_uri(config.endpoint.clone());
    if let Some(token) = &config.auth_token {
        transport_config = transport_config.auth_header(token.clone());
    }

    let transport = StreamableHttpClientTransport::with_client(http_client, transport_config);

    let running_service = super::handler::serve_client(handler, transport, config.protocol)
        .await
        .context("Failed to connect to MCP server via HTTP")?;
    super::handler::prepare_client_peer(running_service.peer()).await;
    super::handler::start_subscriptions(&running_service).await;

    Ok(running_service)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// A minimal Streamable HTTP MCP server answering with plain JSON.
    /// Returns its endpoint and the request heads it has seen.
    async fn scripted_server() -> (String, Arc<Mutex<Vec<String>>>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/mcp", listener.local_addr().unwrap());
        let heads: Arc<Mutex<Vec<String>>> = Arc::default();
        let seen = heads.clone();
        tokio::spawn(async move {
            while let Ok((mut socket, _)) = listener.accept().await {
                let seen = seen.clone();
                tokio::spawn(async move {
                    loop {
                        let mut buf = Vec::new();
                        let mut chunk = [0u8; 8192];
                        let (head, body) = loop {
                            let n = socket.read(&mut chunk).await.unwrap_or(0);
                            if n == 0 {
                                return;
                            }
                            buf.extend_from_slice(&chunk[..n]);
                            let text = String::from_utf8_lossy(&buf).to_string();
                            if let Some(split) = text.find("\r\n\r\n") {
                                let head = text[..split].to_string();
                                let length = head
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        k.eq_ignore_ascii_case("content-length")
                                            .then(|| v.trim().parse::<usize>().ok())?
                                    })
                                    .unwrap_or(0);
                                if buf.len() >= split + 4 + length {
                                    let body = text[split + 4..split + 4 + length].to_string();
                                    break (head, body);
                                }
                            }
                        };
                        seen.lock().unwrap().push(head.clone());
                        let request: serde_json::Value =
                            serde_json::from_str(&body).unwrap_or_default();
                        let reply = match request["method"].as_str() {
                            _ if !head.starts_with("POST") => None,
                            Some("initialize") => Some(serde_json::json!({
                                "protocolVersion": "2025-06-18",
                                "capabilities": {"tools": {}},
                                "serverInfo": {"name": "scripted", "version": "1"}
                            })),
                            Some("tools/list") => Some(serde_json::json!({"tools": [
                                {"name": "alpha", "inputSchema": {"type": "object"}},
                                {"name": "beta", "description": "b", "inputSchema": {"type": "object"}}
                            ]})),
                            Some(_) if request.get("id").is_some() => Some(serde_json::json!({})),
                            _ => None,
                        };
                        let response = match (head.starts_with("POST"), reply) {
                            (true, Some(result)) => {
                                let body = serde_json::json!({
                                    "jsonrpc": "2.0", "id": request["id"], "result": result
                                })
                                .to_string();
                                format!(
                                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                                    body.len()
                                )
                            }
                            (true, None) => {
                                "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n".into()
                            }
                            (false, _) => {
                                "HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n"
                                    .into()
                            }
                        };
                        if socket.write_all(response.as_bytes()).await.is_err() {
                            return;
                        }
                    }
                });
            }
        });
        (endpoint, heads)
    }

    #[tokio::test]
    async fn test_http_server_lists_tools_with_the_configured_auth_and_headers() {
        let (endpoint, heads) = scripted_server().await;
        let config = McpHttpConfig {
            endpoint,
            auth_token: Some("secret-token".into()),
            custom_headers: HashMap::from([("X-Team".to_string(), "blue".to_string())]),
            protocol: super::super::McpProtocolMode::Legacy,
        };
        let tools = test_http_server(&config).await.unwrap();
        let names: Vec<_> = tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, ["alpha", "beta"]);
        assert_eq!(tools[1].description.as_deref(), Some("b"));

        let heads = heads.lock().unwrap().join("\n").to_ascii_lowercase();
        assert!(
            heads.contains("authorization: bearer secret-token"),
            "{heads}"
        );
        assert!(heads.contains("x-team: blue"), "{heads}");
    }

    #[tokio::test]
    async fn test_http_server_reports_an_unreachable_server() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/mcp", listener.local_addr().unwrap());
        drop(listener);
        let config = McpHttpConfig {
            endpoint,
            auth_token: None,
            custom_headers: HashMap::new(),
            protocol: super::super::McpProtocolMode::Legacy,
        };
        assert!(test_http_server(&config).await.is_err());
    }
}
