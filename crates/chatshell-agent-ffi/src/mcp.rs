//! MCP over HTTP outside a turn: the settings connection test and the
//! elicitation bridge. Turns reach servers through `McpManager`.

use super::*;
use chatshell_agent_core as core;

// ---------------------------------------------------------------------------
// MCP HTTP transport. rmcp requires a tokio runtime, so async operations are
// spawned on RUNTIME and results are returned via oneshot channels. The Swift
// caller sees async functions; the actual work runs on the tokio runtime.
//
// Errors carry the full anyhow chain (`{:#}`), not just the outermost
// context: the Swift side classifies auth failures (HTTP 401, "Auth
// required") by message, and those details live in the inner causes.
// ---------------------------------------------------------------------------

/// What a server asks the user for during a call (FR-12).
#[derive(Debug, Clone, uniffi::Enum)]
pub enum McpElicitation {
    /// A form; `schema_json` is the requested JSON Schema (an object with
    /// primitive-typed properties).
    Form {
        message: String,
        schema_json: String,
    },
    /// A page to open in the browser, only on the user's action.
    Url { message: String, url: String },
}

/// The user's answer to an elicitation.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum McpElicitationReply {
    /// Form submitted (`content_json` is the answer object) or link
    /// opened (`None`). The core validates and scans the content.
    Accept {
        content_json: Option<String>,
    },
    Decline,
    Cancel,
}

/// Hands one elicitation answer back to the waiting call. Answering twice,
/// or after the request was dismissed, does nothing.
#[derive(uniffi::Object)]
pub struct McpElicitationResponder {
    sender: parking_lot::Mutex<Option<tokio::sync::oneshot::Sender<McpElicitationReply>>>,
}

#[uniffi::export]
impl McpElicitationResponder {
    pub fn respond(&self, reply: McpElicitationReply) {
        if let Some(sender) = self.sender.lock().take() {
            let _ = sender.send(reply);
        }
    }
}

/// The client's elicitation dialog. `elicit` must return promptly (show
/// the dialog and keep `responder`); the user's answer goes through
/// `responder.respond`. Never answered automatically: the core declines
/// after a timeout or when the server cancels, and then calls `dismiss`
/// so the dialog closes.
#[uniffi::export(with_foreign)]
pub trait McpElicitationHandler: Send + Sync {
    fn elicit(
        &self,
        request_id: String,
        server_name: String,
        request: McpElicitation,
        responder: Arc<McpElicitationResponder>,
    );
    /// The request ended without an answer; close its dialog.
    fn dismiss(&self, request_id: String);
}

struct ForeignElicitation(Arc<dyn McpElicitationHandler>);

impl chatshell_agent_core::mcp::McpElicitationPrompter for ForeignElicitation {
    fn prompt(
        &self,
        server: String,
        request: chatshell_agent_core::mcp::McpElicitationRequest,
        dismissed: CancellationToken,
    ) -> futures::future::BoxFuture<'static, chatshell_agent_core::mcp::McpElicitationAnswer> {
        use chatshell_agent_core::mcp::{McpElicitationAnswer, McpElicitationRequest};
        let handler = self.0.clone();
        let request_id = uuid::Uuid::now_v7().to_string();
        let request = match request {
            McpElicitationRequest::Form { message, schema } => McpElicitation::Form {
                message,
                schema_json: schema.to_string(),
            },
            McpElicitationRequest::Url { message, url } => McpElicitation::Url { message, url },
        };
        let (sender, receiver) = tokio::sync::oneshot::channel();
        let responder = Arc::new(McpElicitationResponder {
            sender: parking_lot::Mutex::new(Some(sender)),
        });
        handler.elicit(request_id.clone(), server, request, responder);
        Box::pin(async move {
            tokio::select! {
                reply = receiver => match reply {
                    Ok(McpElicitationReply::Accept { content_json }) => McpElicitationAnswer::Accept(
                        content_json
                            .and_then(|json| serde_json::from_str(&json).ok())
                            .unwrap_or(serde_json::Value::Null),
                    ),
                    Ok(McpElicitationReply::Cancel) => McpElicitationAnswer::Cancel,
                    Ok(McpElicitationReply::Decline) | Err(_) => McpElicitationAnswer::Decline,
                },
                _ = dismissed.cancelled() => {
                    handler.dismiss(request_id);
                    McpElicitationAnswer::Decline
                }
            }
        })
    }
}

/// `handler` as core's elicitation prompter.
pub(crate) fn elicitation_prompter(
    handler: Arc<dyn McpElicitationHandler>,
) -> Arc<dyn chatshell_agent_core::mcp::McpElicitationPrompter> {
    Arc::new(ForeignElicitation(handler))
}

/// Connect to the server `config` describes, list its tools and
/// disconnect: the settings screens' "Test" button. The handshake is the one
/// a chat makes (token, headers, protocol preference). Errors carry the full
/// cause chain so the app can tell an auth failure from an unreachable host.
#[uniffi::export]
pub async fn test_mcp_server(config: McpHttpConfig) -> Result<Vec<McpToolInfo>, AgentError> {
    let (tx, rx) = tokio::sync::oneshot::channel();
    let config: core::McpHttpConfig = config.into();
    RUNTIME.spawn(async move {
        let _ = tx.send(core::mcp::test_http_server(&config).await);
    });
    rx.await
        .map_err(|e| AgentError::Provider {
            message: e.to_string(),
        })?
        .map(|tools| tools.into_iter().map(Into::into).collect())
        .map_err(|e| AgentError::Provider {
            message: format!("{e:#}"),
        })
}

#[cfg(test)]
mod elicitation_tests {
    use super::*;
    use chatshell_agent_core::mcp::{
        McpElicitationAnswer, McpElicitationPrompter, McpElicitationRequest,
    };

    /// Answers immediately with `reply`, or keeps the responder unanswered.
    struct Scripted {
        reply: Option<McpElicitationReply>,
        dismissed: parking_lot::Mutex<Vec<String>>,
        held: parking_lot::Mutex<Vec<Arc<McpElicitationResponder>>>,
    }

    impl McpElicitationHandler for Scripted {
        fn elicit(
            &self,
            _request_id: String,
            server_name: String,
            request: McpElicitation,
            responder: Arc<McpElicitationResponder>,
        ) {
            assert_eq!(server_name, "srv");
            assert!(matches!(request, McpElicitation::Form { .. }));
            match &self.reply {
                Some(reply) => responder.respond(reply.clone()),
                None => self.held.lock().push(responder),
            }
        }
        fn dismiss(&self, request_id: String) {
            self.dismissed.lock().push(request_id);
        }
    }

    fn scripted(reply: Option<McpElicitationReply>) -> Arc<Scripted> {
        Arc::new(Scripted {
            reply,
            dismissed: Default::default(),
            held: Default::default(),
        })
    }

    fn form() -> McpElicitationRequest {
        McpElicitationRequest::Form {
            message: "Name?".into(),
            schema: serde_json::json!({"type": "object"}),
        }
    }

    #[tokio::test]
    async fn accepted_json_reaches_the_core() {
        let handler = scripted(Some(McpElicitationReply::Accept {
            content_json: Some(r#"{"name":"Ada"}"#.into()),
        }));
        let answer = ForeignElicitation(handler)
            .prompt("srv".into(), form(), CancellationToken::new())
            .await;
        assert_eq!(
            answer,
            McpElicitationAnswer::Accept(serde_json::json!({"name": "Ada"}))
        );
    }

    #[tokio::test]
    async fn dismissal_declines_and_closes_the_dialog() {
        let handler = scripted(None);
        let token = CancellationToken::new();
        token.cancel();
        let answer = ForeignElicitation(handler.clone())
            .prompt("srv".into(), form(), token)
            .await;
        assert_eq!(answer, McpElicitationAnswer::Decline);
        assert_eq!(handler.dismissed.lock().len(), 1);
        // A late answer is ignored.
        handler.held.lock()[0].respond(McpElicitationReply::Cancel);
    }

    #[tokio::test]
    async fn a_dropped_responder_declines() {
        let handler = scripted(None);
        let ask = ForeignElicitation(handler.clone()).prompt(
            "srv".into(),
            form(),
            CancellationToken::new(),
        );
        handler.held.lock().clear();
        assert_eq!(ask.await, McpElicitationAnswer::Decline);
    }
}
