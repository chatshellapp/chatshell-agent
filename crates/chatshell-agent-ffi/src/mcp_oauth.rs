//! MCP OAuth for mobile hosts (`chatshell_agent_core::mcp::oauth`): probe,
//! discovery, client registration, the authorization URL, the browser
//! redirect's code, the code exchange and refresh. The host opens the
//! browser (Custom Tabs, ASWebAuthenticationSession), catches the redirect,
//! and keeps the grant.

use std::future::Future;

use chatshell_agent_core::mcp::oauth;

use crate::RUNTIME;

/// Everything discovery learns about a protected MCP endpoint.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct McpOAuthDiscovery {
    pub resource_metadata_url: String,
    pub authorization_server_url: String,
    pub authorization_endpoint: String,
    pub token_endpoint: String,
    pub registration_endpoint: Option<String>,
    pub scopes: Vec<String>,
    /// The RFC 8707 resource indicator sent with every token request.
    pub resource_uri: String,
}

impl From<oauth::OAuthDiscoveryResult> for McpOAuthDiscovery {
    fn from(d: oauth::OAuthDiscoveryResult) -> Self {
        Self {
            resource_metadata_url: d.resource_metadata_url,
            authorization_server_url: d.authorization_server_url,
            authorization_endpoint: d.authorization_endpoint,
            token_endpoint: d.token_endpoint,
            registration_endpoint: d.registration_endpoint,
            scopes: d.scopes_supported,
            resource_uri: d.resource_uri,
        }
    }
}

impl From<McpOAuthDiscovery> for oauth::OAuthDiscoveryResult {
    fn from(d: McpOAuthDiscovery) -> Self {
        Self {
            resource_metadata_url: d.resource_metadata_url,
            authorization_server_url: d.authorization_server_url,
            authorization_endpoint: d.authorization_endpoint,
            token_endpoint: d.token_endpoint,
            registration_endpoint: d.registration_endpoint,
            scopes_supported: d.scopes,
            resource_uri: d.resource_uri,
        }
    }
}

/// What an endpoint answers without credentials.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum McpOAuthProbe {
    Open,
    NeedsOAuth { discovery: McpOAuthDiscovery },
    Unauthorized,
}

/// The OAuth client this app is at an authorization server.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct McpOAuthClient {
    pub id: String,
    pub secret: Option<String>,
}

/// One sign-in in flight: the URL to open, and what redeems its code.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct McpOAuthAuthorization {
    pub url: String,
    pub state: String,
    pub code_verifier: String,
}

/// Tokens from the code exchange or a refresh. `refresh_token` is absent
/// when a refresh did not rotate it (keep the stored one).
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct McpOAuthTokens {
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub expires_in_secs: Option<u64>,
}

impl From<oauth::OAuthTokens> for McpOAuthTokens {
    fn from(t: oauth::OAuthTokens) -> Self {
        Self {
            access_token: t.access_token,
            refresh_token: t.refresh_token,
            expires_in_secs: t.expires_in_secs,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, uniffi::Error)]
pub enum McpOAuthError {
    #[error("Enter the server's https:// URL.")]
    InvalidEndpoint,
    #[error("{message}")]
    DiscoveryFailed { message: String },
    #[error("{message}")]
    RegistrationFailed { message: String },
    /// The user declined in the browser.
    #[error("sign-in was cancelled")]
    Cancelled,
    #[error("{message}")]
    AuthorizationDenied { message: String },
    /// The redirect does not belong to this sign-in.
    #[error("the sign-in response does not match this sign-in")]
    StateMismatch,
    #[error("{message}")]
    TokenExchangeFailed { message: String },
    /// The server refused the refresh token for good: sign in again.
    #[error("the authorization server rejected the refresh token ({code})")]
    RefreshRejected {
        code: String,
        description: Option<String>,
    },
    /// The refresh failed for now (network, timeout, server error).
    #[error("{message}")]
    RefreshFailed { message: String },
}

async fn on_runtime<T, F>(future: F) -> Result<T, McpOAuthError>
where
    T: Send + 'static,
    F: Future<Output = Result<T, McpOAuthError>> + Send + 'static,
{
    let (tx, rx) = tokio::sync::oneshot::channel();
    RUNTIME.spawn(async move {
        let _ = tx.send(future.await);
    });
    rx.await.unwrap_or_else(|_| {
        Err(McpOAuthError::DiscoveryFailed {
            message: "the request stopped".to_string(),
        })
    })
}

fn headers(headers: std::collections::HashMap<String, String>) -> Vec<(String, String)> {
    headers.into_iter().collect()
}

/// GET the endpoint without credentials; on 401, discover its OAuth setup.
#[uniffi::export]
pub async fn mcp_oauth_probe(
    endpoint: String,
    headers: std::collections::HashMap<String, String>,
) -> Result<McpOAuthProbe, McpOAuthError> {
    on_runtime(async move {
        if url::Url::parse(&endpoint).is_err() {
            return Err(McpOAuthError::InvalidEndpoint);
        }
        let probe = oauth::probe(&reqwest::Client::new(), &endpoint, &self::headers(headers))
            .await
            .map_err(|e| McpOAuthError::DiscoveryFailed {
                message: format!("{e:#}"),
            })?;
        Ok(match probe {
            oauth::Probe::Open => McpOAuthProbe::Open,
            oauth::Probe::NeedsOAuth(discovery) => McpOAuthProbe::NeedsOAuth {
                discovery: discovery.into(),
            },
            oauth::Probe::Unauthorized => McpOAuthProbe::Unauthorized,
        })
    })
    .await
}

/// Find the authorization server for an MCP endpoint (RFC 9728, then RFC
/// 8414 / OIDC).
#[uniffi::export]
pub async fn mcp_oauth_discover(
    endpoint: String,
    headers: std::collections::HashMap<String, String>,
) -> Result<McpOAuthDiscovery, McpOAuthError> {
    on_runtime(async move {
        if url::Url::parse(&endpoint).is_err() {
            return Err(McpOAuthError::InvalidEndpoint);
        }
        oauth::discover_with_headers(&reqwest::Client::new(), &endpoint, &self::headers(headers))
            .await
            .map(Into::into)
            .map_err(|e| McpOAuthError::DiscoveryFailed {
                message: format!("{e:#}"),
            })
    })
    .await
}

/// The client for a sign-in: registered dynamically (RFC 7591) when the
/// server offers it, otherwise `fallback_client_id` as a public client.
#[uniffi::export]
pub async fn mcp_oauth_client(
    discovery: McpOAuthDiscovery,
    redirect_uri: String,
    client_name: String,
    fallback_client_id: String,
) -> Result<McpOAuthClient, McpOAuthError> {
    on_runtime(async move {
        let Some(endpoint) = discovery.registration_endpoint else {
            return Ok(McpOAuthClient {
                id: fallback_client_id,
                secret: None,
            });
        };
        let (id, secret) = oauth::register_client(
            &reqwest::Client::new(),
            &endpoint,
            &redirect_uri,
            &client_name,
        )
        .await
        .map_err(|e| McpOAuthError::RegistrationFailed {
            message: format!("{e:#}"),
        })?;
        Ok(McpOAuthClient { id, secret })
    })
    .await
}

/// The authorization URL to open (PKCE S256, the resource indicator and
/// the discovered scopes), with the state and verifier that redeem it.
#[uniffi::export]
pub fn mcp_oauth_authorization(
    discovery: McpOAuthDiscovery,
    client: McpOAuthClient,
    redirect_uri: String,
) -> Result<McpOAuthAuthorization, McpOAuthError> {
    let state = oauth::start_authorization(
        &discovery.into(),
        &redirect_uri,
        &client.id,
        client.secret.as_deref(),
    )
    .map_err(|e| McpOAuthError::DiscoveryFailed {
        message: format!("{e:#}"),
    })?;
    Ok(McpOAuthAuthorization {
        url: state.auth_url,
        state: state.state,
        code_verifier: state.pkce_verifier,
    })
}

/// The authorization code from the browser's redirect, after checking that
/// it answers this sign-in (`expected_state`).
#[uniffi::export]
pub fn mcp_oauth_code(
    callback_url: String,
    expected_state: String,
) -> Result<String, McpOAuthError> {
    oauth::authorization_code(&callback_url, &expected_state).map_err(|e| match e {
        oauth::CallbackError::Cancelled => McpOAuthError::Cancelled,
        oauth::CallbackError::Denied(message) => McpOAuthError::AuthorizationDenied { message },
        oauth::CallbackError::StateMismatch => McpOAuthError::StateMismatch,
    })
}

/// Redeem the authorization code for tokens.
#[uniffi::export]
pub async fn mcp_oauth_exchange(
    discovery: McpOAuthDiscovery,
    client: McpOAuthClient,
    redirect_uri: String,
    code: String,
    code_verifier: String,
) -> Result<McpOAuthTokens, McpOAuthError> {
    on_runtime(async move {
        oauth::exchange_code(
            &reqwest::Client::new(),
            &discovery.into(),
            &redirect_uri,
            &client.id,
            client.secret.as_deref(),
            &code,
            &code_verifier,
        )
        .await
        .map(Into::into)
        .map_err(|e| McpOAuthError::TokenExchangeFailed {
            message: format!("{e:#}"),
        })
    })
    .await
}

/// Redeem a refresh token as a public client, under a ten-second deadline.
#[uniffi::export]
pub async fn mcp_oauth_refresh(
    token_endpoint: String,
    client_id: String,
    refresh_token: String,
    resource: Option<String>,
) -> Result<McpOAuthTokens, McpOAuthError> {
    on_runtime(async move {
        oauth::refresh_access_token(
            &reqwest::Client::new(),
            &token_endpoint,
            &client_id,
            &refresh_token,
            resource.as_deref(),
        )
        .await
        .map(Into::into)
        .map_err(|e| match e {
            oauth::RefreshError::Rejected { code, description } => {
                McpOAuthError::RefreshRejected { code, description }
            }
            oauth::RefreshError::Transient(message) => McpOAuthError::RefreshFailed { message },
        })
    })
    .await
}

/// The token endpoint of a grant stored without one: one metadata fetch
/// from its issuer under the refresh deadline.
#[uniffi::export]
pub async fn mcp_oauth_token_endpoint(issuer: String) -> Result<String, McpOAuthError> {
    on_runtime(async move {
        oauth::fetch_token_endpoint(&reqwest::Client::new(), &issuer)
            .await
            .map_err(|e| McpOAuthError::DiscoveryFailed {
                message: format!("{e:#}"),
            })
    })
    .await
}

/// The RFC 8707 resource indicator for an endpoint, as sent at sign-in.
#[uniffi::export]
pub fn mcp_oauth_resource_uri(endpoint: String) -> Result<String, McpOAuthError> {
    oauth::resource_uri_for(&endpoint).map_err(|_| McpOAuthError::InvalidEndpoint)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_redirect_maps_to_typed_errors() {
        assert_eq!(
            mcp_oauth_code("x://cb?code=c&state=s".into(), "s".into()),
            Ok("c".to_string())
        );
        assert_eq!(
            mcp_oauth_code("x://cb?error=access_denied".into(), "s".into()),
            Err(McpOAuthError::Cancelled)
        );
        assert_eq!(
            mcp_oauth_code("x://cb?code=c&state=t".into(), "s".into()),
            Err(McpOAuthError::StateMismatch)
        );
        assert!(mcp_oauth_resource_uri("nope".into()).is_err());
    }

    #[test]
    fn a_server_without_registration_gets_the_fallback_client() {
        let discovery = McpOAuthDiscovery {
            resource_metadata_url: "https://r/.well-known/oauth-protected-resource".into(),
            authorization_server_url: "https://as".into(),
            authorization_endpoint: "https://as/authorize".into(),
            token_endpoint: "https://as/token".into(),
            registration_endpoint: None,
            scopes: vec!["read".into()],
            resource_uri: "https://r".into(),
        };
        let client = futures::executor::block_on(mcp_oauth_client(
            discovery.clone(),
            "app.chatshell.android://oauth".into(),
            "ChatShell Android".into(),
            "chatshell-android".into(),
        ))
        .unwrap();
        assert_eq!(client.id, "chatshell-android");

        let authorization =
            mcp_oauth_authorization(discovery, client, "app.chatshell.android://oauth".into())
                .unwrap();
        assert!(authorization.url.starts_with("https://as/authorize?"));
        assert!(authorization.url.contains("scope=read"));
        assert_eq!(authorization.code_verifier.len(), 43);
    }
}
