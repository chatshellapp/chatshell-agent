//! The MCP server editors' view of a row's `config` JSON
//! ([`chatshell_agent_core::mcp::server_config`]): reading it, merging an
//! edit into it, recording an OAuth sign-in or sign-out, and validating a
//! server before it is saved. Stored keys an app does not manage survive.

use std::collections::{BTreeMap, HashMap};

use chatshell_agent_core::mcp::server_config as core;
use chatshell_agent_core::store::models::{McpAuthType, McpTransportType};

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum McpConfigTransport {
    Http,
    Stdio,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum McpConfigAuth {
    None,
    Bearer,
    Oauth,
}

/// The sign-in recorded in `oauth_metadata`.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct McpConfigOAuth {
    pub is_authorized: bool,
    /// Seconds since the epoch.
    pub token_expires_at: Option<f64>,
    /// `None` when absent or empty.
    pub token_endpoint: Option<String>,
    pub client_id: Option<String>,
    pub authorization_server_url: Option<String>,
}

/// What an editor shows of a stored config.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct McpConfigSettings {
    pub transport: McpConfigTransport,
    /// `None` when the config has no `auth_type`.
    pub auth_type: Option<McpConfigAuth>,
    /// `headers` (or the legacy `customHeaders`), string values only.
    pub headers: HashMap<String, String>,
    pub trust_annotations: bool,
    pub prefer_2026_protocol: bool,
    pub oauth: Option<McpConfigOAuth>,
}

/// The fields an editor writes.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct McpConfigEdit {
    pub transport: McpConfigTransport,
    pub auth_type: McpConfigAuth,
    pub headers: HashMap<String, String>,
    pub trust_annotations: bool,
    pub prefer_2026_protocol: bool,
}

/// A completed OAuth sign-in, as recorded in `oauth_metadata`.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct McpConfigGrant {
    pub authorization_server_url: String,
    pub client_id: String,
    pub scopes: Vec<String>,
    /// Seconds since the epoch.
    pub expires_at: Option<i64>,
    pub token_endpoint: Option<String>,
}

/// Why a server cannot be saved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum McpConfigProblem {
    EmptyName,
    InvalidEndpoint,
}

/// The tokens of a stored OAuth grant.
#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct McpGrantTokens {
    pub access_token: String,
    pub refresh_token: Option<String>,
}

impl From<McpConfigTransport> for McpTransportType {
    fn from(t: McpConfigTransport) -> Self {
        match t {
            McpConfigTransport::Http => Self::Http,
            McpConfigTransport::Stdio => Self::Stdio,
        }
    }
}

impl From<McpTransportType> for McpConfigTransport {
    fn from(t: McpTransportType) -> Self {
        match t {
            McpTransportType::Http => Self::Http,
            McpTransportType::Stdio => Self::Stdio,
        }
    }
}

impl From<McpConfigAuth> for McpAuthType {
    fn from(a: McpConfigAuth) -> Self {
        match a {
            McpConfigAuth::None => Self::None,
            McpConfigAuth::Bearer => Self::Bearer,
            McpConfigAuth::Oauth => Self::Oauth,
        }
    }
}

impl From<McpAuthType> for McpConfigAuth {
    fn from(a: McpAuthType) -> Self {
        match a {
            McpAuthType::None => Self::None,
            McpAuthType::Bearer => Self::Bearer,
            McpAuthType::Oauth => Self::Oauth,
        }
    }
}

/// Read a stored config; malformed JSON reads as an empty config.
#[uniffi::export]
pub fn mcp_config_settings(config: Option<String>) -> McpConfigSettings {
    let s = core::read_settings(config.as_deref());
    McpConfigSettings {
        transport: s.transport.into(),
        auth_type: s.auth_type.map(Into::into),
        headers: s.headers.into_iter().collect(),
        trust_annotations: s.trust_annotations,
        prefer_2026_protocol: s.prefer_2026_protocol,
        oauth: s.oauth.map(|o| McpConfigOAuth {
            is_authorized: o.is_authorized,
            token_expires_at: o.token_expires_at,
            token_endpoint: o.token_endpoint,
            client_id: o.client_id,
            authorization_server_url: o.authorization_server_url,
        }),
    }
}

/// The config to store: `stored` with `edit` merged in (sorted keys).
#[uniffi::export]
pub fn mcp_config_merge(stored: Option<String>, edit: McpConfigEdit) -> String {
    core::merge_settings(
        stored.as_deref(),
        &core::McpServerEdit {
            transport: edit.transport.into(),
            auth_type: edit.auth_type.into(),
            headers: edit.headers.into_iter().collect::<BTreeMap<_, _>>(),
            trust_annotations: edit.trust_annotations,
            prefer_2026_protocol: edit.prefer_2026_protocol,
        },
    )
}

/// Record a completed OAuth sign-in (`auth_type` becomes OAuth).
#[uniffi::export]
pub fn mcp_config_with_oauth_grant(stored: Option<String>, grant: McpConfigGrant) -> String {
    core::with_oauth_grant(
        stored.as_deref(),
        &core::OAuthGrantRecord {
            authorization_server_url: grant.authorization_server_url,
            client_id: grant.client_id,
            scopes: grant.scopes,
            expires_at: grant.expires_at,
            token_endpoint: grant.token_endpoint,
        },
    )
}

/// Keep the client registration, drop the authorization.
#[uniffi::export]
pub fn mcp_config_with_oauth_sign_out(stored: Option<String>) -> String {
    core::with_oauth_sign_out(stored.as_deref())
}

/// The access and refresh tokens of a stored OAuth grant JSON.
#[uniffi::export]
pub fn mcp_grant_tokens(grant_json: String) -> Option<McpGrantTokens> {
    core::oauth_tokens(&grant_json).map(|(access_token, refresh_token)| McpGrantTokens {
        access_token,
        refresh_token,
    })
}

/// The first thing that blocks saving a server, if any.
#[uniffi::export]
pub fn mcp_config_problem(
    name: String,
    endpoint: String,
    transport: McpConfigTransport,
) -> Option<McpConfigProblem> {
    core::validate_server(&name, &endpoint, transport.into()).map(|p| match p {
        core::McpServerProblem::EmptyName => McpConfigProblem::EmptyName,
        core::McpServerProblem::InvalidEndpoint => McpConfigProblem::InvalidEndpoint,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edit_round_trips_through_the_config() {
        let merged = mcp_config_merge(
            Some(r#"{"cwd":"/tmp"}"#.into()),
            McpConfigEdit {
                transport: McpConfigTransport::Http,
                auth_type: McpConfigAuth::Bearer,
                headers: HashMap::from([("X".into(), "1".into())]),
                trust_annotations: true,
                prefer_2026_protocol: false,
            },
        );
        let settings = mcp_config_settings(Some(merged.clone()));
        assert_eq!(settings.auth_type, Some(McpConfigAuth::Bearer));
        assert_eq!(settings.headers.get("X").map(String::as_str), Some("1"));
        assert!(settings.trust_annotations);
        assert!(merged.contains(r#""cwd":"/tmp""#));
        assert_eq!(
            mcp_config_problem("".into(), "x".into(), McpConfigTransport::Http),
            Some(McpConfigProblem::EmptyName)
        );
    }
}
