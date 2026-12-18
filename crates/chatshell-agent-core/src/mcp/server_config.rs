//! The `config` JSON of an MCP server row (`tools` with `type = 'mcp'`) as
//! the server editors read and write it, shared by iOS and Android.
//!
//! Edits merge into the stored JSON, so keys an app does not manage (STDIO
//! settings, timeouts, OAuth metadata) survive them. The canonical keys are
//! [`McpConfig`](crate::store::models::McpConfig)'s; output keys are sorted
//! so every app writes the same text.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use crate::store::models::{McpAuthType, McpTransportType};

/// The name an early Android build wrote for `headers`.
const LEGACY_HEADERS_KEY: &str = "customHeaders";

/// The sign-in recorded in `oauth_metadata`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OAuthState {
    pub is_authorized: bool,
    /// Seconds since the epoch.
    pub token_expires_at: Option<f64>,
    pub token_endpoint: Option<String>,
    pub client_id: Option<String>,
    pub authorization_server_url: Option<String>,
}

/// What the server editors show of a stored config.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct McpServerSettings {
    pub transport: McpTransportType,
    /// `None` when the config has no `auth_type` (Android tells a legacy
    /// plaintext bearer row by it).
    pub auth_type: Option<McpAuthType>,
    pub headers: BTreeMap<String, String>,
    pub trust_annotations: bool,
    pub prefer_2026_protocol: bool,
    pub oauth: Option<OAuthState>,
}

/// The fields an editor writes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct McpServerEdit {
    pub transport: McpTransportType,
    pub auth_type: McpAuthType,
    pub headers: BTreeMap<String, String>,
    pub trust_annotations: bool,
    pub prefer_2026_protocol: bool,
}

/// A completed OAuth sign-in, as recorded in `oauth_metadata`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OAuthGrantRecord {
    pub authorization_server_url: String,
    pub client_id: String,
    pub scopes: Vec<String>,
    /// Seconds since the epoch.
    pub expires_at: Option<i64>,
    pub token_endpoint: Option<String>,
}

/// Why a server cannot be saved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpServerProblem {
    EmptyName,
    InvalidEndpoint,
}

fn parse(config: Option<&str>) -> Map<String, Value> {
    config
        .and_then(|json| serde_json::from_str::<Value>(json).ok())
        .and_then(|value| match value {
            Value::Object(map) => Some(map),
            _ => None,
        })
        .unwrap_or_default()
}

/// The JSON text of `map` with its keys sorted, at every level.
fn sorted_json(map: Map<String, Value>) -> String {
    fn sort(value: Value) -> Value {
        match value {
            Value::Object(map) => {
                let sorted: BTreeMap<String, Value> =
                    map.into_iter().map(|(k, v)| (k, sort(v))).collect();
                Value::Object(sorted.into_iter().collect())
            }
            Value::Array(items) => Value::Array(items.into_iter().map(sort).collect()),
            other => other,
        }
    }
    sort(Value::Object(map)).to_string()
}

fn string(map: &Map<String, Value>, key: &str) -> Option<String> {
    map.get(key).and_then(Value::as_str).map(str::to_string)
}

fn flag(map: &Map<String, Value>, key: &str) -> bool {
    map.get(key).and_then(Value::as_bool).unwrap_or(false)
}

fn string_map(value: Option<&Value>) -> BTreeMap<String, String> {
    value
        .and_then(Value::as_object)
        .map(|map| {
            map.iter()
                .filter_map(|(name, value)| Some((name.clone(), value.as_str()?.to_string())))
                .collect()
        })
        .unwrap_or_default()
}

fn transport_name(transport: McpTransportType) -> &'static str {
    match transport {
        McpTransportType::Http => "http",
        McpTransportType::Stdio => "stdio",
    }
}

fn auth_name(auth: McpAuthType) -> &'static str {
    match auth {
        McpAuthType::None => "none",
        McpAuthType::Bearer => "bearer",
        McpAuthType::Oauth => "oauth",
    }
}

fn parse_transport(name: Option<&str>) -> McpTransportType {
    match name {
        Some("stdio") => McpTransportType::Stdio,
        _ => McpTransportType::Http,
    }
}

fn parse_auth(name: &str) -> McpAuthType {
    match name {
        "bearer" => McpAuthType::Bearer,
        "oauth" => McpAuthType::Oauth,
        _ => McpAuthType::None,
    }
}

/// Read a stored config. Malformed JSON reads as an empty config.
pub fn read_settings(config: Option<&str>) -> McpServerSettings {
    let map = parse(config);
    let oauth = map
        .get("oauth_metadata")
        .and_then(Value::as_object)
        .map(|meta| OAuthState {
            is_authorized: flag(meta, "is_authorized"),
            token_expires_at: meta.get("token_expires_at").and_then(Value::as_f64),
            token_endpoint: string(meta, "token_endpoint").filter(|s| !s.is_empty()),
            client_id: string(meta, "client_id"),
            authorization_server_url: string(meta, "authorization_server_url"),
        });
    McpServerSettings {
        transport: parse_transport(map.get("transport").and_then(Value::as_str)),
        auth_type: map
            .get("auth_type")
            .map(|v| parse_auth(v.as_str().unwrap_or(""))),
        headers: string_map(map.get("headers").or_else(|| map.get(LEGACY_HEADERS_KEY))),
        trust_annotations: flag(&map, "trust_annotations"),
        prefer_2026_protocol: flag(&map, "prefer_2026_protocol"),
        oauth,
    }
}

/// The config to store: `stored` with `edit` merged in. `headers` is left
/// out when empty and the two flags appear only when set.
pub fn merge_settings(stored: Option<&str>, edit: &McpServerEdit) -> String {
    let mut map = parse(stored);
    map.remove(LEGACY_HEADERS_KEY);
    map.insert(
        "transport".into(),
        Value::from(transport_name(edit.transport)),
    );
    map.insert("auth_type".into(), Value::from(auth_name(edit.auth_type)));
    if edit.headers.is_empty() {
        map.remove("headers");
    } else {
        let headers: Map<String, Value> = edit
            .headers
            .iter()
            .map(|(k, v)| (k.clone(), Value::from(v.as_str())))
            .collect();
        map.insert("headers".into(), Value::Object(headers));
    }
    for (key, on) in [
        ("trust_annotations", edit.trust_annotations),
        ("prefer_2026_protocol", edit.prefer_2026_protocol),
    ] {
        if on {
            map.insert(key.into(), Value::Bool(true));
        } else {
            map.remove(key);
        }
    }
    sorted_json(map)
}

/// Record a completed sign-in: `auth_type` becomes OAuth and
/// `oauth_metadata` describes the grant. Pair with the grant's token JSON
/// as the stored token.
pub fn with_oauth_grant(stored: Option<&str>, grant: &OAuthGrantRecord) -> String {
    let mut map = parse(stored);
    let mut meta = Map::new();
    meta.insert(
        "authorization_server_url".into(),
        Value::from(grant.authorization_server_url.as_str()),
    );
    meta.insert("client_id".into(), Value::from(grant.client_id.as_str()));
    meta.insert("is_authorized".into(), Value::Bool(true));
    meta.insert(
        "scopes".into(),
        Value::Array(
            grant
                .scopes
                .iter()
                .map(|s| Value::from(s.as_str()))
                .collect(),
        ),
    );
    if let Some(expires_at) = grant.expires_at {
        meta.insert("token_expires_at".into(), Value::from(expires_at));
    }
    if let Some(endpoint) = &grant.token_endpoint {
        meta.insert("token_endpoint".into(), Value::from(endpoint.as_str()));
    }
    map.insert("auth_type".into(), Value::from("oauth"));
    map.insert("oauth_metadata".into(), Value::Object(meta));
    sorted_json(map)
}

/// Desktop's `revoke_mcp_oauth`: keep the client registration, drop the
/// authorization. Without OAuth metadata the config is unchanged. Pair with
/// clearing the stored token.
pub fn with_oauth_sign_out(stored: Option<&str>) -> String {
    let mut map = parse(stored);
    if let Some(Value::Object(meta)) = map.get_mut("oauth_metadata") {
        meta.insert("is_authorized".into(), Value::Bool(false));
        meta.remove("token_expires_at");
    }
    sorted_json(map)
}

/// The access and refresh tokens of a stored OAuth grant JSON.
pub fn oauth_tokens(grant_json: &str) -> Option<(String, Option<String>)> {
    let value: Value = serde_json::from_str(grant_json).ok()?;
    let access = value
        .get("access_token")?
        .as_str()
        .filter(|s| !s.is_empty())?;
    let refresh = value
        .get("refresh_token")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    Some((access.to_string(), refresh))
}

/// An http or https URL with a host.
pub fn is_http_endpoint(endpoint: &str) -> bool {
    url::Url::parse(endpoint.trim()).is_ok_and(|url| {
        matches!(url.scheme(), "http" | "https") && url.host_str().is_some_and(|h| !h.is_empty())
    })
}

/// The first thing that blocks saving a server, in the order the editors
/// check it.
pub fn validate_server(
    name: &str,
    endpoint: &str,
    transport: McpTransportType,
) -> Option<McpServerProblem> {
    if name.trim().is_empty() {
        Some(McpServerProblem::EmptyName)
    } else if transport == McpTransportType::Http && !is_http_endpoint(endpoint) {
        Some(McpServerProblem::InvalidEndpoint)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_canonical_and_legacy_keys() {
        let settings = read_settings(Some(
            r#"{"transport":"http","auth_type":"bearer","customHeaders":{"X-A":"1","bad":2},
                "trust_annotations":true,"oauth_metadata":{"is_authorized":true,
                "token_expires_at":1700000000,"token_endpoint":"","client_id":"c"}}"#,
        ));
        assert_eq!(settings.transport, McpTransportType::Http);
        assert_eq!(settings.auth_type, Some(McpAuthType::Bearer));
        assert_eq!(settings.headers.get("X-A").map(String::as_str), Some("1"));
        assert_eq!(settings.headers.len(), 1);
        assert!(settings.trust_annotations);
        assert!(!settings.prefer_2026_protocol);
        let oauth = settings.oauth.unwrap();
        assert!(oauth.is_authorized);
        assert_eq!(oauth.token_expires_at, Some(1_700_000_000.0));
        assert_eq!(oauth.token_endpoint, None, "empty endpoint reads as none");
        assert_eq!(oauth.client_id.as_deref(), Some("c"));
    }

    #[test]
    fn missing_or_malformed_config_reads_as_defaults() {
        assert_eq!(read_settings(None), McpServerSettings::default());
        assert_eq!(
            read_settings(Some("{not json")),
            McpServerSettings::default()
        );
        assert_eq!(read_settings(Some("{}")).auth_type, None);
        assert_eq!(
            read_settings(Some(r#"{"transport":"stdio"}"#)).transport,
            McpTransportType::Stdio
        );
    }

    #[test]
    fn merge_keeps_unmanaged_keys_and_sorts() {
        let stored = r#"{"tool_call_timeout_secs":5,"customHeaders":{"Old":"x"},
            "trust_annotations":true,"oauth_metadata":{"is_authorized":true,"client_id":"c"}}"#;
        let merged = merge_settings(
            Some(stored),
            &McpServerEdit {
                transport: McpTransportType::Http,
                auth_type: McpAuthType::Bearer,
                headers: BTreeMap::from([("B".into(), "2".into()), ("A".into(), "1".into())]),
                trust_annotations: false,
                prefer_2026_protocol: true,
            },
        );
        assert_eq!(
            merged,
            r#"{"auth_type":"bearer","headers":{"A":"1","B":"2"},"oauth_metadata":{"client_id":"c","is_authorized":true},"prefer_2026_protocol":true,"tool_call_timeout_secs":5,"transport":"http"}"#
        );
        let cleared = merge_settings(Some(&merged), &McpServerEdit::default());
        assert!(!cleared.contains("headers"));
        assert!(!cleared.contains("prefer_2026_protocol"));
        assert!(cleared.contains(r#""auth_type":"none""#));
    }

    #[test]
    fn oauth_grant_and_sign_out() {
        let signed_in = with_oauth_grant(
            Some(r#"{"transport":"http","auth_type":"none"}"#),
            &OAuthGrantRecord {
                authorization_server_url: "https://auth.example".into(),
                client_id: "client".into(),
                scopes: vec!["read".into()],
                expires_at: Some(42),
                token_endpoint: Some("https://auth.example/token".into()),
            },
        );
        let settings = read_settings(Some(&signed_in));
        assert_eq!(settings.auth_type, Some(McpAuthType::Oauth));
        let oauth = settings.oauth.clone().unwrap();
        assert!(oauth.is_authorized);
        assert_eq!(oauth.token_expires_at, Some(42.0));
        assert_eq!(
            oauth.token_endpoint.as_deref(),
            Some("https://auth.example/token")
        );

        let signed_out = with_oauth_sign_out(Some(&signed_in));
        let oauth = read_settings(Some(&signed_out)).oauth.unwrap();
        assert!(!oauth.is_authorized);
        assert_eq!(oauth.token_expires_at, None);
        assert_eq!(
            oauth.client_id.as_deref(),
            Some("client"),
            "registration kept"
        );

        let plain = r#"{"auth_type":"none","transport":"http"}"#;
        assert_eq!(with_oauth_sign_out(Some(plain)), plain);
    }

    #[test]
    fn tokens_from_grant_json() {
        assert_eq!(
            oauth_tokens(r#"{"access_token":"a","refresh_token":"r"}"#),
            Some(("a".into(), Some("r".into())))
        );
        assert_eq!(
            oauth_tokens(r#"{"access_token":"a","refresh_token":""}"#),
            Some(("a".into(), None))
        );
        assert_eq!(oauth_tokens(r#"{"access_token":""}"#), None);
        assert_eq!(oauth_tokens("plain-token"), None);
    }

    #[test]
    fn validation_order() {
        let http = McpTransportType::Http;
        assert_eq!(
            validate_server(" ", "nope", http),
            Some(McpServerProblem::EmptyName)
        );
        assert_eq!(
            validate_server("A", "ftp://x", http),
            Some(McpServerProblem::InvalidEndpoint)
        );
        assert_eq!(
            validate_server("A", "https://", http),
            Some(McpServerProblem::InvalidEndpoint)
        );
        assert_eq!(validate_server("A", " https://mcp.example/x ", http), None);
        assert_eq!(validate_server("A", "", McpTransportType::Stdio), None);
    }
}
