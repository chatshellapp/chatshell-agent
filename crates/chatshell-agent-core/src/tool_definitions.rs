//! Built-in tool definitions shared across desktop and iOS.
//!
//! The `web_search` and `web_fetch` tool schemas were previously duplicated:
//! - Desktop: `src-tauri/src/llm/tools/web_search.rs` / `web_fetch.rs`
//!   (rig `ToolDefinition` with inline JSON schema)
//! - iOS: `Sources/ChatShellCore/Services/Tools/ToolRegistry.swift`
//!   (`BuiltinTools.webSearch` / `webFetch` with hand-written JSON strings)
//!
//! This module is the single source of truth for the schemas sent to the LLM.
//! The schemas use the richer desktop variant (includes `max_results`,
//! `provider`, `max_chars` parameters) - iOS executors already ignore
//! parameters they don't handle.

use crate::types::ClientToolDefinition;

/// Tool definitions for the built-in `web_search` and `web_fetch` tools.
/// Hosts offer these as platform tools of a turn request.
pub fn builtin_tool_definitions() -> Vec<ClientToolDefinition> {
    vec![web_search_definition(), web_fetch_definition()]
}

pub fn web_search_definition() -> ClientToolDefinition {
    // No engine parameter: the model has no basis for choosing between
    // scraping targets, and the user's engine plus the automatic fallback
    // already cover availability. A `provider` argument is still honored.
    ClientToolDefinition {
        name: "web_search".to_string(),
        description: "Search the web for information using a search engine. \
            Returns a list of relevant search results with titles, URLs, and snippets. \
            Engines fall back automatically when one is blocked or returns nothing; \
            the response names the engine that served the results. \
            Use web_fetch on a result URL to read the full page. \
            Each result has an id. "
            .to_string()
            + crate::citations::CITE_INSTRUCTION,
        parameters_json: serde_json::json!({
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to execute"
                },
                "max_results": {
                    "type": "number",
                    "description": "Maximum number of results to return (default: 5)"
                }
            },
            "required": ["query"]
        })
        .to_string(),
    }
}

/// Definition of the `ask_user` tool. Not part of
/// [`builtin_tool_definitions`]: a host advertises it only when it can show
/// the questions to a person (see [`crate::tools::ask_user`]).
pub fn ask_user_definition() -> ClientToolDefinition {
    ClientToolDefinition {
        name: crate::tools::ask_user::ASK_USER_TOOL_NAME.to_string(),
        description: crate::tools::ask_user::description().to_string(),
        parameters_json: crate::tools::ask_user::parameters_schema().to_string(),
    }
}

pub fn web_fetch_definition() -> ClientToolDefinition {
    ClientToolDefinition {
        name: "web_fetch".to_string(),
        description: "Fetch a web page and return its readable content. \
            Returns the page title, a fetch report (which retrieval tier produced it, whether a \
            browser escalation happened, whether the content is partial), and cleaned text. \
            Use this to read articles, documentation, blog posts, or any web page. \
            mode=\"auto\" (default) follows the configured strategy: plain HTTP, then a browser \
            tier for JavaScript shells. Use mode=\"http_only\" to skip the browser chain, or \
            mode=\"raw\" to get the HTTP body without readability extraction when extraction \
            drops the part you need. \
            Long pages come back in parts: when the report says the page continues, call \
            again with the start_index it gives to keep reading. \
            Direct image URLs are not extracted; call the read tool on the URL instead. \
            The report gives the page a citation id. "
            .to_string()
            + crate::citations::CITE_INSTRUCTION,
        parameters_json: serde_json::json!({
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL of the web page to fetch"
                },
                "max_chars": {
                    "type": "number",
                    "description": "Maximum characters to return (default: 50000). Use smaller values for quick summaries."
                },
                "start_index": {
                    "type": "integer",
                    "description": "Character offset to continue a long page from (default: 0). Use the value the previous call reported."
                },
                "mode": {
                    "type": "string",
                    "enum": ["auto", "http_only", "raw"],
                    "description": "Retrieval mode. auto: configured strategy with browser fallback. http_only: plain HTTP, no browser. raw: HTTP body without extraction."
                }
            },
            "required": ["url"]
        })
        .to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_definitions_contain_web_search_and_fetch() {
        let defs = builtin_tool_definitions();
        assert_eq!(defs.len(), 2);
        assert!(defs.iter().any(|d| d.name == "web_search"));
        assert!(defs.iter().any(|d| d.name == "web_fetch"));
    }

    #[test]
    fn web_search_schema_requires_query() {
        let def = web_search_definition();
        let schema: serde_json::Value = serde_json::from_str(&def.parameters_json).unwrap();
        let required = schema["required"].as_array().unwrap();
        assert!(required.contains(&serde_json::json!("query")));
    }

    #[test]
    fn web_fetch_schema_requires_url() {
        let def = web_fetch_definition();
        let schema: serde_json::Value = serde_json::from_str(&def.parameters_json).unwrap();
        let required = schema["required"].as_array().unwrap();
        assert!(required.contains(&serde_json::json!("url")));
    }
}
