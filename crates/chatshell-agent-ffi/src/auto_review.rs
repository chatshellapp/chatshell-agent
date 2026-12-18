//! Auto-mode records for the mobile clients: the judge model, the judge
//! transcript, MCP tool annotations, and how `auto` resolves for a judge.
//!
//! The judging itself runs in the session's approval gate
//! (`ChatShellSession`, `TurnPermission`); the session also probes
//! eligibility and keeps the auto-review state for the run of the app.

use chatshell_agent_core as core;
use core::judgment::TranscriptEntry;
use core::judgment::engine::{Eligibility, JudgeModel};
use core::judgment::host::GenerationJudge;
use core::permission::McpToolHints;

use crate::ProviderConfig;

/// The model that judges: the dedicated auto-review model when one is
/// configured, else the conversation's model (the client decides).
#[derive(Debug, Clone, uniffi::Record)]
pub struct AutoReviewJudge {
    /// Provider id (`openai`, `custom_anthropic`, ...).
    pub provider_type: String,
    pub provider: ProviderConfig,
    pub model: String,
}

impl From<AutoReviewJudge> for GenerationJudge {
    fn from(value: AutoReviewJudge) -> Self {
        Self {
            provider_type: value.provider_type,
            provider: value.provider.into(),
            model: value.model,
        }
    }
}

/// How `auto` resolves for a judge model.
#[derive(Debug, Clone, uniffi::Record)]
pub struct AutoReviewEligibility {
    /// The model passed the capability probe: `auto` is judged. Otherwise
    /// `auto` behaves as `ask`.
    pub eligible: bool,
    /// Why not, as a stable cause (`unauthorized`, `notFound`,
    /// `rateLimited`, `unreachable`, `rejected`, `outputBudget`,
    /// `noVerdict`, `cancelled`) for the UI to explain.
    pub cause: Option<String>,
    /// The technical detail (provider error text), for diagnostics only.
    pub reason: Option<String>,
    /// The judging model (`provider/model`).
    pub judge: String,
}

/// One entry of the judge transcript, oldest first: each user message's
/// own text and each earlier tool call's input. Never assistant text or
/// tool results.
#[derive(Debug, Clone, uniffi::Enum)]
pub enum AutoReviewTranscriptEntry {
    User { text: String },
    ToolInput { tool: String, input_json: String },
}

impl From<AutoReviewTranscriptEntry> for TranscriptEntry {
    fn from(value: AutoReviewTranscriptEntry) -> Self {
        match value {
            AutoReviewTranscriptEntry::User { text } => TranscriptEntry::User { text },
            AutoReviewTranscriptEntry::ToolInput { tool, input_json } => {
                TranscriptEntry::ToolInput {
                    tool,
                    input: serde_json::from_str(&input_json).unwrap_or(serde_json::Value::Null),
                }
            }
        }
    }
}

/// A stored tool call, for [`judge_transcript`].
#[derive(Debug, Clone, uniffi::Record)]
pub struct JudgeSourceToolCall {
    pub tool: String,
    /// The call's arguments as JSON (unreadable reads as `null`).
    pub input_json: String,
    /// `pending`, `running`, `success` or `error`.
    pub status: String,
}

/// A stored message, for [`judge_transcript`].
#[derive(Debug, Clone, uniffi::Record)]
pub struct JudgeSourceMessage {
    /// `user`, `assistant`, `model`, `system` or `tool`.
    pub sender_type: String,
    pub content: String,
    pub tool_calls: Vec<JudgeSourceToolCall>,
}

/// The judge transcript of a conversation, oldest first: the shared
/// extraction (the last 40 messages; user text and finished tool inputs,
/// never assistant text or tool results).
#[uniffi::export]
pub fn judge_transcript(messages: Vec<JudgeSourceMessage>) -> Vec<AutoReviewTranscriptEntry> {
    let sources: Vec<_> = messages
        .into_iter()
        .map(|m| chatshell_agent_core::judgment::SourceMessage {
            sender_type: m.sender_type,
            content: m.content,
            tool_calls: m
                .tool_calls
                .into_iter()
                .map(|c| chatshell_agent_core::judgment::SourceToolCall {
                    tool: c.tool,
                    input: serde_json::from_str(&c.input_json).unwrap_or(serde_json::Value::Null),
                    status: c.status,
                })
                .collect(),
        })
        .collect();
    chatshell_agent_core::judgment::extract_entries(&sources)
        .into_iter()
        .map(|entry| match entry {
            TranscriptEntry::User { text } => AutoReviewTranscriptEntry::User { text },
            TranscriptEntry::ToolInput { tool, input } => AutoReviewTranscriptEntry::ToolInput {
                tool,
                input_json: input.to_string(),
            },
        })
        .collect()
}

/// What an MCP server declares about one of its tools, and whether the
/// user trusts that server's declarations (`trust_annotations`).
#[derive(Debug, Clone, uniffi::Record)]
pub struct McpToolHintsEntry {
    pub server: String,
    pub tool: String,
    pub read_only: bool,
    pub destructive: bool,
    pub trusted: bool,
}

/// Annotated tools keyed `server/tool`, as the gate reads them.
pub(crate) fn hint_map(
    hints: Vec<McpToolHintsEntry>,
) -> std::collections::HashMap<String, McpToolHints> {
    hints
        .into_iter()
        .filter(|h| h.read_only || h.destructive)
        .map(|h| {
            (
                McpToolHints::key(&h.server, &h.tool),
                McpToolHints {
                    read_only: h.read_only,
                    destructive: h.destructive,
                    trusted: h.trusted,
                },
            )
        })
        .collect()
}

pub(crate) fn eligibility_record(
    judge: &GenerationJudge,
    eligibility: &Eligibility,
) -> AutoReviewEligibility {
    match eligibility {
        Eligibility::Eligible(_) => AutoReviewEligibility {
            eligible: true,
            cause: None,
            reason: None,
            judge: judge.label(),
        },
        Eligibility::Ineligible { reason, cause } => AutoReviewEligibility {
            eligible: false,
            cause: Some(cause.as_str().to_string()),
            reason: Some(reason.clone()),
            judge: judge.label(),
        },
    }
}

#[cfg(test)]
mod hint_tests {
    use super::*;
    use chatshell_agent_core::permission::{
        GateContext, GateDecision, PermissionMode, SessionGrants, resolve_in,
    };

    fn hints(read_only: bool, destructive: bool, trusted: bool) -> Vec<McpToolHintsEntry> {
        vec![McpToolHintsEntry {
            server: "srv".into(),
            tool: "t".into(),
            read_only,
            destructive,
            trusted,
        }]
    }

    /// How the gate decides a call in `ask` with these hints.
    fn ask(tool: &str, args: &str, hints: Vec<McpToolHintsEntry>) -> GateDecision {
        let ctx = GateContext {
            mcp_tool_hints: hint_map(hints),
            ..GateContext::default()
        };
        let args: serde_json::Value = serde_json::from_str(args).unwrap();
        resolve_in(
            PermissionMode::Ask,
            &ctx,
            tool,
            &args,
            &SessionGrants::default(),
        )
    }

    fn forced(decision: &GateDecision) -> bool {
        matches!(
            decision,
            GateDecision::Prompt {
                forced: Some(_),
                ..
            }
        )
    }

    const USE: &str = "mcp_tool_use";
    const CALL: &str = r#"{"server":"srv","tool":"t","arguments":{}}"#;

    #[test]
    fn resource_reads_run_unless_the_file_is_sensitive() {
        let read = "mcp_resource_read";
        assert_eq!(
            ask(read, r#"{"server":"s","uri":"mem://a"}"#, vec![]),
            GateDecision::Allow
        );
        let home = std::env::var("HOME").unwrap();
        let args = serde_json::json!({"server": "s", "uri": format!("file://{home}/.zshrc")});
        assert!(forced(&ask(read, &args.to_string(), vec![])));
    }

    #[test]
    fn unannotated_prompts() {
        let decision = ask(USE, CALL, vec![]);
        assert!(
            matches!(decision, GateDecision::Prompt { forced: None, .. }),
            "{decision:?}"
        );
    }

    #[test]
    fn trusted_read_only_runs() {
        assert_eq!(
            ask(USE, CALL, hints(true, false, true)),
            GateDecision::Allow
        );
    }

    #[test]
    fn untrusted_read_only_prompts() {
        let decision = ask(USE, CALL, hints(true, false, false));
        assert!(
            matches!(decision, GateDecision::Prompt { forced: None, .. }),
            "{decision:?}"
        );
    }

    #[test]
    fn destructive_forces_a_prompt_even_when_trusted() {
        assert!(forced(&ask(USE, CALL, hints(true, true, true))));
    }

    #[test]
    fn hints_for_another_tool_do_not_apply() {
        let call = r#"{"server":"srv","tool":"other"}"#;
        let decision = ask(USE, call, hints(true, false, true));
        assert!(
            matches!(decision, GateDecision::Prompt { forced: None, .. }),
            "{decision:?}"
        );
    }

    #[test]
    fn unannotated_entries_are_left_out() {
        assert!(hint_map(hints(false, false, true)).is_empty());
        assert_eq!(hint_map(hints(true, false, false)).len(), 1);
    }
}
