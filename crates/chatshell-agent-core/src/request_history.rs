//! The conversation history a chat turn sends, built from the store for
//! every host (moved from desktop's `commands/chat/message_builder.rs`).
//!
//! The history is the conversation's active path before the current user
//! message:
//!
//! - The latest compaction replaces everything before its first kept
//!   message with a summary message (snapcompact archives add their text
//!   edges and frame images). The transcript itself stays complete.
//! - `context_message_count` keeps only the newest messages.
//! - Earlier user turns list their attachments (newest turns first, capped)
//!   so the read tool can open them; their content is never re-inlined.
//! - Assistant turns replay with their reasoning, the text written before
//!   the first tool call, their tool calls and the results
//!   ([`crate::history::pair_history`]).
//! - Old, large tool outputs collapse into a notice
//!   ([`crate::context_pruning`]).
//!
//! The host adds the system prompt before it and the current user message
//! (with this turn's attachments) after it.

use std::collections::{HashMap, HashSet};

use crate::attachment_projection as ap;
use crate::compaction::runner::{archive_for_projection, summary_message_text};
use crate::context_pruning::{self as pruning, PrunePolicy, ToolOutputRef};
use crate::history::{HistoryRole, HistoryRow, ToolCallRow, pair_history};
use crate::store::Database;
use crate::store::models::UserAttachment;
use crate::types::{ChatMessage, ChatMessageImage, MessageRole};

/// Where a host's listed history attachment can also be read by bash:
/// `(storage_path, file name)` to a path, or `None`.
pub type BashPath<'a> = &'a (dyn Fn(&str, &str) -> Option<String> + Sync);

/// How the history is built.
pub struct HistoryOptions<'a> {
    /// The current user message: the history is what precedes it.
    pub user_message_id: &'a str,
    /// Keep only the newest this many messages (`None` or not positive:
    /// all).
    pub context_message_count: Option<i64>,
    /// The read tool is available, so earlier turns list their
    /// attachments.
    pub read_available: bool,
    /// Model-facing reference of a stored attachment path
    /// ([`attachment_reference`] unless the host has its own).
    pub reference: &'a (dyn Fn(&str) -> Option<String> + Sync),
    /// Desktop copies data files where bash can read them.
    pub bash_path: Option<BashPath<'a>>,
}

/// The built history.
#[derive(Debug, Clone, Default)]
pub struct RequestHistory {
    pub messages: Vec<ChatMessage>,
    /// Stored output of each replayed tool call, by the call's row id.
    pub tool_outputs: HashMap<String, String>,
}

/// `attachment://<file name>` for a stored path: what the read tool
/// resolves; absolute paths never reach the model.
pub fn attachment_reference(storage_path: &str) -> Option<String> {
    let name = std::path::Path::new(storage_path).file_name()?.to_str()?;
    Some(crate::tools::reference::reference(
        crate::tools::reference::ATTACHMENT_SCHEME,
        name,
    ))
}

/// The summary message that stands in for a compacted head.
pub fn compaction_message(row: &crate::store::compactions::Compaction) -> ChatMessage {
    let archive = archive_for_projection(row);
    ChatMessage {
        role: MessageRole::User,
        content: summary_message_text(&row.summary, archive.as_ref()),
        reasoning_content: None,
        images: archive
            .map(|archive| {
                archive
                    .frames
                    .into_iter()
                    .map(|frame| ChatMessageImage {
                        base64: frame.png_base64,
                        media_type: "image/png".to_string(),
                    })
                    .collect()
            })
            .unwrap_or_default(),
        tool_calls: Vec::new(),
        tool_call_id: None,
        tool_result_call_id: None,
    }
}

/// The manifest an earlier user turn carries for its files.
fn history_manifest(
    attachments: &[UserAttachment],
    options: &HistoryOptions<'_>,
) -> Option<String> {
    let entries: Vec<ap::ManifestEntry> = attachments
        .iter()
        .take(ap::HISTORY_MANIFEST_ATTACHMENTS)
        .filter_map(|attachment| match attachment {
            UserAttachment::File(file) => {
                let path = (options.reference)(&file.storage_path)?;
                let bash_path = options
                    .bash_path
                    .filter(|_| ap::is_data_file(&file.file_name))
                    .and_then(|bash| bash(&file.storage_path, &file.file_name));
                Some(ap::ManifestEntry {
                    name: file.file_name.clone(),
                    mime_type: file.mime_type.clone(),
                    size: file.file_size.max(0) as u64,
                    path,
                    bash_path,
                    ..Default::default()
                })
            }
        })
        .collect();
    ap::history_manifest(&entries)
}

/// One tool result in the built history, for pruning.
struct ToolOutputRecord {
    index: usize,
    tool_name: String,
    tokens: usize,
    uneventful: bool,
}

/// Build the history of `conversation_id` before `options.user_message_id`.
/// A store error yields what could be read (at worst an empty history).
pub async fn build_request_history(
    db: &Database,
    conversation_id: &str,
    options: &HistoryOptions<'_>,
) -> RequestHistory {
    let mut out = RequestHistory::default();
    let messages = match db
        .list_messages_by_conversation(conversation_id, None, None)
        .await
    {
        Ok(messages) => messages,
        Err(e) => {
            tracing::error!("request history: listing {conversation_id} failed: {e}");
            return out;
        }
    };
    // Everything before the current message (a reply placeholder saved
    // after it never replays); all of it when the message is not stored.
    let end = messages
        .iter()
        .position(|msg| msg.id == options.user_message_id)
        .unwrap_or(messages.len());
    let mut history: Vec<_> = messages[..end].iter().collect();

    // Compaction boundary.
    let compaction = db
        .latest_active_compaction(conversation_id)
        .await
        .ok()
        .flatten();
    let start = compaction.as_ref().and_then(|row| {
        history
            .iter()
            .position(|msg| msg.id == row.first_kept_message_id)
    });
    if let (Some(row), Some(start)) = (&compaction, start)
        && start > 0
    {
        out.messages.push(compaction_message(row));
        history = history.split_off(start);
    }

    let window = match options.context_message_count {
        Some(count) if count > 0 && history.len() > count as usize => {
            &history[history.len() - count as usize..]
        }
        _ => &history[..],
    };

    // Attachment manifests of earlier turns, newest first, capped.
    let user_ids: Vec<String> = window
        .iter()
        .filter(|msg| msg.sender_type == "user")
        .map(|msg| msg.id.clone())
        .collect();
    let attachments = if options.read_available {
        db.get_message_attachments_batch(&user_ids)
            .await
            .unwrap_or_default()
    } else {
        HashMap::new()
    };
    let manifest_ids: HashSet<&str> = window
        .iter()
        .rev()
        .filter(|msg| msg.sender_type == "user" && attachments.contains_key(&msg.id))
        .take(ap::HISTORY_MANIFEST_MESSAGES)
        .map(|msg| msg.id.as_str())
        .collect();

    let mut rows: Vec<HistoryRow> = Vec::with_capacity(window.len());
    let mut tool_names: HashMap<String, String> = HashMap::new();
    for msg in window {
        match msg.sender_type.as_str() {
            "user" => {
                let mut content = msg.content.clone();
                if manifest_ids.contains(msg.id.as_str())
                    && let Some(files) = attachments.get(&msg.id)
                    && let Some(manifest) = history_manifest(files, options)
                {
                    content.push_str("\n\n");
                    content.push_str(&manifest);
                }
                rows.push(HistoryRow {
                    role: HistoryRole::User,
                    content,
                    pre_tool_content: String::new(),
                    reasoning_content: None,
                    tool_calls: Vec::new(),
                    images: Vec::new(),
                });
            }
            "model" | "assistant" => {
                rows.push(assistant_row(db, msg, &mut tool_names, &mut out.tool_outputs).await);
            }
            _ => {}
        }
    }

    let mut records = Vec::new();
    for message in pair_history(&rows) {
        if message.role == MessageRole::Tool {
            let tool_name = message
                .tool_call_id
                .as_deref()
                .and_then(|id| tool_names.get(id))
                .cloned()
                .unwrap_or_default();
            records.push(ToolOutputRecord {
                index: out.messages.len(),
                tokens: pruning::estimate_tokens(&message.content),
                uneventful: pruning::is_uneventful(&tool_name, &message.content),
                tool_name,
            });
        }
        out.messages.push(message);
    }
    prune_tool_outputs(&mut out.messages, &records);
    out
}

/// What a continuation of a cut-off reply sends after the user message it
/// answers: the reply as it was saved (its tool calls, their results or the
/// interrupted placeholder, and its text), then, unless the reply ends on
/// finished tool results, a note telling the model to carry on.
#[derive(Debug, Clone, Default)]
pub struct Continuation {
    pub messages: Vec<ChatMessage>,
    /// Stored output of each replayed tool call, by the call's row id.
    pub tool_outputs: HashMap<String, String>,
}

/// The continuation of `reply_id` (see [`Continuation`]). The host builds
/// the history before the user message ([`build_request_history`]), adds the
/// user message as for any turn, then these messages, and records the turn
/// with [`crate::conversation::recorder::TurnRecorder::continuing`].
///
/// The note is a user-role message sent with this request only: it is never
/// saved, shown or synced.
pub async fn continuation(db: &Database, reply_id: &str) -> anyhow::Result<Continuation> {
    let reply = db
        .get_message(reply_id)
        .await?
        .ok_or_else(|| anyhow::anyhow!("Message {reply_id} is not a live message"))?;
    if reply.sender_type == "user" {
        anyhow::bail!("Message {reply_id} is a user message, not a reply");
    }
    let mut out = Continuation::default();
    let mut tool_names = HashMap::new();
    let row = assistant_row(db, &reply, &mut tool_names, &mut out.tool_outputs).await;
    let ends_on_tool_results = !row.tool_calls.is_empty()
        && row.tool_calls.iter().all(|call| call.output.is_some())
        && row.content.trim().is_empty();
    out.messages = pair_history(std::slice::from_ref(&row));
    if !ends_on_tool_results {
        let outcome = reply
            .outcome
            .as_deref()
            .and_then(crate::conversation::recorder::ReplyOutcome::parse);
        let tail = last_text(db, &reply).await;
        out.messages.push(ChatMessage {
            role: MessageRole::User,
            content: continuation_note(outcome, tail.as_deref()),
            reasoning_content: None,
            images: Vec::new(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_result_call_id: None,
        });
    }
    Ok(out)
}

/// The text a saved reply ends with, when its last step is text (not a
/// tool call).
async fn last_text(db: &Database, reply: &crate::store::models::Message) -> Option<String> {
    let steps = db.message_steps(&reply.id).await.ok()?;
    if steps.tool_calls.is_empty() {
        return Some(reply.content.clone()).filter(|text| !text.trim().is_empty());
    }
    // The content holds all the text; it is the reply's end when the last
    // step is text.
    let last_tool = steps.tool_calls.iter().map(|c| c.display_order).max();
    steps
        .content_blocks
        .iter()
        .max_by_key(|b| b.display_order)
        .filter(|b| last_tool.is_none_or(|tool| b.display_order > tool))
        .map(|_| reply.content.clone())
        .filter(|text| !text.trim().is_empty())
}

/// How much of the reply's last text the note quotes, in characters.
const NOTE_TAIL_CHARS: usize = 160;

/// The note a continuation ends with: why the turn stopped, where the text
/// stopped (`tail`, the reply's last text, quoted from its end), to write
/// only what comes next, and to check an interrupted tool call's effect
/// before running it again.
pub fn continuation_note(
    outcome: Option<crate::conversation::recorder::ReplyOutcome>,
    tail: Option<&str>,
) -> String {
    use crate::conversation::recorder::ReplyOutcome;
    let cause = match outcome {
        Some(ReplyOutcome::OutputLimited) => {
            "Your previous turn reached the output token limit before it finished."
        }
        Some(ReplyOutcome::Stopped) => {
            "The user stopped your previous turn before it finished and now wants it to continue."
        }
        Some(ReplyOutcome::Interrupted) | None => {
            "Your previous turn was cut off (the connection was lost or the app was interrupted) before it finished."
        }
    };
    let mut note = format!(
        "[ChatShell note, not a message from the user] {cause} The user already saw everything \
         above. Continue exactly where it stopped, mid-sentence if that is where the cut \
         happened. Do not start over or summarize what you already wrote. A tool call \
         marked as interrupted may or may not have run: check its effect before running it \
         again. If the request is already done, say so in one short line."
    );
    if let Some(tail) = tail {
        let start = tail
            .char_indices()
            .rev()
            .nth(NOTE_TAIL_CHARS - 1)
            .map_or(0, |(index, _)| index);
        let quoted = &tail[start..];
        let ellipsis = if start > 0 { "\u{2026}" } else { "" };
        note.push_str(&format!(
            " Your text so far ends with: \"{ellipsis}{quoted}\"."
        ));
        // Written again, the last words show how what follows joins them
        // (mid-word or after a space); the continuation's seam removes them.
        let restate = crate::conversation::continuation_seam::restated_words(tail);
        if restate.is_empty() {
            note.push_str(
                " Write only what comes next: do not start with an ellipsis or repeat those \
                 words. If the cut came mid-word, finish the word; otherwise start with the \
                 space or line break the text needs.",
            );
        } else {
            note.push_str(&format!(
                " Start your reply with its last words written again exactly, \"{restate}\", \
                 then go on from there. Do not start with an ellipsis."
            ));
        }
    }
    if outcome == Some(ReplyOutcome::OutputLimited) {
        note.push_str(" Break the remaining work into smaller pieces.");
    }
    note
}

/// A saved reply as a history row: its reasoning, its tool calls with their
/// outputs, and the text it wrote before the first call. Call names and
/// outputs are collected by row id.
async fn assistant_row(
    db: &Database,
    msg: &crate::store::models::Message,
    tool_names: &mut HashMap<String, String>,
    tool_outputs: &mut HashMap<String, String>,
) -> HistoryRow {
    let calls = db
        .get_tool_calls_by_message(&msg.id)
        .await
        .unwrap_or_default();
    let thinking = db
        .get_thinking_steps_by_message(&msg.id)
        .await
        .unwrap_or_default();
    let reasoning = Some(
        thinking
            .iter()
            .map(|s| s.content.as_str())
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .filter(|joined| !joined.trim().is_empty());

    let tool_calls: Vec<ToolCallRow> = calls
        .iter()
        .map(|tc| {
            tool_names.insert(tc.id.clone(), tc.tool_name.clone());
            if let Some(output) = &tc.tool_output {
                tool_outputs.insert(tc.id.clone(), output.clone());
            }
            ToolCallRow {
                id: tc.id.clone(),
                call_id: tc.call_id.clone(),
                name: tc.tool_name.clone(),
                arguments_json: tc.tool_input.clone().unwrap_or_default(),
                output: tc.tool_output.clone(),
            }
        })
        .collect();

    // Text written before the first tool call, from the ordered content
    // blocks.
    let pre_tool_content = if tool_calls.is_empty() {
        String::new()
    } else {
        let first_call = calls.iter().map(|tc| tc.display_order).min().unwrap_or(0);
        db.get_content_blocks_by_message(&msg.id)
            .await
            .unwrap_or_default()
            .iter()
            .filter(|block| block.display_order < first_call)
            .map(|block| block.content.as_str())
            .collect::<Vec<_>>()
            .join("")
    };

    HistoryRow {
        role: HistoryRole::Assistant,
        content: msg.content.clone(),
        pre_tool_content,
        reasoning_content: reasoning,
        tool_calls,
        images: Vec::new(),
    }
}

/// Collapse old, individually large tool outputs (and old uneventful ones)
/// into notices; the protected window and thresholds are
/// [`crate::context_pruning`]'s.
fn prune_tool_outputs(messages: &mut [ChatMessage], records: &[ToolOutputRecord]) {
    if records.is_empty() {
        return;
    }
    let entries: Vec<ToolOutputRef> = records
        .iter()
        .map(|r| ToolOutputRef {
            tool_name: r.tool_name.clone(),
            tokens: r.tokens,
            uneventful: r.uneventful,
        })
        .collect();
    let plan = pruning::plan_prune(&entries, &PrunePolicy::default());
    let elide = pruning::plan_elide_uneventful(&entries, pruning::DEFAULT_KEEP_RECENT_UNEVENTFUL);
    for ((record, truncate), elide) in records.iter().zip(plan).zip(elide) {
        if truncate {
            messages[record.index].content = pruning::truncation_notice(record.tokens);
        } else if elide {
            messages[record.index].content = pruning::UNEVENTFUL_NOTICE.to_string();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::models::{CreateConversationRequest, CreateMessageRequest};

    async fn test_db() -> (Database, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        (db, dir)
    }

    /// A conversation of `turns` (sender, text) in order; returns its id
    /// and the message ids.
    async fn conversation(db: &Database, turns: &[(&str, &str)]) -> (String, Vec<String>) {
        let conversation = db
            .create_conversation(CreateConversationRequest {
                id: None,
                title: "t".into(),
            })
            .await
            .unwrap();
        let mut ids = Vec::new();
        let mut parent = None;
        for (sender, text) in turns {
            let id = db
                .create_message(CreateMessageRequest {
                    conversation_id: Some(conversation.id.clone()),
                    parent_id: parent.clone(),
                    sender_type: (*sender).into(),
                    sender_id: None,
                    content: (*text).into(),
                    tokens: None,
                })
                .await
                .unwrap()
                .id;
            parent = Some(id.clone());
            ids.push(id);
        }
        (conversation.id, ids)
    }

    fn options<'a>(user_message_id: &'a str, count: Option<i64>) -> HistoryOptions<'a> {
        HistoryOptions {
            user_message_id,
            context_message_count: count,
            read_available: true,
            reference: &attachment_reference,
            bash_path: None,
        }
    }

    #[tokio::test]
    async fn history_ends_before_the_current_message() {
        let (db, _dir) = test_db().await;
        let (id, ids) = conversation(
            &db,
            &[("user", "one"), ("assistant", "two"), ("user", "three")],
        )
        .await;
        let history = build_request_history(&db, &id, &options(&ids[2], None)).await;
        let texts: Vec<_> = history
            .messages
            .iter()
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(texts, ["one", "two"]);
        assert_eq!(history.messages[0].role, MessageRole::User);
        assert_eq!(history.messages[1].role, MessageRole::Assistant);
    }

    #[tokio::test]
    async fn context_count_keeps_the_newest_messages() {
        let (db, _dir) = test_db().await;
        let (id, ids) = conversation(
            &db,
            &[
                ("user", "one"),
                ("assistant", "two"),
                ("user", "three"),
                ("assistant", "four"),
                ("user", "five"),
            ],
        )
        .await;
        let history = build_request_history(&db, &id, &options(&ids[4], Some(2))).await;
        let texts: Vec<_> = history
            .messages
            .iter()
            .map(|m| m.content.as_str())
            .collect();
        assert_eq!(texts, ["three", "four"]);
        let all = build_request_history(&db, &id, &options(&ids[4], Some(0))).await;
        assert_eq!(all.messages.len(), 4);
    }

    #[tokio::test]
    async fn assistant_turns_replay_reasoning_tool_calls_and_results() {
        use crate::store::models::{
            CreateContentBlockRequest, CreateThinkingStepRequest, CreateToolCallRequest,
        };
        let (db, _dir) = test_db().await;
        let (id, ids) = conversation(
            &db,
            &[("user", "look"), ("model", "Found it."), ("user", "thanks")],
        )
        .await;
        db.create_thinking_step(CreateThinkingStepRequest {
            message_id: ids[1].clone(),
            content: "Search first".into(),
            source: None,
            display_order: Some(0),
        })
        .await
        .unwrap();
        for (order, text) in [(0, "Let me look."), (2, "Found it.")] {
            db.create_content_block(CreateContentBlockRequest {
                message_id: ids[1].clone(),
                content: text.into(),
                display_order: order,
            })
            .await
            .unwrap();
        }
        db.create_tool_call(CreateToolCallRequest {
            id: Some("tc1".into()),
            call_id: Some("call_1".into()),
            message_id: ids[1].clone(),
            tool_name: "web_search".into(),
            tool_input: Some("{}".into()),
            tool_output: Some("result".into()),
            status: Some("success".into()),
            error: None,
            duration_ms: None,
            display_order: Some(1),
            completed_at: None,
        })
        .await
        .unwrap();

        let history = build_request_history(&db, &id, &options(&ids[2], None)).await;
        let roles: Vec<_> = history.messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [
                MessageRole::User,
                MessageRole::Assistant,
                MessageRole::Tool,
                MessageRole::Assistant
            ]
        );
        let call = &history.messages[1];
        assert_eq!(call.content, "Let me look.");
        assert_eq!(call.reasoning_content.as_deref(), Some("Search first"));
        assert_eq!(call.tool_calls[0].name, "web_search");
        assert_eq!(history.messages[2].content, "result");
        assert_eq!(history.messages[3].content, "Found it.");
        assert_eq!(
            history.tool_outputs.get("tc1").map(String::as_str),
            Some("result")
        );
    }

    #[test]
    fn attachment_references_use_the_file_name_only() {
        assert_eq!(
            attachment_reference("/var/mobile/x/files/abc.png").as_deref(),
            Some("attachment://abc.png")
        );
    }

    fn tool_msg(id: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: MessageRole::Tool,
            content: content.to_string(),
            reasoning_content: None,
            images: vec![],
            tool_calls: vec![],
            tool_call_id: Some(id.to_string()),
            tool_result_call_id: None,
        }
    }

    #[test]
    fn old_large_outputs_collapse_into_notices() {
        // 10 old 4000-char bash outputs (~1000 tokens each) plus one recent
        // huge output filling the protected window.
        let mut messages: Vec<ChatMessage> = Vec::new();
        let mut records = Vec::new();
        // ~3k tokens each: ten of them clear the default 20k savings floor.
        for i in 0..10 {
            records.push(ToolOutputRecord {
                index: messages.len(),
                tool_name: "bash".to_string(),
                tokens: 3_000,
                uneventful: false,
            });
            messages.push(tool_msg(&format!("old-{i}"), &"x".repeat(12_000)));
        }
        records.push(ToolOutputRecord {
            index: messages.len(),
            tool_name: "bash".to_string(),
            tokens: 60_000,
            uneventful: false,
        });
        messages.push(tool_msg("recent", &"y".repeat(240_000)));

        prune_tool_outputs(&mut messages, &records);

        for (i, msg) in messages.iter().take(10).enumerate() {
            assert_eq!(msg.content, "[Output truncated - ~3000 tokens]", "msg {i}");
        }
        assert_eq!(
            messages[10].content,
            "y".repeat(240_000),
            "recent stays verbatim"
        );
    }

    #[test]
    fn below_savings_threshold_keeps_everything() {
        let mut messages: Vec<ChatMessage> = Vec::new();
        let mut records = Vec::new();
        for i in 0..3 {
            records.push(ToolOutputRecord {
                index: messages.len(),
                tool_name: "bash".to_string(),
                tokens: 1_000,
                uneventful: false,
            });
            messages.push(tool_msg(&format!("old-{i}"), &"x".repeat(4_000)));
        }
        // Default min_total_savings is 20k; ~3k savings -> no-op.
        prune_tool_outputs(&mut messages, &records);
        assert!(
            messages.iter().all(|m| m.content.starts_with('x')),
            "nothing pruned"
        );
    }

    #[test]
    fn stale_uneventful_outputs_elide() {
        let mut messages: Vec<ChatMessage> = Vec::new();
        let mut records = Vec::new();
        // 10 old zero-hit searches (small, below prune floor) + 1 recent.
        for i in 0..10 {
            records.push(ToolOutputRecord {
                index: messages.len(),
                tool_name: "web_search".to_string(),
                tokens: 30,
                uneventful: true,
            });
            messages.push(tool_msg(&format!("hit-{i}"), "No results found."));
        }
        records.push(ToolOutputRecord {
            index: messages.len(),
            tool_name: "web_search".to_string(),
            tokens: 30,
            uneventful: true,
        });
        messages.push(tool_msg("recent", "No results found."));

        prune_tool_outputs(&mut messages, &records);

        // 11 entries, keep 8 newest -> cutoff 3: the 3 oldest elide.
        for (i, msg) in messages.iter().take(3).enumerate() {
            assert_eq!(msg.content, "[Uneventful result elided]", "msg {i}");
        }
        for (i, msg) in messages.iter().skip(3).enumerate() {
            assert_eq!(msg.content, "No results found.", "kept {i}");
        }
    }

    #[test]
    fn skill_outputs_survive() {
        let mut messages: Vec<ChatMessage> = Vec::new();
        let mut records = Vec::new();
        records.push(ToolOutputRecord {
            index: messages.len(),
            tool_name: "skill".to_string(),
            tokens: 30_000,
            uneventful: false,
        });
        messages.push(tool_msg("skill", &"s".repeat(120_000)));
        records.push(ToolOutputRecord {
            index: messages.len(),
            tool_name: "bash".to_string(),
            tokens: 60_000,
            uneventful: false,
        });
        messages.push(tool_msg("recent", &"y".repeat(240_000)));

        prune_tool_outputs(&mut messages, &records);
        assert!(messages[0].content.starts_with('s'), "skill output kept");
    }

    fn compaction_row(
        method: &str,
        archive_json: Option<String>,
    ) -> crate::store::compactions::Compaction {
        crate::store::compactions::Compaction {
            id: "compaction-1".to_string(),
            conversation_id: "conv-1".to_string(),
            summary: "Conversation history before this point was archived as 3 bitmap frames \
                      (snapcompact)."
                .to_string(),
            first_kept_message_id: "msg-keep".to_string(),
            tokens_before: 90_000,
            method: method.to_string(),
            archive_json,
            created_at: "2026-10-13T00:00:00Z".to_string(),
        }
    }

    fn fixture_transcript_text() -> String {
        (0..24)
            .map(|page| {
                (0..40)
                    .map(|line| format!("page {page} line {line} of archived transcript"))
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn fixture_archive_json() -> String {
        let archive =
            crate::snapcompact::build_archive(&fixture_transcript_text(), "custom_openai")
                .expect("archive builds");
        serde_json::to_string(&archive).expect("archive serializes")
    }

    #[test]
    fn snapcompact_row_injects_archive_edges_and_frames() {
        let row = compaction_row("snapcompact", Some(fixture_archive_json()));
        let message = compaction_message(&row);
        assert_eq!(message.role, MessageRole::User);
        assert!(message.content.contains("archived as"), "summary lead-in");
        assert!(message.content.contains("<archive-head>"));
        assert!(message.content.contains("<archive-tail>"));
        assert!(message.tool_calls.is_empty());

        let archive =
            crate::compaction::runner::parse_archive(row.archive_json.as_deref().unwrap())
                .expect("archive parses");
        assert_eq!(message.images.len(), archive.frames.len());
        for (image, frame) in message.images.iter().zip(archive.frames.iter()) {
            assert_eq!(image.media_type, "image/png");
            assert_eq!(image.base64, frame.png_base64);
        }
    }

    #[test]
    fn shell_row_re_renders_frames_for_injection() {
        // New rows persist only the shell (no base64 frames); the boundary
        // message must still carry the re-rendered frame images.
        let full = crate::snapcompact::build_archive(&fixture_transcript_text(), "custom_openai")
            .expect("archive builds");
        let shell_json = serde_json::to_string(&full.persisted_shell()).unwrap();
        let row = compaction_row("snapcompact", Some(shell_json));

        let message = compaction_message(&row);
        assert!(message.content.contains("<archive-head>"));
        assert_eq!(message.images.len(), full.frames.len());
        for (image, frame) in message.images.iter().zip(full.frames.iter()) {
            assert_eq!(image.base64, frame.png_base64);
            assert_eq!(image.media_type, "image/png");
        }
    }

    #[test]
    fn soft_row_and_malformed_archive_fall_back_to_text_only() {
        let soft = compaction_message(&compaction_row("soft", None));
        assert!(soft.images.is_empty());
        assert!(soft.content.contains("Summary of the previous context:"));
        assert!(!soft.content.contains("<archive-head>"));

        let malformed = compaction_message(&compaction_row(
            "snapcompact",
            Some("{not json".to_string()),
        ));
        assert!(malformed.images.is_empty());
        assert!(!malformed.content.contains("<archive-head>"));
    }

    #[test]
    fn history_manifest_lists_references_without_preview() {
        let attachments = vec![UserAttachment::File(crate::store::models::FileAttachment {
            id: "f1".to_string(),
            file_name: "report.pdf".to_string(),
            file_size: 123,
            mime_type: "application/pdf".to_string(),
            storage_path: "files/hash.txt".to_string(),
            content_hash: "hash".to_string(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
        })];
        let expected_path = "path=\"attachment://hash.txt\"";

        let manifest = history_manifest(&attachments, &options("current", None)).expect("manifest");

        assert!(manifest.contains("name=\"report.pdf\""), "{manifest}");
        assert!(manifest.contains(expected_path), "{manifest}");
        assert!(!manifest.contains("preview="), "{manifest}");
    }

    async fn tool_call(db: &Database, message_id: &str, id: &str, output: Option<&str>) {
        db.create_tool_call(crate::store::models::CreateToolCallRequest {
            id: Some(id.into()),
            call_id: None,
            message_id: message_id.into(),
            tool_name: "web_search".into(),
            tool_input: Some("{}".into()),
            tool_output: output.map(str::to_string),
            status: Some(if output.is_some() { "success" } else { "error" }.into()),
            error: None,
            duration_ms: None,
            display_order: Some(0),
            completed_at: None,
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn a_cut_off_text_reply_continues_with_the_note() {
        let (db, _dir) = test_db().await;
        let (_, ids) = conversation(&db, &[("user", "write"), ("model", "Once upon a")]).await;
        db.set_message_outcome(&ids[1], Some("interrupted"))
            .await
            .unwrap();

        let continuation = continuation(&db, &ids[1]).await.unwrap();

        let roles: Vec<_> = continuation.messages.iter().map(|m| m.role).collect();
        assert_eq!(roles, [MessageRole::Assistant, MessageRole::User]);
        assert_eq!(continuation.messages[0].content, "Once upon a");
        let note = &continuation.messages[1].content;
        assert!(note.starts_with("[ChatShell note, not a message from the user]"));
        assert!(note.contains("cut off"));
        assert!(note.contains("Do not start over"));
        assert!(note.contains("ends with: \"Once upon a\""), "{note}");
        assert!(
            note.contains("written again exactly, \"Once upon a\""),
            "{note}"
        );
    }

    #[test]
    fn the_note_asks_for_the_last_words_again() {
        let note = continuation_note(None, Some("It was the only sound that mattered in the"));
        assert!(
            note.contains("written again exactly, \"that mattered in the\""),
            "{note}"
        );
        assert!(!note.contains("finish the word"), "{note}");
        // Nothing to join after a line break: the plain instruction.
        let note = continuation_note(None, Some("Steps:\n"));
        assert!(note.contains("finish the word"), "{note}");
    }

    #[test]
    fn the_note_quotes_only_the_end_of_a_long_reply() {
        let tail = format!("{}the final words", "x".repeat(500));
        let note = continuation_note(None, Some(&tail));
        assert!(note.contains("\u{2026}"), "{note}");
        assert!(note.contains("the final words\""), "{note}");
        assert!(!note.contains(&"x".repeat(200)), "{note}");
        assert!(!continuation_note(None, None).contains("ends with"));
    }

    #[tokio::test]
    async fn a_reply_ending_on_finished_tool_results_needs_no_note() {
        let (db, _dir) = test_db().await;
        let (_, ids) = conversation(&db, &[("user", "look"), ("model", "")]).await;
        tool_call(&db, &ids[1], "tc1", Some("found")).await;

        let continuation = continuation(&db, &ids[1]).await.unwrap();

        let roles: Vec<_> = continuation.messages.iter().map(|m| m.role).collect();
        assert_eq!(roles, [MessageRole::Assistant, MessageRole::Tool]);
        assert_eq!(continuation.messages[1].content, "found");
        assert_eq!(continuation.tool_outputs["tc1"], "found");
    }

    #[tokio::test]
    async fn an_interrupted_call_replays_its_placeholder_and_the_note() {
        let (db, _dir) = test_db().await;
        let (_, ids) = conversation(&db, &[("user", "run it"), ("model", "")]).await;
        tool_call(&db, &ids[1], "tc1", None).await;

        let continuation = continuation(&db, &ids[1]).await.unwrap();

        let roles: Vec<_> = continuation.messages.iter().map(|m| m.role).collect();
        assert_eq!(
            roles,
            [MessageRole::Assistant, MessageRole::Tool, MessageRole::User]
        );
        assert_eq!(
            continuation.messages[1].content,
            crate::history::INTERRUPTED_TOOL_RESULT
        );
        assert!(
            continuation.messages[2]
                .content
                .contains("check its effect")
        );
    }

    #[test]
    fn the_note_names_the_cause() {
        use crate::conversation::recorder::ReplyOutcome;
        let limited = continuation_note(Some(ReplyOutcome::OutputLimited), None);
        assert!(limited.contains("output token limit"));
        assert!(limited.contains("smaller pieces"));
        assert!(continuation_note(Some(ReplyOutcome::Stopped), None).contains("stopped"));
        assert!(!continuation_note(None, None).contains("smaller pieces"));
    }

    #[tokio::test]
    async fn a_user_message_has_no_continuation() {
        let (db, _dir) = test_db().await;
        let (_, ids) = conversation(&db, &[("user", "hi")]).await;
        assert!(continuation(&db, &ids[0]).await.is_err());
    }
}
