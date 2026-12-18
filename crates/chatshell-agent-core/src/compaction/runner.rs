//! The compaction trigger, run by core after a completed turn on every host
//! (desktop's `commands/chat/compaction.rs`, moved). It estimates the
//! conversation's context from the store, and when the threshold is
//! crossed records a compaction row: a snapcompact bitmap archive when the
//! model sees images, otherwise (or when the archive cannot be built) a
//! soft LLM summary from the host's summarizer. Only the model's view
//! shrinks; the stored history is untouched.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, LazyLock, Mutex};

use anyhow::Result;

use super::{HistoryItem, HistoryRole, SerializeBudgets};
use crate::context_pruning::estimate_tokens;
use crate::snapcompact::{self, SnapcompactArchive};
use crate::store::Database;
use crate::store::compactions::{Compaction, CreateCompactionRequest};

/// What the conversation's model is, for the threshold and the method.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionModel {
    /// The provider type (`anthropic`, `custom_openai`, ...): snapcompact
    /// frames are shaped and billed per provider family.
    pub provider_type: String,
    /// The model's context window in tokens; `None` when unknown.
    pub context_window: Option<usize>,
    /// The model sees images (snapcompact is offered then).
    pub supports_vision: bool,
}

/// How a compaction check ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionOutcome {
    NotNeeded,
    Snapcompact,
    Soft,
}

/// Writes a soft summary: `(system prompt, user prompt)` to the summary
/// text. Hosts route it to their aux tiny model.
pub type Summarizer =
    Box<dyn FnOnce(String, String) -> Pin<Box<dyn Future<Output = Result<String>> + Send>> + Send>;

/// A [`Summarizer`] asking `model` at `provider` through the shared request
/// path (no tools, one model call).
pub fn model_summarizer(provider: crate::types::ProviderConfig, model: String) -> Summarizer {
    Box::new(move |system, user| {
        Box::pin(async move {
            use crate::types::{ChatMessage, MessageRole};
            let message = |role, content| ChatMessage {
                role,
                content,
                reasoning_content: None,
                images: vec![],
                tool_calls: vec![],
                tool_call_id: None,
                tool_result_call_id: None,
            };
            let request = crate::conversation::request::TurnRequest {
                provider,
                model,
                messages: vec![
                    message(MessageRole::System, system),
                    message(MessageRole::User, user),
                ],
                parameters: Default::default(),
                platform_tools: vec![],
                max_turns: 1,
                stream_errors: crate::conversation::StreamErrors::Caller,
                ask_user: false,
                web: Default::default(),
                read: None,
            };
            let result = crate::conversation::request::run_request(
                request,
                None,
                &tokio_util::sync::CancellationToken::new(),
                Arc::new(|_| {}),
            )
            .await
            .map_err(|error| anyhow::anyhow!("{error}"))?;
            if let Some(interrupted) = result.interrupted {
                anyhow::bail!("the summary call failed: {interrupted}");
            }
            Ok(result.content)
        })
    })
}

/// Check `conversation_id`'s context and record a compaction when it
/// crossed the threshold.
pub async fn compact_if_needed(
    db: &Database,
    conversation_id: &str,
    model: &CompactionModel,
    summarize: Summarizer,
) -> Result<CompactionOutcome> {
    let context_window = model
        .context_window
        .filter(|window| *window > 0)
        .unwrap_or(super::DEFAULT_CONTEXT_WINDOW);

    let items = history_items(db, conversation_id).await?;
    if items.is_empty() {
        return Ok(CompactionOutcome::NotNeeded);
    }

    // Effective context = the prior compaction's real projection cost
    // (frames + text edges for snapcompact, summary for soft) + the
    // still-uncompacted suffix.
    let prior = db.latest_active_compaction(conversation_id).await?;
    let region_start = match &prior {
        Some(previous) => items
            .iter()
            .position(|item| item.id == previous.first_kept_message_id)
            .unwrap_or(0),
        None => 0,
    };
    let prior_tokens = prior
        .as_ref()
        .map(|previous| prior_projection_tokens(previous, &model.provider_type))
        .unwrap_or(0);
    let context_tokens = prior_tokens + super::total_tokens(&items[region_start..]);

    if !super::should_compact(context_tokens, context_window) {
        return Ok(CompactionOutcome::NotNeeded);
    }

    let Some(cut) =
        super::find_cut_point(&items[region_start..], super::DEFAULT_KEEP_RECENT_TOKENS)
    else {
        tracing::info!(
            "📦 [compaction] no valid cut point for {} (single long turn)",
            conversation_id
        );
        return Ok(CompactionOutcome::NotNeeded);
    };
    let absolute_cut = region_start + cut.keep_from;
    let discarded = &items[region_start..absolute_cut];
    let tokens_before = context_tokens as i64;
    let first_kept_message_id = items[absolute_cut].id.clone();

    // Method chain: snapcompact for vision models, soft summary as the
    // floor. First success wins.
    if model.supports_vision {
        let fresh_transcript = super::render_transcript(
            &super::build_transcript(discarded, &SerializeBudgets::default()),
            true,
        );
        // The prior compaction's carried source ages in ahead of the newly
        // discarded region: the chain re-renders instead of being shadowed.
        let transcript = merged_transcript_source(prior.as_ref(), &fresh_transcript);
        if let Ok(archive) = snapcompact::build_archive(&transcript, &model.provider_type) {
            let summary = snapcompact_summary(&archive);
            // Persist the shell only: frames re-render deterministically
            // from source_text + provider when the projection needs them.
            let archive_json = serde_json::to_string(&archive.persisted_shell())?;
            db.create_compaction(CreateCompactionRequest {
                conversation_id: conversation_id.to_string(),
                summary,
                first_kept_message_id,
                tokens_before,
                method: METHOD_SNAPCOMPACT.to_string(),
                archive_json: Some(archive_json),
            })
            .await?;
            tracing::info!(
                "📦 [compaction] snapcompact archived {} items ({} frames) for {}",
                discarded.len(),
                archive.frames.len(),
                conversation_id
            );
            return Ok(CompactionOutcome::Snapcompact);
        }
    }

    // Soft: one-shot LLM summary over the serialized prefix.
    let transcript = super::render_transcript(
        &super::build_transcript(discarded, &SerializeBudgets::default()),
        false,
    );
    let user_prompt = super::build_summary_user_prompt(
        &transcript,
        prior.as_ref().map(|previous| previous.summary.as_str()),
    );
    let response = summarize(super::SUMMARIZATION_SYSTEM_PROMPT.to_string(), user_prompt).await?;
    let summary = super::clamp_summary(response.trim());
    if summary.is_empty() {
        return Ok(CompactionOutcome::NotNeeded);
    }
    db.create_compaction(CreateCompactionRequest {
        conversation_id: conversation_id.to_string(),
        summary,
        first_kept_message_id,
        tokens_before,
        method: METHOD_SOFT.to_string(),
        archive_json: None,
    })
    .await?;
    tracing::info!(
        "📦 [compaction] soft summary recorded for {} ({} tokens before, ~{} summary tokens)",
        conversation_id,
        tokens_before,
        super::MAX_SUMMARY_TOKENS
    );
    Ok(CompactionOutcome::Soft)
}

pub const METHOD_SOFT: &str = "soft";
pub const METHOD_SNAPCOMPACT: &str = "snapcompact";

/// The summary line of a snapcompact row.
pub fn snapcompact_summary(archive: &SnapcompactArchive) -> String {
    format!(
        "Conversation history before this point was archived as {} bitmap frames \
         (snapcompact): the frames are a verbatim visual archive of the earlier \
         transcript. Text slices from the archive's chronological edges follow; \
         {} characters of the middle were dropped by the frame budget.",
        archive.frames.len(),
        archive.chars_dropped
    )
}

/// The conversation's active path as compaction items: user text, then for
/// each reply its tool calls and results, then its text.
pub async fn history_items(db: &Database, conversation_id: &str) -> Result<Vec<HistoryItem>> {
    let messages = db
        .list_messages_by_conversation(conversation_id, None, None)
        .await?;
    let mut items = Vec::with_capacity(messages.len());
    for message in &messages {
        match message.sender_type.as_str() {
            "user" => items.push(HistoryItem {
                id: message.id.clone(),
                role: HistoryRole::User,
                text: message.content.clone(),
                tool_name: None,
            }),
            "model" | "assistant" => {
                let tool_calls = db
                    .get_tool_calls_by_message(&message.id)
                    .await
                    .unwrap_or_default();
                for call in &tool_calls {
                    items.push(HistoryItem {
                        id: message.id.clone(),
                        role: HistoryRole::ToolCall,
                        text: call.tool_input.clone().unwrap_or_default(),
                        tool_name: Some(call.tool_name.clone()),
                    });
                    if let Some(output) = &call.tool_output {
                        items.push(HistoryItem {
                            id: message.id.clone(),
                            role: HistoryRole::ToolResult,
                            text: output.clone(),
                            tool_name: Some(call.tool_name.clone()),
                        });
                    }
                }
                if !message.content.trim().is_empty() {
                    items.push(HistoryItem {
                        id: message.id.clone(),
                        role: HistoryRole::Assistant,
                        text: message.content.clone(),
                        tool_name: None,
                    });
                }
            }
            _ => continue,
        }
    }
    Ok(items)
}

/// Deserialize an archive stored on a compaction row.
pub fn parse_archive(json_text: &str) -> Option<SnapcompactArchive> {
    serde_json::from_str(json_text).ok()
}

/// Resolve a compaction row's archive for the projection: legacy rows carry
/// their frames inline; shell rows re-render deterministically from
/// `source_text` + `provider` (frames are a cache, not data). Rendered
/// archives are cached per row for the process lifetime — a few dozen
/// entries at worst, cleared when the cap is hit.
pub fn archive_for_projection(row: &Compaction) -> Option<SnapcompactArchive> {
    let parsed = parse_archive(row.archive_json.as_deref()?)?;
    if !parsed.frames.is_empty() || parsed.source_text.is_empty() || parsed.provider.is_empty() {
        return Some(parsed);
    }
    static RENDER_CACHE: LazyLock<
        Mutex<std::collections::HashMap<String, Arc<SnapcompactArchive>>>,
    > = LazyLock::new(|| Mutex::new(Default::default()));
    let key = row.id.clone();
    if let Ok(cache) = RENDER_CACHE.lock()
        && let Some(hit) = cache.get(&key)
    {
        return Some((**hit).clone());
    }
    let rendered = snapcompact::build_archive(&parsed.source_text, &parsed.provider).ok()?;
    let rendered = Arc::new(rendered);
    if let Ok(mut cache) = RENDER_CACHE.lock() {
        if cache.len() >= 16 {
            cache.clear();
        }
        cache.insert(key, rendered.clone());
    }
    Some((*rendered).clone())
}

/// What the prior compaction row actually costs in the rebuilt projection:
/// snapcompact carries its frames' billed tokens plus the head/tail text
/// edges; soft carries its summary text. The one-line snapcompact summary
/// alone undercounts by the whole frame budget.
pub fn prior_projection_tokens(prior: &Compaction, provider: &str) -> usize {
    if prior.method == METHOD_SNAPCOMPACT
        && let Some(archive) = archive_for_projection(prior)
    {
        let family = snapcompact::billing_family(provider);
        return snapcompact::archive_token_estimate(&archive, family)
            + estimate_tokens(&archive.head_text)
            + estimate_tokens(&archive.tail_text);
    }
    estimate_tokens(&prior.summary)
}

/// Source text for a new archive: the prior compaction's carried history
/// (snapcompact source text, or a soft summary) ages in ahead of the newly
/// discarded region, so re-compaction re-renders the whole chain instead of
/// shadowing the earlier archive.
pub fn merged_transcript_source(prior: Option<&Compaction>, new_transcript: &str) -> String {
    let Some(prior) = prior else {
        return new_transcript.to_string();
    };
    let carried = if prior.method == METHOD_SNAPCOMPACT {
        prior
            .archive_json
            .as_deref()
            .and_then(parse_archive)
            .map(|archive| archive.source_text)
            .filter(|text| !text.is_empty())
            .unwrap_or_else(|| prior.summary.clone())
    } else {
        prior.summary.clone()
    };
    if carried.is_empty() {
        new_transcript.to_string()
    } else {
        format!("{carried}\n\n{new_transcript}")
    }
}

/// The injected summary message for the LLM projection.
pub fn summary_message_text(summary: &str, archive: Option<&SnapcompactArchive>) -> String {
    match archive {
        None => format!(
            "The earlier part of this conversation was compacted. Summary of the previous context:\n\n{summary}"
        ),
        Some(archive) => format!(
            "The earlier part of this conversation was compacted. {summary}\n\n\
             <archive-head>\n{}\n</archive-head>\n\n\
             <archive-tail>\n{}\n</archive-tail>",
            archive.head_text, archive.tail_text
        ),
    }
}

#[cfg(test)]
mod tests;
