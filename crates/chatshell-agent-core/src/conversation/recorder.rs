//! Core persists turns (ADR 12 decision 4): the recorder writes a reply as
//! its turn runs, into a placeholder message the host created under the
//! user's message.
//!
//! What it writes is desktop's saved shape:
//! - the message's content (text with XML thinking tags removed) and its
//!   token count (input plus output, summed over the turn);
//! - `thinking_steps`: API reasoning, one segment per stretch between tool
//!   calls, plus `<think>` text found in content blocks at the block's place;
//! - `content_blocks`: the text written between tool calls, only for a reply
//!   with tool calls (otherwise the content is the whole story);
//! - `tool_calls`: one row per call, pending → running → success or error,
//!   with its measured duration; a call the turn did not finish ends
//!   `cancelled` after a stop and `error` otherwise.
//!
//! Thinking, text and tool calls share one `display_order` sequence, so the
//! saved reply replays the way it streamed. The stream between two tool
//! calls is a gap; within a gap thinking is placed before the text written
//! in it, so a thought joins the step line before it.
//!
//! The reply's row is either a placeholder the host created, or one the
//! recorder writes itself on the turn's first output ([`NewReply`]): a turn
//! that fails before any output then leaves no row behind, not even a
//! tombstone riding the sync snapshots. When the turn ends the message is
//! restamped to the end time (a later session derives the run's duration
//! from it). A turn that produced nothing at all removes the placeholder.
//!
//! A cut-off reply can be continued ([`TurnRecorder::continuing`]): the
//! recorder loads what the reply already holds and appends the new turn's
//! thinking, text and tool calls after it, in the same order sequence, so
//! the reply reads as one answer. A continuation never discards the reply.
//!
//! When the turn did not complete, the recorder writes how it ended on the
//! message ([`ReplyOutcome`]); a completed turn clears it. From the turn's
//! first output until then the outcome is `running` and the reply is listed
//! as this process's ([`crate::store::live_replies`]), so a process killed
//! mid-turn leaves a reply the next launch marks interrupted.
//!
//! A new reply's row that fails to write stays pending: each later output
//! event retries it, the end makes three more attempts,
//! and the other writes wait for the row. A reply that never got its row
//! is reported through [`RecordedReply::error`], so the host does not show
//! it as saved.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use uuid::Uuid;

use super::TurnEvent;
use super::TurnResult;
use super::permission::GateEvent;
use super::platform::{PlatformToolCall, PlatformToolExecutor, ToolCompletion};
use super::request::RequestEvent;
use crate::store::Database;
use crate::store::reply::{ProcessSegment, ReplyToolCall};

/// Attempts at writing a new reply's row when the turn ends, the last
/// chance to keep it; earlier attempts happen on each output event.
const FINAL_ROW_ATTEMPTS: u32 = 3;

/// Pause before retrying the row at the end, doubled on each attempt.
const ROW_RETRY_DELAY: std::time::Duration = std::time::Duration::from_millis(200);

/// Text grown by this much since the last save is saved again.
const SAVE_EVERY_CHARS: usize = 256;

/// Text not saved for this long is saved with the next delta, however
/// little it grew: a process killed mid-reply loses at most this much.
const SAVE_EVERY: std::time::Duration = std::time::Duration::from_millis(500);

/// The prefix of a tool output that reports a failed call (how every tool
/// reports an in-band failure).
const TOOL_ERROR_PREFIX: &str = "Error:";

/// Called after a write that changed the reply's message row (content,
/// timestamps, or its removal), with the conversation id.
pub type ReplyChanged = Arc<dyn Fn(&str) + Send + Sync>;

/// A reply row the recorder writes on the turn's first output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewReply {
    pub id: String,
    pub conversation_id: String,
    /// The user message it answers.
    pub parent_id: String,
    pub sender_type: String,
    pub sender_id: Option<String>,
}

/// What the recorder left in the store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordedReply {
    /// The placeholder was removed: the turn produced nothing to keep.
    pub discarded: bool,
    /// The token count written on the message.
    pub tokens: Option<i64>,
    /// Generated images (data URLs), deduplicated, for the host to store as
    /// attachments of the reply.
    pub images: Vec<String>,
    /// The reply's row could not be written, so nothing of the turn was
    /// saved: the host must not present the reply as saved.
    pub error: Option<String>,
}

/// Stream order of thinking, text and tool calls.
#[derive(Debug, Default)]
struct ProcessOrder {
    next: i32,
    thinking: Vec<ProcessSegment>,
    blocks: Vec<ProcessSegment>,
    gap_thinking: Option<ProcessSegment>,
    gap_text: Option<ProcessSegment>,
    has_tool_calls: bool,
}

impl ProcessOrder {
    fn on_text(&mut self, delta: &str) {
        append(&mut self.gap_text, delta);
    }

    fn on_reasoning(&mut self, delta: &str) {
        append(&mut self.gap_thinking, delta);
    }

    /// A tool call was announced: it closes the gap and takes the next place.
    fn on_tool_call(&mut self) -> i32 {
        self.close_gap();
        self.has_tool_calls = true;
        let order = self.next;
        self.next += 1;
        order
    }

    /// Thinking so far, the open segment included at its provisional place.
    fn thinking(&self) -> Vec<ProcessSegment> {
        let mut out = self.thinking.clone();
        if let Some(open) = self
            .gap_thinking
            .as_ref()
            .filter(|s| !s.content.trim().is_empty())
        {
            out.push(ProcessSegment {
                display_order: self.next,
                ..open.clone()
            });
        }
        out
    }

    /// Text so far, the open segment included, after the gap's thinking.
    fn blocks(&self) -> Vec<ProcessSegment> {
        let mut out = self.blocks.clone();
        if let Some(open) = self
            .gap_text
            .as_ref()
            .filter(|s| !s.content.trim().is_empty())
        {
            out.push(ProcessSegment {
                display_order: self.next + 1,
                ..open.clone()
            });
        }
        out
    }

    fn finish(&mut self) {
        self.close_gap();
    }

    fn close_gap(&mut self) {
        if let Some(segment) = self
            .gap_thinking
            .take()
            .filter(|s| !s.content.trim().is_empty())
        {
            self.thinking.push(ProcessSegment {
                display_order: self.next,
                ..segment
            });
            self.next += 1;
        }
        if let Some(segment) = self
            .gap_text
            .take()
            .filter(|s| !s.content.trim().is_empty())
        {
            self.blocks.push(ProcessSegment {
                display_order: self.next,
                ..segment
            });
            self.next += 1;
        }
    }
}

/// Whether text grown by `unsaved` bytes since a save at `saved_at` is
/// saved again now.
fn due(unsaved: usize, saved_at: std::time::Instant) -> bool {
    unsaved >= SAVE_EVERY_CHARS || (unsaved > 0 && saved_at.elapsed() >= SAVE_EVERY)
}

fn append(slot: &mut Option<ProcessSegment>, delta: &str) {
    if delta.is_empty() {
        return;
    }
    match slot {
        Some(segment) => segment.content.push_str(delta),
        None => {
            *slot = Some(ProcessSegment {
                id: Uuid::now_v7().to_string(),
                content: delta.to_string(),
                display_order: 0,
            })
        }
    }
}

/// Writes one reply while its turn runs. Feed it every event of the turn in
/// order, then [`TurnRecorder::finish`] with how the turn ended.
pub struct TurnRecorder {
    db: Database,
    message_id: String,
    /// The reply's row, still to be written on the first output. It stays
    /// here until a write succeeds, so a failed write is retried.
    pending: Option<NewReply>,
    /// Why the last attempt at writing the pending row failed.
    row_error: Option<String>,
    conversation_id: Option<String>,
    changed: Option<ReplyChanged>,
    order: ProcessOrder,
    tools: Vec<ReplyToolCall>,
    row_ids: RowIds,
    durations: HashMap<String, i64>,
    text: String,
    reasoning: String,
    saved_text: usize,
    saved_reasoning: usize,
    /// When the text and the thinking were last saved.
    saved_text_at: std::time::Instant,
    saved_reasoning_at: std::time::Instant,
    images: Vec<String>,
    /// What the reply held before this turn, when the turn continues it.
    prior: Option<PriorReply>,
    /// The host ended the turn (background time ran out, the app is going
    /// away) rather than the user: a stop records `interrupted`.
    system_stop: bool,
    /// The reply is marked `running` and listed as this process's live
    /// reply ([`crate::store::live_replies`]), from its first output until
    /// its ending is saved.
    live: bool,
    /// When this run's first event arrived: hosts time a run's header from
    /// its first response event, so the saved duration matches what showed.
    run_started: Option<std::time::Instant>,
}

/// What a continued reply already held.
#[derive(Debug, Clone, Default)]
struct PriorReply {
    content: String,
    tokens: Option<i64>,
    /// Tool calls it already held (the first entries of `tools`).
    tool_calls: usize,
    /// How long the runs that wrote it ran ([`Message::duration_ms`]).
    ///
    /// [`Message::duration_ms`]: crate::store::models::Message::duration_ms
    duration_ms: Option<i64>,
    /// How fast the runs that wrote it generated ([`Message::generation`]).
    ///
    /// [`Message::generation`]: crate::store::models::Message::generation
    generation: Option<super::speed::GenerationSpeed>,
}

/// How a reply's turn ended when it did not complete, saved on the message
/// (`messages.outcome`). A completed reply has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyOutcome {
    /// The turn failed after producing output (a dropped connection, a
    /// provider error), or the host ended it.
    Interrupted,
    /// The last model call stopped at its output token limit.
    OutputLimited,
    /// The user stopped the turn.
    Stopped,
}

impl ReplyOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Interrupted => "interrupted",
            Self::OutputLimited => "output_limited",
            Self::Stopped => "stopped",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "interrupted" => Some(Self::Interrupted),
            "output_limited" => Some(Self::OutputLimited),
            "stopped" => Some(Self::Stopped),
            _ => None,
        }
    }

    /// How a turn that ended as `end` left its reply (`None`: complete).
    /// `system_stop`: a cancellation came from the host, not the user.
    pub fn of(end: TurnEnd<'_>, system_stop: bool) -> Option<Self> {
        let stopped = if system_stop {
            Self::Interrupted
        } else {
            Self::Stopped
        };
        match end {
            TurnEnd::Stopped => Some(stopped),
            TurnEnd::Failed => Some(Self::Interrupted),
            TurnEnd::Settled(result) if result.cancelled => Some(stopped),
            TurnEnd::Settled(result) if result.interrupted.is_some() => Some(Self::Interrupted),
            TurnEnd::Settled(result) if result.output_limited => Some(Self::OutputLimited),
            TurnEnd::Settled(_) => None,
        }
    }
}

impl TurnRecorder {
    /// Record into `message_id`, a placeholder the host created.
    pub fn new(db: Database, message_id: impl Into<String>) -> Self {
        Self {
            db,
            message_id: message_id.into(),
            pending: None,
            row_error: None,
            conversation_id: None,
            changed: None,
            order: ProcessOrder::default(),
            tools: Vec::new(),
            row_ids: RowIds::default(),
            durations: HashMap::new(),
            text: String::new(),
            reasoning: String::new(),
            saved_text: 0,
            saved_reasoning: 0,
            saved_text_at: std::time::Instant::now(),
            saved_reasoning_at: std::time::Instant::now(),
            images: Vec::new(),
            prior: None,
            system_stop: false,
            live: false,
            run_started: None,
        }
    }

    /// Continue `message_id`, a saved reply that was cut off: the new
    /// turn's thinking, text and tool calls go after what it holds, its
    /// text is appended to the reply's content and its tokens added to the
    /// count. The reply is kept even when the turn adds nothing.
    pub async fn continuing(db: Database, message_id: impl Into<String>) -> anyhow::Result<Self> {
        let message_id = message_id.into();
        let message = db
            .get_message(&message_id)
            .await?
            .ok_or_else(|| anyhow::anyhow!("Message {message_id} is not a live message"))?;
        if message.sender_type == "user" {
            anyhow::bail!("Message {message_id} is a user message, not a reply");
        }
        let steps = db.message_steps(&message_id).await?;
        let mut recorder = Self::new(db, message_id);
        recorder.conversation_id = message.conversation_id.clone();
        let mut order = ProcessOrder {
            has_tool_calls: !steps.tool_calls.is_empty(),
            thinking: steps.thinking.clone(),
            blocks: steps.content_blocks.clone(),
            ..ProcessOrder::default()
        };
        order.next = steps
            .thinking
            .iter()
            .chain(&steps.content_blocks)
            .map(|s| s.display_order)
            .chain(steps.tool_calls.iter().map(|c| c.display_order))
            .max()
            .map_or(0, |max| max + 1);
        // A reply without tool calls keeps its text only as content. Should
        // the continuation call a tool, that text becomes the first block,
        // before the new steps.
        if !order.has_tool_calls && !message.content.trim().is_empty() {
            order.blocks.push(ProcessSegment {
                id: Uuid::now_v7().to_string(),
                content: message.content.clone(),
                display_order: order.next,
            });
            order.next += 1;
        }
        recorder.order = order;
        recorder.prior = Some(PriorReply {
            content: message.content,
            tokens: message.tokens,
            tool_calls: steps.tool_calls.len(),
            duration_ms: message.duration_ms,
            generation: message.generation,
        });
        recorder.tools = steps.tool_calls;
        Ok(recorder)
    }

    /// The seam after the text a continued reply ends with, to fix how the
    /// continuation's text joins it
    /// ([`super::continuation_seam::ContinuationSeam`]). `None` for a new
    /// reply, or one whose last step is not text (a tool call).
    pub fn continuation_seam(&self) -> Option<super::continuation_seam::ContinuationSeam> {
        let prior = self.prior.as_ref()?;
        let last_block = self.order.blocks.iter().max_by_key(|b| b.display_order)?;
        let last_tool = self.tools.iter().map(|c| c.display_order).max();
        if last_tool.is_some_and(|tool| tool > last_block.display_order) {
            return None;
        }
        // The content holds all the reply's text, untrimmed: its end is
        // where the continuation's text goes.
        super::continuation_seam::ContinuationSeam::after(&prior.content)
    }

    /// The host, not the user, ended the turn: a stop is saved as
    /// [`ReplyOutcome::Interrupted`], so the reply can be continued.
    pub fn mark_system_stop(&mut self) {
        self.system_stop = true;
    }

    /// The reply's content: what it held before this turn, then `text`.
    fn joined(&self, text: &str) -> String {
        match &self.prior {
            Some(prior) => format!("{}{text}", prior.content),
            None => text.to_string(),
        }
    }

    /// Record into a new reply, written on the turn's first output.
    pub fn new_reply(db: Database, reply: NewReply) -> Self {
        let mut recorder = Self::new(db, reply.id.clone());
        recorder.conversation_id = Some(reply.conversation_id.clone());
        recorder.pending = Some(reply);
        recorder
    }

    /// Report message-row writes (a host refreshing its views).
    pub fn on_change(mut self, changed: ReplyChanged) -> Self {
        self.changed = Some(changed);
        self
    }

    pub fn message_id(&self) -> &str {
        &self.message_id
    }

    /// Use `ids` for the tool calls' row ids (a host that built the turn's
    /// gate and events with them first).
    pub fn with_row_ids(mut self, ids: RowIds) -> Self {
        self.row_ids = ids;
        self
    }

    /// The tool calls' row ids, shared with whoever reports the turn.
    pub fn row_ids(&self) -> RowIds {
        self.row_ids.clone()
    }

    /// Save what `event` changed. Write failures are logged, never fatal:
    /// the turn goes on and the final write repeats everything. While a new
    /// reply's row is not written, each output event retries it and the
    /// other writes wait for it.
    pub async fn record(&mut self, event: &RequestEvent) {
        self.run_started.get_or_insert_with(std::time::Instant::now);
        if matches!(
            event,
            RequestEvent::Turn(
                TurnEvent::TextDelta { .. }
                    | TurnEvent::ReasoningDelta { .. }
                    | TurnEvent::ToolCallQueued { .. }
                    | TurnEvent::Image { .. }
            )
        ) && self.ensure_row().await
        {
            self.mark_live().await;
        }
        match event {
            RequestEvent::Turn(TurnEvent::TextDelta { text }) => {
                self.text.push_str(text);
                self.order.on_text(text);
                if due(self.text.len() - self.saved_text, self.saved_text_at) {
                    self.saved_text = self.text.len();
                    self.saved_text_at = std::time::Instant::now();
                    self.save_content(&self.joined(&self.text), None).await;
                }
            }
            RequestEvent::Turn(TurnEvent::ReasoningDelta { text }) => {
                self.reasoning.push_str(text);
                self.order.on_reasoning(text);
                if due(
                    self.reasoning.len() - self.saved_reasoning,
                    self.saved_reasoning_at,
                ) {
                    self.saved_reasoning = self.reasoning.len();
                    self.saved_reasoning_at = std::time::Instant::now();
                    self.save_process_text(false).await;
                }
            }
            RequestEvent::Turn(TurnEvent::ToolCallQueued {
                id,
                call_id,
                name,
                arguments_json,
            }) => {
                let display_order = self.order.on_tool_call();
                let row_id = self.row_ids.assign(id);
                // The row id is ours; the provider's id is what the next turn
                // replays, so it is kept as the call id.
                let call_id = call_id
                    .clone()
                    .filter(|call_id| !call_id.is_empty())
                    .or_else(|| (row_id != *id).then(|| id.clone()));
                let call = ReplyToolCall {
                    id: row_id,
                    call_id,
                    tool_name: name.clone(),
                    tool_input: Some(arguments_json.clone()),
                    tool_output: None,
                    status: "pending".into(),
                    error: None,
                    duration_ms: None,
                    display_order,
                    completed_at: None,
                };
                self.save_tool(&call).await;
                self.tools.push(call);
                self.save_process_text(false).await;
            }
            RequestEvent::ToolCallRunning { id } => {
                if let Some(call) = self.tool_mut(id) {
                    call.status = "running".into();
                    let call = call.clone();
                    self.save_tool(&call).await;
                }
            }
            // Progress is live status only; the saved call keeps its result.
            RequestEvent::ToolCallProgress { .. } => {}
            RequestEvent::ToolCallFinished { id, duration_ms } => {
                if let Some(ms) = duration_ms {
                    self.durations
                        .insert(id.clone(), i64::try_from(*ms).unwrap_or(i64::MAX));
                }
            }
            RequestEvent::Turn(TurnEvent::ToolCallCompleted { id, output }) => {
                let duration = self.durations.remove(id);
                if let Some(call) = self.tool_mut(id) {
                    // A denied call never ran: record it as failed, not as
                    // a success whose output happens to be the denial.
                    let failed = output.starts_with(TOOL_ERROR_PREFIX)
                        || output.starts_with(crate::gate::PERMISSION_DENIED_PREFIX);
                    call.tool_output = Some(output.clone());
                    call.status = if failed { "error" } else { "success" }.into();
                    call.error = failed.then(|| output.clone());
                    call.duration_ms = duration.or(call.duration_ms);
                    call.completed_at = Some(chrono::Utc::now().to_rfc3339());
                    let call = call.clone();
                    self.save_tool(&call).await;
                }
            }
            RequestEvent::Turn(TurnEvent::Image { data_url }) => {
                if !is_duplicate_image(&self.images, data_url) {
                    self.images.push(data_url.clone());
                }
            }
        }
    }

    /// Write the reply's final state. Calls still open end `cancelled`
    /// after a stop and `error` when the turn failed.
    pub async fn finish(mut self, end: TurnEnd<'_>) -> RecordedReply {
        let saved = self.finish_reply(end).await;
        // The ending replaced `running` (or the row is gone): the reply is
        // no longer this process's to sweep. Kept listed when the ending
        // failed to save, so the next launch marks it interrupted.
        if self.live
            && saved.1
            && let Err(error) = self.db.release_live_reply(&self.message_id).await
        {
            tracing::warn!(
                "📝 [recorder] Releasing {} failed: {error:#}",
                self.message_id
            );
        }
        saved.0
    }

    /// [`Self::finish`]'s writes; also whether the ending was saved.
    async fn finish_reply(&mut self, end: TurnEnd<'_>) -> (RecordedReply, bool) {
        let result = match end {
            TurnEnd::Settled(result) => Some(result),
            TurnEnd::Failed | TurnEnd::Stopped => None,
        };
        let parsed = crate::thinking::parse_thinking_content(&self.text);
        let from_result = result
            .map(|r| r.content.clone())
            .filter(|c| !c.trim().is_empty());
        let content = match (&self.prior, from_result) {
            // A continuation's streamed text went through its seam; the
            // result's text did not, so it would undo the join.
            // Its leading space is part of the join: keep the text untrimmed.
            (Some(_), _) if !parsed.content.trim().is_empty() => {
                if parsed.thinking_content.is_some() {
                    parsed.content
                } else {
                    self.text.clone()
                }
            }
            (Some(prior), Some(text)) => {
                match super::continuation_seam::ContinuationSeam::after(&prior.content) {
                    Some(mut seam) => {
                        let mut joined = seam.push(&text);
                        joined.push_str(&seam.flush());
                        joined
                    }
                    None => text,
                }
            }
            (_, from_result) => from_result.unwrap_or(parsed.content),
        };
        let reasoning = result
            .and_then(|r| r.reasoning.clone())
            .or_else(|| (!self.reasoning.trim().is_empty()).then(|| self.reasoning.clone()))
            .or(parsed.thinking_content);
        // Reasoning that came only with the result is one thinking segment,
        // unless it is the `<think>` text the blocks give up at the end.
        let thinking_in_blocks = self.order.has_tool_calls
            && self.order.blocks().iter().any(|block| {
                crate::thinking::parse_thinking_content(&block.content)
                    .thinking_content
                    .is_some()
            });
        if self.reasoning.trim().is_empty()
            && !thinking_in_blocks
            && let Some(reasoning) = reasoning.as_deref().filter(|r| !r.trim().is_empty())
        {
            self.order.on_reasoning(reasoning);
        }
        self.order.finish();

        let has_output = !content.trim().is_empty()
            || reasoning.as_deref().is_some_and(|r| !r.trim().is_empty())
            || self.tools.len() > self.prior.as_ref().map_or(0, |p| p.tool_calls)
            || !self.images.is_empty();
        if !has_output && self.prior.is_some() {
            // A continuation that added nothing leaves the reply as it was,
            // still cut off.
            let outcome =
                ReplyOutcome::of(end, self.system_stop).or(Some(ReplyOutcome::Interrupted));
            let saved = self.save_outcome(outcome).await;
            self.notify().await;
            return (
                RecordedReply {
                    discarded: false,
                    tokens: self.prior.as_ref().and_then(|p| p.tokens),
                    images: Vec::new(),
                    error: None,
                },
                saved,
            );
        }
        if !has_output {
            self.discard().await;
            return (
                RecordedReply {
                    discarded: true,
                    tokens: None,
                    images: Vec::new(),
                    error: None,
                },
                true,
            );
        }

        // Output that arrived only with the result (a provider that does
        // not stream) writes the row now; a row that failed to write gets
        // its last attempts.
        let mut delay = ROW_RETRY_DELAY;
        for attempt in 1..=FINAL_ROW_ATTEMPTS {
            if self.ensure_row().await {
                break;
            }
            if attempt < FINAL_ROW_ATTEMPTS {
                tokio::time::sleep(delay).await;
                delay *= 2;
            }
        }
        let tokens = result
            .map(|r| r.usage.input_tokens + r.usage.output_tokens)
            .filter(|t| *t > 0)
            .map(|t| i64::try_from(t).unwrap_or(i64::MAX));
        // A continuation's count covers both turns.
        let tokens = match self.prior.as_ref().and_then(|p| p.tokens) {
            Some(prior) => Some(prior.saturating_add(tokens.unwrap_or(0))),
            None => tokens,
        };
        if self.pending.is_some() {
            let error = self
                .row_error
                .take()
                .unwrap_or_else(|| "the reply's row was not written".into());
            tracing::error!(
                "📝 [recorder] Reply {} was not saved: {error}",
                self.message_id
            );
            return (
                RecordedReply {
                    discarded: false,
                    tokens,
                    images: std::mem::take(&mut self.images),
                    error: Some(error),
                },
                true,
            );
        }
        let cancelled = match end {
            TurnEnd::Settled(result) => result.cancelled,
            TurnEnd::Failed => false,
            TurnEnd::Stopped => true,
        };
        for call in &mut self.tools {
            if call.status == "pending" || call.status == "running" {
                call.status = if cancelled { "cancelled" } else { "error" }.into();
            }
        }
        for call in self.tools.clone() {
            self.save_tool(&call).await;
        }

        let content = self.joined(&content);
        self.save_content(&content, tokens).await;
        let generation = super::speed::merge_speed(
            self.prior.as_ref().and_then(|p| p.generation),
            result.and_then(|r| r.speed),
        );
        if let Some(generation) = generation
            && let Err(error) = self
                .db
                .set_message_generation(&self.message_id, &generation)
                .await
        {
            tracing::warn!(
                "📝 [recorder] Saving the generation speed of {} failed: {error:#}",
                self.message_id
            );
        }
        self.save_process_text(true).await;
        let saved = self
            .save_outcome(ReplyOutcome::of(end, self.system_stop))
            .await;
        if let Err(error) = self.db.restamp_message(&self.message_id, None).await {
            tracing::warn!(
                "📝 [recorder] Restamping {} failed: {error:#}",
                self.message_id
            );
        }
        self.notify().await;
        (
            RecordedReply {
                discarded: false,
                tokens,
                images: std::mem::take(&mut self.images),
                error: None,
            },
            saved,
        )
    }

    /// The row of the call the turn reports as `id`.
    fn tool_mut(&mut self, id: &str) -> Option<&mut ReplyToolCall> {
        let row_id = self.row_ids.get(id)?;
        self.tools.iter_mut().find(|call| call.id == row_id)
    }

    async fn conversation_id(&mut self) -> Option<String> {
        if self.conversation_id.is_none() {
            self.conversation_id = self
                .db
                .get_message(&self.message_id)
                .await
                .ok()
                .flatten()
                .and_then(|message| message.conversation_id);
        }
        self.conversation_id.clone()
    }

    async fn notify(&mut self) {
        if self.changed.is_none() {
            return;
        }
        if let Some(conversation_id) = self.conversation_id().await
            && let Some(changed) = &self.changed
        {
            changed(&conversation_id);
        }
    }

    /// How long the runs that wrote the reply ran, this one included:
    /// what it held before, plus this run from its first event. `None`
    /// before this run's first event when the reply held none.
    fn duration_ms(&self) -> Option<i64> {
        let prior = self.prior.as_ref().and_then(|p| p.duration_ms);
        match self.run_started {
            Some(started) => {
                let run = i64::try_from(started.elapsed().as_millis()).unwrap_or(i64::MAX);
                Some(prior.unwrap_or(0).saturating_add(run))
            }
            None => prior,
        }
    }

    /// Save [`Self::duration_ms`]; a failure is logged, the next save repeats it.
    async fn save_duration(&self) {
        if self.pending.is_some() {
            return;
        }
        let Some(duration_ms) = self.duration_ms() else {
            return;
        };
        if let Err(error) = self
            .db
            .set_message_duration(&self.message_id, duration_ms)
            .await
        {
            tracing::warn!(
                "📝 [recorder] Saving the duration of {} failed: {error:#}",
                self.message_id
            );
        }
    }

    async fn save_content(&mut self, content: &str, tokens: Option<i64>) {
        if self.pending.is_some() {
            return;
        }
        match self
            .db
            .update_message_content(&self.message_id, content, tokens)
            .await
        {
            Ok(()) => {
                self.save_duration().await;
                self.notify().await
            }
            Err(error) => {
                tracing::warn!("📝 [recorder] Saving {} failed: {error:#}", self.message_id)
            }
        }
    }

    /// Save how the turn ended; `false` when the write failed.
    async fn save_outcome(&self, outcome: Option<ReplyOutcome>) -> bool {
        if self.pending.is_some() {
            return true;
        }
        match self
            .db
            .set_message_outcome(&self.message_id, outcome.map(ReplyOutcome::as_str))
            .await
        {
            Ok(()) => true,
            Err(error) => {
                tracing::warn!(
                    "📝 [recorder] Saving the outcome of {} failed: {error:#}",
                    self.message_id
                );
                false
            }
        }
    }

    /// On the first output with the row written: mark the reply `running`
    /// and list it as this process's, so a process killed mid-turn leaves
    /// it for the next launch to mark interrupted.
    async fn mark_live(&mut self) {
        if self.live {
            return;
        }
        match self.db.track_live_reply(&self.message_id).await {
            Ok(()) => self.live = true,
            Err(error) => tracing::warn!(
                "📝 [recorder] Marking {} as running failed: {error:#}",
                self.message_id
            ),
        }
    }

    async fn save_tool(&self, call: &ReplyToolCall) {
        if self.pending.is_some() {
            return;
        }
        if let Err(error) = self.db.put_reply_tool_call(&self.message_id, call).await {
            tracing::warn!(
                "📝 [recorder] Saving tool call {} failed: {error:#}",
                call.id
            );
        }
    }

    /// Thinking, and for a reply with tool calls the text between them. At
    /// the end, `<think>` text inside a block becomes its own thinking
    /// segment at the block's place.
    async fn save_process_text(&self, last: bool) {
        if self.pending.is_some() {
            return;
        }
        let mut thinking = self.order.thinking();
        let blocks = if self.order.has_tool_calls {
            let mut blocks = Vec::new();
            for block in self.order.blocks() {
                if !last {
                    blocks.push(block);
                    continue;
                }
                let parsed = crate::thinking::parse_thinking_content(&block.content);
                if let Some(extracted) = parsed.thinking_content.filter(|t| !t.trim().is_empty()) {
                    thinking.push(ProcessSegment {
                        id: Uuid::now_v7().to_string(),
                        content: extracted,
                        display_order: block.display_order,
                    });
                }
                if !parsed.content.trim().is_empty() {
                    blocks.push(ProcessSegment {
                        content: parsed.content,
                        ..block
                    });
                }
            }
            blocks
        } else {
            Vec::new()
        };
        thinking.sort_by_key(|segment| segment.display_order);
        if let Err(error) = self
            .db
            .replace_reply_process_text(&self.message_id, &thinking, &blocks)
            .await
        {
            tracing::warn!(
                "📝 [recorder] Saving the process of {} failed: {error:#}",
                self.message_id
            );
        }
        // A long think saves no text: its time is kept here.
        if !last {
            self.save_duration().await;
        }
    }

    /// Write the reply's row if it is still pending. `true` once the row
    /// exists; after a failure the row stays pending for the next attempt.
    async fn ensure_row(&mut self) -> bool {
        let Some(reply) = self.pending.as_ref() else {
            return true;
        };
        let created = self
            .db
            .create_message_with_id(
                reply.id.clone(),
                crate::store::models::CreateMessageRequest {
                    conversation_id: Some(reply.conversation_id.clone()),
                    parent_id: Some(reply.parent_id.clone()),
                    sender_type: reply.sender_type.clone(),
                    sender_id: reply.sender_id.clone(),
                    content: String::new(),
                    tokens: None,
                },
            )
            .await;
        match created {
            Ok(_) => {
                let reply = self.pending.take().expect("pending reply checked above");
                self.row_error = None;
                if let Some(changed) = &self.changed {
                    changed(&reply.conversation_id);
                }
                true
            }
            Err(error) => {
                tracing::warn!("📝 [recorder] Writing reply {} failed: {error:#}", reply.id);
                self.row_error = Some(format!("{error:#}"));
                false
            }
        }
    }

    async fn discard(&mut self) {
        if self.pending.take().is_some() {
            // Never written: nothing to remove.
            return;
        }
        let Some(conversation_id) = self.conversation_id().await else {
            return;
        };
        match self
            .db
            .delete_messages_from(&conversation_id, &self.message_id)
            .await
        {
            Ok(()) => {
                if let Some(changed) = &self.changed {
                    changed(&conversation_id);
                }
            }
            Err(error) => {
                tracing::warn!(
                    "📝 [recorder] Discarding {} failed: {error:#}",
                    self.message_id
                )
            }
        }
    }
}

/// How a recorded turn ended.
#[derive(Clone, Copy, Debug)]
pub enum TurnEnd<'a> {
    /// The turn settled with a result (which may itself be a stop).
    Settled(&'a TurnResult),
    /// The turn failed without a result.
    Failed,
    /// The user stopped the turn before it had a result.
    Stopped,
}

/// Row id per tool call id. Every row gets a UUID v7 (database keys are
/// UUID v7; provider ids repeat across replies on local servers, `call_0`).
/// The provider's id is saved as the row's `call_id`, which the next turn
/// replays, so ids a provider validates on replay (Responses API `fc_`
/// items, Mistral's nine-character ids) go back unchanged. A recorded turn
/// reports its calls under their row ids everywhere (stream events, gate
/// cards, the host's tool calls), so what a host shows live is what it
/// reads back.
#[derive(Clone, Default)]
pub struct RowIds(Arc<Mutex<HashMap<String, String>>>);

impl RowIds {
    /// The row id for `id`, assigned on first sight.
    pub fn assign(&self, id: &str) -> String {
        let mut ids = self.0.lock().unwrap();
        if let Some(row_id) = ids.get(id) {
            return row_id.clone();
        }
        let row_id = row_id_for(id);
        ids.insert(id.to_string(), row_id.clone());
        if row_id != id {
            // Events already carrying the row id map to it unchanged.
            ids.insert(row_id.clone(), row_id.clone());
        }
        row_id
    }

    /// The row id assigned to `id`, if any.
    pub fn get(&self, id: &str) -> Option<String> {
        self.0.lock().unwrap().get(id).cloned()
    }

    /// `event` with its tool call id replaced by the row id.
    pub fn map_event(&self, event: RequestEvent) -> RequestEvent {
        match event {
            RequestEvent::Turn(TurnEvent::ToolCallQueued {
                id,
                call_id,
                name,
                arguments_json,
            }) => {
                let row_id = self.assign(&id);
                // The provider's id stays with the call as its replay id.
                let call_id = call_id
                    .filter(|call_id| !call_id.is_empty())
                    .or_else(|| (row_id != id).then_some(id));
                RequestEvent::Turn(TurnEvent::ToolCallQueued {
                    id: row_id,
                    call_id,
                    name,
                    arguments_json,
                })
            }
            RequestEvent::Turn(TurnEvent::ToolCallCompleted { id, output }) => {
                RequestEvent::Turn(TurnEvent::ToolCallCompleted {
                    id: self.assign(&id),
                    output,
                })
            }
            RequestEvent::ToolCallRunning { id } => RequestEvent::ToolCallRunning {
                id: self.assign(&id),
            },
            RequestEvent::ToolCallFinished { id, duration_ms } => RequestEvent::ToolCallFinished {
                id: self.assign(&id),
                duration_ms,
            },
            RequestEvent::ToolCallProgress {
                id,
                message,
                fraction,
            } => RequestEvent::ToolCallProgress {
                id: self.assign(&id),
                message,
                fraction,
            },
            other => other,
        }
    }

    /// A gate event with the `tool_call_id` of its payload replaced.
    pub fn map_gate(&self, mut event: GateEvent) -> GateEvent {
        let id = event
            .payload
            .get("tool_call_id")
            .and_then(serde_json::Value::as_str)
            .map(str::to_string);
        if let Some(id) = id {
            event.payload["tool_call_id"] = serde_json::Value::String(self.assign(&id));
        }
        event
    }

    /// `executor` receiving its calls under their row ids.
    pub fn executor(
        &self,
        executor: Arc<dyn PlatformToolExecutor>,
    ) -> Arc<dyn PlatformToolExecutor> {
        Arc::new(RowIdExecutor {
            ids: self.clone(),
            inner: executor,
        })
    }
}

struct RowIdExecutor {
    ids: RowIds,
    inner: Arc<dyn PlatformToolExecutor>,
}

impl PlatformToolExecutor for RowIdExecutor {
    fn execute(&self, mut call: PlatformToolCall, completion: Arc<ToolCompletion>) {
        if !call.id.is_empty() {
            call.id = self.ids.assign(&call.id);
        }
        self.inner.execute(call, completion);
    }
}

/// A tool call's row id: the id itself when it is already a row id (a
/// UUID v7, as events a host replays carry), else a new UUID v7.
fn row_id_for(id: &str) -> String {
    match Uuid::parse_str(id) {
        Ok(uuid) if uuid.get_version_num() == 7 => id.to_string(),
        _ => Uuid::now_v7().to_string(),
    }
}

/// Heuristic duplicate detection for streamed images. The API may re-send
/// the same image with slightly different encoding (OpenRouter Gemini
/// streams the image once, then echoes a re-encoded copy with the finish
/// chunk): an exact match, or a length within 2%.
pub fn is_duplicate_image(images: &[String], data_url: &str) -> bool {
    let new_len = data_url.len();
    images.iter().any(|existing| {
        if existing == data_url {
            return true;
        }
        let existing_len = existing.len();
        let diff = new_len.abs_diff(existing_len);
        diff * 100 < existing_len.max(1) * 2
    })
}

#[cfg(test)]
mod tests;
