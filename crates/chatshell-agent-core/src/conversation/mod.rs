//! The shared agent turn loop.
//!
//! [`run_turn`] drives one user turn through rig's multi-turn stream: model
//! calls, server-side tool execution (tools registered on the [`Agent`]), and
//! the follow-up model calls, until the model answers without tools or the
//! turn cap is hit. Every host runs this loop: desktop directly, the mobile
//! clients through the FFI session. Hosts observe the turn through a
//! [`TurnSink`] and receive a [`TurnResult`] at the end.
//!
//! Behavior carried over from desktop's former `stream_agent_with`:
//! - cancellation takes effect immediately, even while a tool runs;
//! - reasoning is aggregated per correlator id, so a completed block
//!   supersedes its already-forwarded deltas without duplicating text;
//! - transient stream errors are retried up to three in a row; an error
//!   after output ends the turn with the partial content marked interrupted;
//! - XML thinking tags in the text are extracted when the API sent no
//!   reasoning.
//!
//! The final call of the turn's budget runs with tools disabled and asks
//! the model to summarize (see [`limit`]), so hitting the cap ends the turn
//! on an answer rather than mid-task.

pub mod ask_user;
pub mod continuation_seam;
pub mod limit;
pub mod mcp;
pub mod permission;
pub mod platform;
pub mod progress;
pub mod recorder;
pub mod request;
pub mod run_ending;
pub mod session;
pub mod skills;
pub mod speed;
pub mod unknown_tool;

use futures::StreamExt;
use rig::agent::{Agent, MultiTurnStreamItem};
use rig::completion::{FinishReason, Message, PromptError};
use rig::message::{AssistantContent, DocumentSourceKind, Image};
use rig::streaming::{Item, StreamEvent};
use tokio_util::sync::CancellationToken;

use crate::thinking::parse_thinking_content;
use crate::types::AgentError;

/// Model-call cap for a chat turn, on every platform. The last call is the
/// tool-free summary call.
pub const MAX_TURNS: usize = 1000;

const MAX_CONSECUTIVE_ERRORS: u32 = 3;

/// One observable step of a turn, in stream order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TurnEvent {
    TextDelta {
        text: String,
    },
    ReasoningDelta {
        text: String,
    },
    /// The model requested a tool call. rig announces a model call's whole
    /// batch before running any of it.
    ToolCallQueued {
        id: String,
        call_id: Option<String>,
        name: String,
        arguments_json: String,
    },
    /// A tool call's output. rig releases a batch's results together after
    /// the batch ran; per-call timing comes from [`progress::ToolProgressHook`].
    ToolCallCompleted {
        id: String,
        output: String,
    },
    /// A generated image, as a data URL (or remote URL).
    Image {
        data_url: String,
    },
}

/// Where a turn reports its events. Returning `false` stops the turn, which
/// then ends as cancelled with the content received so far.
pub trait TurnSink: Send {
    fn emit(&mut self, event: TurnEvent) -> bool;
}

impl<F> TurnSink for F
where
    F: FnMut(TurnEvent) -> bool + Send,
{
    fn emit(&mut self, event: TurnEvent) -> bool {
        self(event)
    }
}

/// Who reports a turn's stream errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamErrors {
    /// [`run_turn`] logs them at error level (chat turns).
    Log,
    /// The caller does: they arrive in the result and are logged here at
    /// debug only, for callers whose failures are routine and handled
    /// (such as the auto-mode judge's capability probe).
    Caller,
}

/// How a turn runs.
#[derive(Debug, Clone)]
pub struct TurnOptions {
    /// Model-call cap for the turn (rig `max_turns`).
    pub max_turns: usize,
    pub errors: StreamErrors,
    /// Prefix for log lines, typically a conversation or request label.
    pub log_prefix: String,
}

impl TurnOptions {
    pub fn new(max_turns: usize, log_prefix: impl Into<String>) -> Self {
        Self {
            max_turns,
            errors: StreamErrors::Log,
            log_prefix: log_prefix.into(),
        }
    }

    pub fn with_errors(mut self, errors: StreamErrors) -> Self {
        self.errors = errors;
        self
    }
}

/// Token usage reported by the provider for the whole turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TurnUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

/// The settled outcome of a turn that produced output (or was cancelled).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TurnResult {
    /// Visible text with XML thinking tags removed.
    pub content: String,
    /// API reasoning, or the XML thinking content when the API sent none.
    pub reasoning: Option<String>,
    pub usage: TurnUsage,
    /// How fast the model generated, over the turn's model calls.
    pub speed: Option<speed::GenerationSpeed>,
    /// The turn was stopped by the cancellation token or the sink.
    pub cancelled: bool,
    /// The last model call stopped at `max_tokens`; the reply is partial.
    pub output_limited: bool,
    /// The provider error that ended the turn after it produced output.
    /// Never set on a cancelled turn.
    pub interrupted: Option<String>,
}

/// Strip internal error prefixes (e.g. "CompletionError: ProviderError: ")
/// to produce a cleaner user-facing message.
pub fn strip_internal_prefixes(error: &str) -> String {
    let mut s = error;
    for prefix in &[
        "CompletionError: ",
        "ProviderError: ",
        "Error sending request: ",
        "HTTP error: ",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
        }
    }
    s.to_string()
}

/// Phrases of transport errors: the connection dropped, timed out or never
/// reached the network, as opposed to the provider answering with an error.
const CONNECTION_ERROR_PHRASES: &[&str] = &[
    "error decoding response body",
    "error reading a body from connection",
    "error sending request",
    "connection reset",
    "connection aborted",
    "connection closed",
    "connection was lost",
    "broken pipe",
    "network is unreachable",
    "network is down",
    "not connected to the internet",
    "internet connection appears to be offline",
    "timed out",
    "unexpected eof",
    "end of file before message length reached",
    "incomplete message",
    "dns error",
    "failed to lookup address",
];

/// Whether a turn's error message says the connection failed (dropped,
/// timed out, no network) rather than the provider refusing the request.
/// A reply cut off this way can simply be continued once the connection is
/// back.
pub fn is_connection_error(error: &str) -> bool {
    let error = error.to_lowercase();
    CONNECTION_ERROR_PHRASES
        .iter()
        .any(|phrase| error.contains(phrase))
}

/// Extract inline assistant images as data URLs, from the final aggregated
/// response content.
pub fn image_data_urls(content: &[AssistantContent]) -> Vec<String> {
    content
        .iter()
        .filter_map(|item| match item {
            AssistantContent::Image(Image {
                data: DocumentSourceKind::Base64(b64),
                media_type,
                ..
            }) => {
                let mime = media_type
                    .as_ref()
                    .map(|mt| rig::message::MimeType::to_mime_type(mt).to_string())
                    .unwrap_or_else(|| "image/png".to_string());
                Some(format!("data:{mime};base64,{b64}"))
            }
            AssistantContent::Image(Image {
                data: DocumentSourceKind::Url(url),
                ..
            }) => Some(url.clone()),
            _ => None,
        })
        .collect()
}

/// The run stopped because the model-call budget ran out: rig refused a
/// further call, or the final-call hook refused tools on the last one.
fn is_turn_limit_end(error: &PromptError) -> bool {
    match error {
        PromptError::MaxTurns { .. } => true,
        PromptError::Cancelled { reason, .. } => reason == limit::TURN_LIMIT_STOP,
        _ => false,
    }
}

/// Tool calls of one model call that may run at once. Only calls whose
/// footprints do not conflict share the slots: see [`run_turn`].
pub const TOOL_CONCURRENCY: usize = crate::tool_concurrency::MAX_PARALLEL_TOOL_CALLS;

macro_rules! stream_error {
    ($errors:expr, $($arg:tt)*) => {
        match $errors {
            StreamErrors::Log => tracing::error!($($arg)*),
            StreamErrors::Caller => tracing::debug!($($arg)*),
        }
    };
}

/// Feed a stream item to the turn's [`speed::SpeedMeter`].
fn time_output<E>(
    meter: &mut speed::SpeedMeter,
    call_start: &speed::CallStartHook,
    item: &Result<MultiTurnStreamItem, E>,
) {
    let now = std::time::Instant::now();
    let request_at = call_start.latest();
    match item {
        Ok(MultiTurnStreamItem::StreamAssistantItem(Item::Event(event))) => match event {
            StreamEvent::Text { text, .. } => meter.output(now, request_at, text, false),
            StreamEvent::Reasoning { text, .. } => meter.output(now, request_at, text, true),
            StreamEvent::Arguments { json, .. } => meter.output(now, request_at, json, false),
            StreamEvent::End { content, .. } => {
                let (text, reasoning) = match content {
                    AssistantContent::Text(text) => (text.text.clone(), false),
                    AssistantContent::Reasoning(reasoning) => (reasoning.text.clone(), true),
                    AssistantContent::ToolCall(call) => (
                        serde_json::to_string(&call.function.arguments).unwrap_or_default(),
                        false,
                    ),
                    _ => (String::new(), false),
                };
                meter.part_ended(now, request_at, &text, reasoning);
            }
            _ => {}
        },
        Ok(MultiTurnStreamItem::CompletionCall(call)) => {
            meter.call_finished(now, request_at, &call.usage)
        }
        _ => {}
    }
}

/// Run one turn of `agent` over `prompt` and `history`.
///
/// Errors only when the turn produced no output before failing; otherwise
/// the partial output is returned with [`TurnResult::interrupted`] set.
pub async fn run_turn(
    agent: Agent,
    prompt: Message,
    history: Vec<Message>,
    cancellation: &CancellationToken,
    options: &TurnOptions,
    sink: &mut dyn TurnSink,
) -> Result<TurnResult, AgentError> {
    let log_prefix = options.log_prefix.as_str();
    let errors = options.errors;
    tracing::info!("🤖 [{}] Agent created, starting stream chat", log_prefix);

    let mut request = agent
        .prompt(prompt)
        .history(history)
        .max_turns(options.max_turns)
        // Calls that only read (web, files, skills, MCP catalogs) run side
        // by side; any other call, such as bash or write acting on the
        // workspace, waits for every earlier call and holds back every
        // later one, so it runs alone and in call order
        // (`tool_concurrency::footprint`). Approvals stay one at a time:
        // the permission gate escalates one call at a time. Results still
        // reach the model and the hosts in call order, once the reply's
        // calls have all settled.
        .tool_concurrency(TOOL_CONCURRENCY)
        .ordered_by_footprint(true);
    if let Some(hook) = limit::FinalCallHook::for_budget(options.max_turns) {
        request = request.add_hook(hook);
    }
    // After the final-call hook, which ends the turn on any call it rejects.
    request = request.add_hook(unknown_tool::UnknownToolHook::default());
    let call_start = speed::CallStartHook::default();
    request = request.add_hook(call_start.clone());
    let mut meter = speed::SpeedMeter::new(std::time::Instant::now());
    let mut stream = request.stream();

    let mut full_content = String::new();
    // Aggregated reasoning per part (rig's streaming contract: a part's end
    // supersedes the fragments already forwarded for it). Parts are numbered
    // per model call, so the key also counts the calls finished so far.
    let mut reasoning_parts: Vec<(String, String)> = Vec::new();
    let mut model_calls = 0usize;
    let mut cancelled = false;
    let mut consecutive_errors = 0;
    let mut is_reasoning = false;
    let mut last_error: Option<String> = None;
    // The error that ended the stream, if no item arrived after it. A
    // transient error followed by more output is recovered and cleared.
    let mut trailing_error: Option<String> = None;
    let mut output_limited = false;
    // A model call the provider's filter stopped after it wrote text, and
    // where the text of the current model call starts.
    let mut refused = false;
    let mut call_text_start = 0;
    let mut usage = TurnUsage::default();

    tracing::info!("📥 [{}] Processing stream...", log_prefix);

    // `select!` so cancellation takes effect immediately, even while a tool
    // call is executing inside `stream.next()`.
    loop {
        let result = tokio::select! {
            biased;
            _ = cancellation.cancelled() => {
                tracing::info!("🛑 [{}] Cancellation detected, stopping stream", log_prefix);
                cancelled = true;
                drop(stream);
                break;
            }
            item = stream.next() => {
                match item {
                    Some(r) => r,
                    None => break,
                }
            }
        };

        time_output(&mut meter, &call_start, &result);

        let mut emit = |event: TurnEvent| -> bool {
            if sink.emit(event) {
                true
            } else {
                tracing::info!("🛑 [{}] Sink signaled cancellation", log_prefix);
                false
            }
        };

        match result {
            Ok(MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::Text {
                text,
                ..
            }))) => {
                consecutive_errors = 0;
                trailing_error = None;
                if is_reasoning {
                    is_reasoning = false;
                    tracing::info!("💡 [{}] Reasoning ended", log_prefix);
                }
                if !text.is_empty() {
                    full_content.push_str(&text);
                    if !emit(TurnEvent::TextDelta { text }) {
                        cancelled = true;
                        break;
                    }
                }
            }
            Ok(MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::Reasoning {
                part,
                text,
            }))) => {
                consecutive_errors = 0;
                trailing_error = None;
                if !is_reasoning {
                    is_reasoning = true;
                    tracing::info!("💡 [{}] Reasoning started", log_prefix);
                }
                if !text.is_empty() {
                    let id = format!("{model_calls}:{}", part.index());
                    if let Some(entry) = reasoning_parts
                        .iter_mut()
                        .find(|(part_id, _)| part_id == &id)
                    {
                        entry.1.push_str(&text);
                    } else {
                        reasoning_parts.push((id, text.clone()));
                    }
                    if !emit(TurnEvent::ReasoningDelta { text }) {
                        cancelled = true;
                        break;
                    }
                }
            }
            Ok(MultiTurnStreamItem::StreamAssistantItem(Item::Event(StreamEvent::End {
                part,
                content: AssistantContent::Reasoning(reasoning),
            }))) => {
                consecutive_errors = 0;
                trailing_error = None;
                if reasoning.text.is_empty() {
                    continue;
                }
                // A finished part supersedes the fragments already forwarded
                // for it: replace, and do not re-emit.
                let id = format!("{model_calls}:{}", part.index());
                if let Some(entry) = reasoning_parts
                    .iter_mut()
                    .find(|(part_id, _)| part_id == &id)
                {
                    entry.1 = reasoning.text;
                } else {
                    if !is_reasoning {
                        is_reasoning = true;
                        tracing::info!("💡 [{}] Reasoning started", log_prefix);
                    }
                    reasoning_parts.push((id, reasoning.text.clone()));
                    if !emit(TurnEvent::ReasoningDelta {
                        text: reasoning.text,
                    }) {
                        cancelled = true;
                        break;
                    }
                }
            }
            Ok(MultiTurnStreamItem::CompletionCall(call)) => {
                consecutive_errors = 0;
                trailing_error = None;
                model_calls += 1;
                output_limited = call.finish_reason == Some(FinishReason::Length);
                refused = call.finish_reason == Some(FinishReason::ContentFilter)
                    && full_content.len() > call_text_start;
                call_text_start = full_content.len();
            }
            Ok(MultiTurnStreamItem::ToolCall { tool_call }) => {
                consecutive_errors = 0;
                trailing_error = None;
                let arguments_json = serde_json::to_string(&tool_call.function.arguments)
                    .unwrap_or_else(|_| "{}".to_string());
                tracing::info!(
                    "🔧 [{}] Tool call: {} (id: {})",
                    log_prefix,
                    tool_call.function.name,
                    tool_call.id
                );
                if !emit(TurnEvent::ToolCallQueued {
                    id: tool_call.id.to_string(),
                    // One identity per call: the id is the replay correlator.
                    call_id: None,
                    name: tool_call.function.name.to_string(),
                    arguments_json,
                }) {
                    cancelled = true;
                    break;
                }
            }
            Ok(MultiTurnStreamItem::ToolResult { tool_result }) => {
                consecutive_errors = 0;
                trailing_error = None;
                // Image blocks (rewritten from read results) persist as their
                // data lines, so history replay restores the same blocks.
                let output = crate::tool_images::tool_result_text(&tool_result.content);
                tracing::info!(
                    "📦 [{}] Tool result received (id: {}, {} chars)",
                    log_prefix,
                    tool_result.call,
                    output.len()
                );
                if !emit(TurnEvent::ToolCallCompleted {
                    id: tool_result.call.to_string(),
                    output,
                }) {
                    cancelled = true;
                    break;
                }
            }
            Ok(MultiTurnStreamItem::FinalResponse(final_response)) => {
                consecutive_errors = 0;
                trailing_error = None;
                output_limited = final_response
                    .completion_calls()
                    .last()
                    .map_or(output_limited, |call| {
                        call.finish_reason == Some(FinishReason::Length)
                    });
                if output_limited {
                    tracing::warn!(
                        "✂️ [{}] Response stopped at the output token limit (max_tokens)",
                        log_prefix
                    );
                }
                let final_usage = final_response.usage();
                usage = TurnUsage {
                    input_tokens: final_usage.input_tokens.unwrap_or(0),
                    output_tokens: final_usage.output_tokens.unwrap_or(0),
                };
                if usage.input_tokens > 0 || usage.output_tokens > 0 {
                    tracing::info!(
                        "📊 [{}] Usage: {} input, {} output tokens",
                        log_prefix,
                        usage.input_tokens,
                        usage.output_tokens
                    );
                }
                for data_url in image_data_urls(final_response.content()) {
                    tracing::info!(
                        "🖼️ [{}] Image received ({} bytes)",
                        log_prefix,
                        data_url.len()
                    );
                    if !emit(TurnEvent::Image { data_url }) {
                        cancelled = true;
                        break;
                    }
                }
            }
            Ok(_) => {
                consecutive_errors = 0;
                trailing_error = None;
            }
            Err(e) if refused => {
                // A refusal is the model's answer: rig fails the turn on a
                // filtered finish, but the text it wrote is the reply, as
                // a refusal that finishes normally would be.
                tracing::info!(
                    "🚫 [{}] The provider filtered the reply; keeping its text as the answer: {}",
                    log_prefix,
                    strip_internal_prefixes(&e.to_string())
                );
                break;
            }
            Err(e) if is_turn_limit_end(&e) && !full_content.is_empty() => {
                // The budget is spent: the turn ends on the text so far.
                // With no text at all it falls through and fails below.
                tracing::warn!(
                    "⏱️ [{}] Turn ended at the model-call limit ({})",
                    log_prefix,
                    options.max_turns
                );
                break;
            }
            Err(e) => {
                consecutive_errors += 1;
                let error_str = e.to_string();
                last_error = Some(strip_internal_prefixes(&error_str));
                trailing_error = last_error.clone();

                let is_decode_error = error_str.contains("decoding response body")
                    || error_str.contains("error reading a body")
                    || error_str.contains("connection")
                    || error_str.contains("stream");

                if is_decode_error && !full_content.is_empty() {
                    stream_error!(
                        errors,
                        "⚠️ [{}] Stream decode error after receiving content, treating as stream end: {}",
                        log_prefix,
                        error_str
                    );
                    break;
                }

                if consecutive_errors >= MAX_CONSECUTIVE_ERRORS {
                    stream_error!(
                        errors,
                        "❌ [{}] Too many consecutive stream errors ({}): {}",
                        log_prefix,
                        consecutive_errors,
                        error_str
                    );
                    if !full_content.is_empty() {
                        stream_error!(
                            errors,
                            "⚠️ [{}] Returning partial content ({} chars) due to stream errors",
                            log_prefix,
                            full_content.len()
                        );
                        break;
                    }
                    return Err(AgentError::Provider(strip_internal_prefixes(&error_str)));
                }

                stream_error!(
                    errors,
                    "⚠️ [{}] Stream error ({}/{}), continuing: {}",
                    log_prefix,
                    consecutive_errors,
                    MAX_CONSECUTIVE_ERRORS,
                    error_str
                );
            }
        }
    }

    // No content and errors: the turn failed.
    if full_content.is_empty()
        && !cancelled
        && let Some(err) = last_error
    {
        let clean_err = strip_internal_prefixes(&err);
        stream_error!(
            errors,
            "❌ [{}] Stream ended with no content after error(s), propagating: {}",
            log_prefix,
            clean_err
        );
        return Err(AgentError::Provider(clean_err));
    }

    let full_reasoning: String = reasoning_parts
        .iter()
        .map(|(_, text)| text.as_str())
        .collect();
    let parsed = parse_thinking_content(&full_content);
    let reasoning = if !full_reasoning.is_empty() {
        Some(full_reasoning.trim().to_string())
    } else {
        parsed.thinking_content
    };

    if is_reasoning {
        tracing::info!("💡 [{}] Reasoning ended", log_prefix);
    }

    let interrupted = if cancelled { None } else { trailing_error };
    if cancelled {
        tracing::warn!("⚠️ [{}] Stream was cancelled", log_prefix);
    } else if let Some(err) = &interrupted {
        stream_error!(
            errors,
            "⚠️ [{}] Stream ended on an error after partial output: {}",
            log_prefix,
            err
        );
    } else {
        tracing::info!("✅ [{}] Stream completed successfully", log_prefix);
    }

    tracing::info!(
        "📊 [{}] Parsed content: {} chars, API reasoning: {} chars, final thinking: {}",
        log_prefix,
        parsed.content.len(),
        full_reasoning.len(),
        reasoning.is_some()
    );
    let speed = meter.finish(std::time::Instant::now());
    if let Some(speed) = &speed {
        tracing::info!(
            "⚡ [{}] Generation: {} output tokens in {} ms{}, first token {:?} ms",
            log_prefix,
            speed.output_tokens,
            speed.generation_ms,
            if speed.estimated { " (estimated)" } else { "" },
            speed.first_token_ms
        );
    }
    Ok(TurnResult {
        content: parsed.content,
        reasoning,
        usage,
        speed,
        cancelled,
        output_limited: output_limited && !cancelled,
        interrupted,
    })
}

#[cfg(test)]
pub(crate) mod test_support;

#[cfg(test)]
mod tests;
