//! Generation speed of a reply: output tokens per second and time to first
//! token.
//!
//! One reply can span several model calls with tool calls in between, so
//! the reply's wall-clock time ([`Message::duration_ms`]) is the wrong
//! divisor. [`SpeedMeter`] times each model call on its own, from the
//! request ([`CallStartHook`]) to its first output and on to its end
//! (rig's `CompletionCall` item), and [`GenerationSpeed`] sums the calls:
//! tokens per second is the calls' output tokens over the time they spent
//! generating, and time to first token is the first call's.
//!
//! Output tokens are the provider's count where it reports one (reasoning
//! included) and a local estimate from the streamed text otherwise, in which
//! case the speed is marked [`GenerationSpeed::estimated`]. A call whose
//! output arrived in one piece (a provider that does not stream), or whose
//! provider counted reasoning it did not stream (hidden thinking), is timed
//! from its request instead: its first visible output says nothing about
//! when generation started, so it reports no time to first token.
//!
//! [`Message::duration_ms`]: crate::store::models::Message::duration_ms

use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use rig::agent::{AgentHook, CompletionCallAction, CompletionCallEvent, HookContext};
use rig::completion::Usage;
use serde::{Deserialize, Serialize};

use crate::attachment_projection::estimate_tokens;

/// How fast a reply was generated, saved on the message
/// (`messages.generation`). A continuation adds its calls to the reply's.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct GenerationSpeed {
    /// Output tokens of the timed model calls, reasoning included.
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub output_tokens: u64,
    /// Time those calls spent generating, in milliseconds: from each call's
    /// first output to its end, tool execution and prompt processing left
    /// out.
    #[cfg_attr(feature = "ts", ts(type = "number"))]
    pub generation_ms: u64,
    /// From the first model call's request to its first output, in
    /// milliseconds. `None` when that call's start of generation was not
    /// visible (no streaming, hidden reasoning).
    #[cfg_attr(feature = "ts", ts(optional, type = "number"))]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_token_ms: Option<u64>,
    /// Some output tokens were estimated locally because the provider did
    /// not report them.
    #[serde(default)]
    pub estimated: bool,
}

impl GenerationSpeed {
    /// Output tokens per second, `None` when nothing was timed.
    pub fn tokens_per_second(&self) -> Option<f64> {
        (self.output_tokens > 0 && self.generation_ms > 0)
            .then(|| self.output_tokens as f64 * 1000.0 / self.generation_ms as f64)
    }

    /// This reply's speed after a continuation that measured `next`: the
    /// calls add up, and the time to first token stays the first run's.
    pub fn followed_by(self, next: GenerationSpeed) -> GenerationSpeed {
        GenerationSpeed {
            output_tokens: self.output_tokens.saturating_add(next.output_tokens),
            generation_ms: self.generation_ms.saturating_add(next.generation_ms),
            first_token_ms: self.first_token_ms.or(next.first_token_ms),
            estimated: self.estimated || next.estimated,
        }
    }

    /// The JSON saved in `messages.generation`.
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// Read `messages.generation`; anything unreadable is no speed.
    pub fn from_json(json: Option<&str>) -> Option<GenerationSpeed> {
        serde_json::from_str(json?).ok()
    }
}

/// Merge a continuation's speed into what the reply held before.
pub fn merge_speed(
    prior: Option<GenerationSpeed>,
    next: Option<GenerationSpeed>,
) -> Option<GenerationSpeed> {
    match (prior, next) {
        (Some(prior), Some(next)) => Some(prior.followed_by(next)),
        (prior, next) => prior.or(next),
    }
}

/// rig hook recording when each model call's request goes out, so a call
/// after tool execution is timed from its own request rather than from the
/// turn's start.
#[derive(Clone, Default)]
pub struct CallStartHook {
    started: Arc<Mutex<Option<Instant>>>,
}

impl CallStartHook {
    /// When the latest request went out.
    pub fn latest(&self) -> Option<Instant> {
        self.started.lock().ok().and_then(|started| *started)
    }
}

impl AgentHook for CallStartHook {
    fn on_completion_call(
        &self,
        _ctx: &HookContext,
        _event: CompletionCallEvent<'_>,
    ) -> impl Future<Output = CompletionCallAction> + Send {
        if let Ok(mut started) = self.started.lock() {
            *started = Some(Instant::now());
        }
        async { CompletionCallAction::Continue }
    }
}

/// The model call in progress.
#[derive(Debug)]
struct Call {
    started: Instant,
    first_output: Option<Instant>,
    /// Output items received; one means the reply arrived in one piece.
    outputs: usize,
    /// Streamed text, reasoning and tool arguments, for the local estimate.
    text: String,
    /// The parts' finalized content, the estimate when nothing streamed.
    ended_text: String,
    streamed_reasoning: bool,
    ended_reasoning: bool,
}

impl Call {
    fn new(started: Instant) -> Self {
        Self {
            started,
            first_output: None,
            outputs: 0,
            text: String::new(),
            ended_text: String::new(),
            streamed_reasoning: false,
            ended_reasoning: false,
        }
    }
}

/// Times a turn's model calls into a [`GenerationSpeed`]. Feed it the turn's
/// output as it streams and each call's end; [`Self::finish`] also counts a
/// call the turn stopped in.
#[derive(Debug)]
pub struct SpeedMeter {
    turn_started: Instant,
    call: Option<Call>,
    calls: usize,
    speed: GenerationSpeed,
    timed: bool,
}

impl SpeedMeter {
    pub fn new(turn_started: Instant) -> Self {
        Self {
            turn_started,
            call: None,
            calls: 0,
            speed: GenerationSpeed::default(),
            timed: false,
        }
    }

    fn call(&mut self, request_at: Option<Instant>) -> &mut Call {
        let fallback = self.turn_started;
        self.call
            .get_or_insert_with(|| Call::new(request_at.unwrap_or(fallback)))
    }

    /// Output of the current call arrived at `at`: `text` is the streamed
    /// fragment (text, reasoning or tool arguments) and `reasoning` says
    /// whether it was reasoning. `request_at` is when the call's request
    /// went out, if known.
    pub fn output(
        &mut self,
        at: Instant,
        request_at: Option<Instant>,
        text: &str,
        reasoning: bool,
    ) {
        let call = self.call(request_at);
        // A request time after the output belongs to a later call.
        if call.started > at {
            call.started = at;
        }
        call.first_output.get_or_insert(at);
        call.outputs += 1;
        call.text.push_str(text);
        call.streamed_reasoning |= reasoning && !text.is_empty();
    }

    /// A part of the current call ended at `at` with its finalized `text`.
    /// It does not count as streamed output: a provider that does not
    /// stream sends only these.
    pub fn part_ended(
        &mut self,
        at: Instant,
        request_at: Option<Instant>,
        text: &str,
        reasoning: bool,
    ) {
        let call = self.call(request_at);
        if call.started > at {
            call.started = at;
        }
        call.first_output.get_or_insert(at);
        call.ended_text.push_str(text);
        call.ended_reasoning |= reasoning && !text.is_empty();
    }

    /// The current call ended at `at` with the provider's `usage`.
    pub fn call_finished(&mut self, at: Instant, request_at: Option<Instant>, usage: &Usage) {
        let call = self
            .call
            .take()
            .unwrap_or_else(|| Call::new(request_at.unwrap_or(self.turn_started)));
        self.record(call, at, usage.output_tokens, usage.reasoning_tokens);
    }

    /// The turn ended at `at`: a call still open (the turn was stopped or
    /// failed mid-reply) counts with its streamed output estimated.
    pub fn finish(mut self, at: Instant) -> Option<GenerationSpeed> {
        if let Some(call) = self.call.take()
            && call.first_output.is_some()
        {
            self.record(call, at, None, None);
        }
        self.timed.then_some(self.speed)
    }

    fn record(&mut self, call: Call, end: Instant, reported: Option<u64>, reasoning: Option<u64>) {
        let index = self.calls;
        self.calls += 1;
        let (tokens, estimated) = match reported {
            // A zero count with output is a server that fills usage in
            // without counting: estimate it like a missing one.
            Some(tokens) if tokens > 0 => (tokens, false),
            _ if call.text.is_empty() => (estimate_tokens(&call.ended_text) as u64, true),
            _ => (estimate_tokens(&call.text) as u64, true),
        };
        if tokens == 0 {
            return;
        }
        let hidden_reasoning =
            reasoning.is_some_and(|r| r > 0) && !call.streamed_reasoning && !call.ended_reasoning;
        let streamed = call.outputs > 1 && !hidden_reasoning;
        let generation_from = match call.first_output {
            Some(first) if streamed => first,
            _ => call.started,
        };
        let generation = end.saturating_duration_since(generation_from);
        if generation.is_zero() {
            return;
        }
        if index == 0 && streamed {
            self.speed.first_token_ms = call
                .first_output
                .map(|first| millis(first.saturating_duration_since(call.started)));
        }
        self.speed.output_tokens = self.speed.output_tokens.saturating_add(tokens);
        self.speed.generation_ms = self
            .speed
            .generation_ms
            .saturating_add(millis(generation).max(1));
        self.speed.estimated |= estimated;
        self.timed = true;
    }
}

fn millis(duration: Duration) -> u64 {
    u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn usage(output: Option<u64>, reasoning: Option<u64>) -> Usage {
        Usage::new()
            .output_tokens(output)
            .reasoning_tokens(reasoning)
    }

    fn ms(base: Instant, ms: u64) -> Instant {
        base + Duration::from_millis(ms)
    }

    #[test]
    fn times_each_call_from_first_output_to_end() {
        let t = Instant::now();
        let mut meter = SpeedMeter::new(t);
        // Call 1: request at 0, first token at 500, ends at 1500.
        meter.output(ms(t, 500), Some(t), "Hello", false);
        meter.output(ms(t, 1000), Some(t), " world", false);
        meter.call_finished(ms(t, 1500), Some(t), &usage(Some(100), None));
        // A tool runs 5 s; call 2 requests at 6500, first token at 7000.
        let second = ms(t, 6500);
        meter.output(ms(t, 7000), Some(second), "Done", false);
        meter.output(ms(t, 7500), Some(second), ".", false);
        meter.call_finished(ms(t, 8000), Some(second), &usage(Some(100), None));

        let speed = meter.finish(ms(t, 8000)).unwrap();
        assert_eq!(speed.output_tokens, 200);
        assert_eq!(speed.generation_ms, 2000);
        assert_eq!(speed.first_token_ms, Some(500));
        assert!(!speed.estimated);
        assert_eq!(speed.tokens_per_second(), Some(100.0));
    }

    #[test]
    fn estimates_tokens_the_provider_did_not_report() {
        let t = Instant::now();
        let mut meter = SpeedMeter::new(t);
        meter.output(ms(t, 100), Some(t), "abcdefgh", false);
        meter.output(ms(t, 200), Some(t), "ijklmnop", false);
        meter.call_finished(ms(t, 1100), Some(t), &usage(None, None));

        let speed = meter.finish(ms(t, 1100)).unwrap();
        assert_eq!(speed.output_tokens, 4);
        assert_eq!(speed.generation_ms, 1000);
        assert!(speed.estimated);
    }

    #[test]
    fn reasoning_counts_and_hidden_reasoning_is_timed_from_the_request() {
        let t = Instant::now();
        // Streamed reasoning: timed from its first fragment.
        let mut meter = SpeedMeter::new(t);
        meter.output(ms(t, 200), Some(t), "thinking", true);
        meter.output(ms(t, 1200), Some(t), "answer", false);
        meter.call_finished(ms(t, 2200), Some(t), &usage(Some(300), Some(200)));
        let speed = meter.finish(ms(t, 2200)).unwrap();
        assert_eq!(speed.generation_ms, 2000);
        assert_eq!(speed.first_token_ms, Some(200));

        // Hidden reasoning: the visible text starts late, so the call is
        // timed from its request and reports no time to first token.
        let mut meter = SpeedMeter::new(t);
        meter.output(ms(t, 3000), Some(t), "answer", false);
        meter.output(ms(t, 3500), Some(t), " here", false);
        meter.call_finished(ms(t, 4000), Some(t), &usage(Some(400), Some(350)));
        let speed = meter.finish(ms(t, 4000)).unwrap();
        assert_eq!(speed.generation_ms, 4000);
        assert_eq!(speed.first_token_ms, None);
    }

    #[test]
    fn a_reply_in_one_piece_is_timed_from_the_request() {
        let t = Instant::now();
        let mut meter = SpeedMeter::new(t);
        meter.part_ended(ms(t, 2000), Some(t), "the whole reply", false);
        meter.part_ended(ms(t, 2000), Some(t), "{\"q\":1}", false);
        meter.call_finished(ms(t, 2000), Some(t), &usage(Some(50), None));
        let speed = meter.finish(ms(t, 2000)).unwrap();
        assert_eq!(speed.generation_ms, 2000);
        assert_eq!(speed.first_token_ms, None);
    }

    #[test]
    fn an_unreported_reply_in_one_piece_is_estimated_from_its_parts() {
        let t = Instant::now();
        let mut meter = SpeedMeter::new(t);
        meter.part_ended(ms(t, 1000), Some(t), "abcdefgh", false);
        meter.call_finished(ms(t, 1000), Some(t), &usage(None, None));
        let speed = meter.finish(ms(t, 1000)).unwrap();
        assert_eq!(speed.output_tokens, 2);
        assert_eq!(speed.generation_ms, 1000);
        assert!(speed.estimated);
    }

    #[test]
    fn a_stopped_call_counts_its_streamed_output_as_estimated() {
        let t = Instant::now();
        let mut meter = SpeedMeter::new(t);
        meter.output(ms(t, 100), Some(t), "abcd", false);
        meter.output(ms(t, 600), Some(t), "efgh", false);
        let speed = meter.finish(ms(t, 1100)).unwrap();
        assert_eq!(speed.output_tokens, 2);
        assert_eq!(speed.generation_ms, 1000);
        assert!(speed.estimated);
    }

    #[test]
    fn nothing_timed_is_no_speed() {
        let t = Instant::now();
        let mut meter = SpeedMeter::new(t);
        meter.call_finished(ms(t, 100), Some(t), &usage(Some(0), None));
        assert_eq!(meter.finish(ms(t, 100)), None);

        // A zero count with streamed output is estimated.
        let mut meter = SpeedMeter::new(t);
        meter.output(ms(t, 100), Some(t), "abcd", false);
        meter.output(ms(t, 200), Some(t), "efgh", false);
        meter.call_finished(ms(t, 1100), Some(t), &usage(Some(0), None));
        let speed = meter.finish(ms(t, 1100)).unwrap();
        assert_eq!(speed.output_tokens, 2);
        assert!(speed.estimated);
        assert_eq!(SpeedMeter::new(t).finish(t), None);
    }

    #[test]
    fn a_continuation_adds_its_calls() {
        let first = GenerationSpeed {
            output_tokens: 100,
            generation_ms: 1000,
            first_token_ms: Some(300),
            estimated: false,
        };
        let next = GenerationSpeed {
            output_tokens: 50,
            generation_ms: 1000,
            first_token_ms: Some(900),
            estimated: true,
        };
        let merged = merge_speed(Some(first), Some(next)).unwrap();
        assert_eq!(merged.output_tokens, 150);
        assert_eq!(merged.generation_ms, 2000);
        assert_eq!(merged.first_token_ms, Some(300));
        assert!(merged.estimated);
        assert_eq!(merge_speed(None, Some(next)), Some(next));
        assert_eq!(merge_speed(Some(first), None), Some(first));
    }

    #[test]
    fn json_round_trips_and_tolerates_garbage() {
        let speed = GenerationSpeed {
            output_tokens: 12,
            generation_ms: 34,
            first_token_ms: None,
            estimated: true,
        };
        assert_eq!(
            GenerationSpeed::from_json(Some(&speed.to_json())),
            Some(speed)
        );
        assert_eq!(GenerationSpeed::from_json(Some("not json")), None);
        assert_eq!(GenerationSpeed::from_json(None), None);
    }
}
