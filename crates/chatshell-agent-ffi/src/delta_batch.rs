//! Coalesces a turn's text and reasoning deltas before they cross the FFI.
//!
//! A fast model streams hundreds of tiny deltas a second; each one costs the
//! app a foreign call, a hop to the UI thread and a re-render. The batcher
//! hands the first delta of a quiet stream over at once (time to first
//! token is unchanged) and then joins the deltas that arrive within one
//! window into a single event. Any other event first flushes the pending
//! text, so the app sees events in the order the turn produced them and
//! never a terminal event before the text it ends.

use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use crate::session::{TurnEvent, TurnListener};

/// About two frames at 60 Hz: deltas closer together than this are joined.
pub(crate) const DELTA_WINDOW: Duration = Duration::from_millis(33);

#[derive(Clone, Copy, PartialEq, Eq)]
enum DeltaKind {
    Text,
    Reasoning,
}

struct State {
    pending: Option<(DeltaKind, String)>,
    /// When text last went to the listener.
    last_flush: Option<Instant>,
    /// A timer will flush the pending text.
    timer_armed: bool,
}

pub(crate) struct DeltaBatcher {
    listener: Arc<dyn TurnListener>,
    runtime: tokio::runtime::Handle,
    window: Duration,
    /// Held while the listener is called, so deliveries keep their order.
    state: parking_lot::Mutex<State>,
}

impl DeltaBatcher {
    pub(crate) fn new(
        listener: Arc<dyn TurnListener>,
        runtime: tokio::runtime::Handle,
        window: Duration,
    ) -> Arc<Self> {
        Arc::new(Self {
            listener,
            runtime,
            window,
            state: parking_lot::Mutex::new(State {
                pending: None,
                last_flush: None,
                timer_armed: false,
            }),
        })
    }

    pub(crate) fn push(self: &Arc<Self>, event: TurnEvent) {
        let (kind, text) = match event {
            TurnEvent::TextDelta { text } => (DeltaKind::Text, text),
            TurnEvent::ReasoningDelta { text } => (DeltaKind::Reasoning, text),
            other => {
                let mut state = self.state.lock();
                self.flush(&mut state);
                self.listener.on_event(other);
                return;
            }
        };
        if text.is_empty() {
            return;
        }
        let mut state = self.state.lock();
        match &mut state.pending {
            Some((pending_kind, pending)) if *pending_kind == kind => pending.push_str(&text),
            _ => {
                self.flush(&mut state);
                state.pending = Some((kind, text));
            }
        }
        let quiet = state
            .last_flush
            .is_none_or(|at| at.elapsed() >= self.window);
        if quiet {
            self.flush(&mut state);
        } else if !state.timer_armed {
            state.timer_armed = true;
            let due = state
                .last_flush
                .map_or(self.window, |at| self.window.saturating_sub(at.elapsed()));
            let batcher: Weak<Self> = Arc::downgrade(self);
            self.runtime.spawn(async move {
                tokio::time::sleep(due).await;
                if let Some(batcher) = batcher.upgrade() {
                    let mut state = batcher.state.lock();
                    state.timer_armed = false;
                    batcher.flush(&mut state);
                }
            });
        }
    }

    fn flush(&self, state: &mut State) {
        let Some((kind, text)) = state.pending.take() else {
            return;
        };
        state.last_flush = Some(Instant::now());
        self.listener.on_event(match kind {
            DeltaKind::Text => TurnEvent::TextDelta { text },
            DeltaKind::Reasoning => TurnEvent::ReasoningDelta { text },
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Collect(parking_lot::Mutex<Vec<TurnEvent>>);

    impl TurnListener for Collect {
        fn on_event(&self, event: TurnEvent) {
            self.0.lock().push(event);
        }
    }

    fn text(t: &str) -> TurnEvent {
        TurnEvent::TextDelta { text: t.into() }
    }

    fn reasoning(t: &str) -> TurnEvent {
        TurnEvent::ReasoningDelta { text: t.into() }
    }

    fn names(events: &[TurnEvent]) -> Vec<String> {
        events
            .iter()
            .map(|e| match e {
                TurnEvent::TextDelta { text } => format!("text:{text}"),
                TurnEvent::ReasoningDelta { text } => format!("reasoning:{text}"),
                TurnEvent::Finished { .. } => "finished".into(),
                _ => "other".into(),
            })
            .collect()
    }

    fn finished() -> TurnEvent {
        TurnEvent::Finished {
            content: String::new(),
            reasoning: None,
            input_tokens: 0,
            output_tokens: 0,
            cancelled: false,
            output_limited: false,
            interrupted: None,
            speed: None,
        }
    }

    fn batcher(window: Duration) -> (Arc<Collect>, Arc<DeltaBatcher>) {
        let listener = Arc::new(Collect::default());
        let batcher =
            DeltaBatcher::new(listener.clone(), tokio::runtime::Handle::current(), window);
        (listener, batcher)
    }

    #[tokio::test]
    async fn the_first_delta_goes_out_at_once_and_a_burst_is_joined() {
        let (listener, batcher) = batcher(Duration::from_millis(200));
        for t in ["He", "llo", ", ", "world"] {
            batcher.push(text(t));
        }
        assert_eq!(names(&listener.0.lock()), ["text:He"]);
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert_eq!(names(&listener.0.lock()), ["text:He", "text:llo, world"]);
    }

    #[tokio::test]
    async fn another_event_flushes_the_pending_text_first() {
        let (listener, batcher) = batcher(Duration::from_secs(60));
        batcher.push(text("a"));
        batcher.push(text("b"));
        batcher.push(text("c"));
        batcher.push(finished());
        assert_eq!(names(&listener.0.lock()), ["text:a", "text:bc", "finished"]);
    }

    #[tokio::test]
    async fn a_switch_of_kind_keeps_the_order() {
        let (listener, batcher) = batcher(Duration::from_secs(60));
        batcher.push(reasoning("think"));
        batcher.push(reasoning("ing"));
        batcher.push(text("an"));
        batcher.push(text("swer"));
        batcher.push(finished());
        assert_eq!(
            names(&listener.0.lock()),
            [
                "reasoning:think",
                "reasoning:ing",
                "text:answer",
                "finished"
            ]
        );
    }

    #[tokio::test]
    async fn deltas_spread_wider_than_the_window_pass_through() {
        let (listener, batcher) = batcher(Duration::from_millis(5));
        for t in ["a", "b", "c"] {
            batcher.push(text(t));
            tokio::time::sleep(Duration::from_millis(40)).await;
        }
        assert_eq!(names(&listener.0.lock()), ["text:a", "text:b", "text:c"]);
    }

    #[tokio::test]
    async fn empty_deltas_are_dropped() {
        let (listener, batcher) = batcher(Duration::from_millis(5));
        batcher.push(text(""));
        batcher.push(finished());
        assert_eq!(names(&listener.0.lock()), ["finished"]);
    }
}
