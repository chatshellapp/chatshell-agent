//! How a chat run ended when it did not complete, shared by every host.
//!
//! The hosts used to decide this each in their own words (desktop
//! `runOutcomeOfMessage`, iOS `RunFailure`, Android `RunFailure.kt`): which
//! ending outranks which, how a saved `messages.outcome` reads back, the
//! one-line error text, and when a broken-off reply continues on its own.
//! The hosts keep only the wording and the look.

use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::recorder::ReplyOutcome;
use crate::process_model::RunOutcome;

/// Why a run ended abnormally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
#[serde(rename_all = "snake_case")]
pub enum RunEndingKind {
    /// The person stopped the run. Not an error.
    Stopped,
    /// The run broke off without a failure of its own: the host ended it
    /// (the app was closed, killed or lost its background time), or the
    /// reply was saved as `interrupted` on any device.
    Interrupted,
    /// The connection dropped, timed out or went away after the reply had
    /// started: nothing is wrong with the request, so the reply can go on
    /// once the connection is back.
    ConnectionLost,
    /// The provider or the core failed with an error (see
    /// [`RunEnding::error`]).
    Error,
    /// The run ended before an answer arrived.
    NoAnswer,
    /// The model returned an empty completion.
    EmptyCompletion,
    /// The reply stopped at the output token limit: its text is kept but
    /// partial.
    OutputLimitReached,
    /// The core could not write the reply to the database (see
    /// [`RunEnding::error`]).
    ReplyNotSaved,
}

/// How a run ended abnormally. `error` is the raw message for
/// [`RunEndingKind::Error`] and [`RunEndingKind::ReplyNotSaved`]; hosts
/// show it through [`readable_failure_line`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
pub struct RunEnding {
    pub kind: RunEndingKind,
    #[cfg_attr(feature = "ts", ts(optional))]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// The status line a host shows for an ending (desktop's footer label,
/// iOS and Android `RunFailure.title`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[cfg_attr(feature = "ts", derive(ts_rs::TS))]
#[cfg_attr(feature = "ts", ts(export))]
#[serde(rename_all = "snake_case")]
pub enum RunEndingTitle {
    Stopped,
    /// Nothing came back from the request.
    SendFailed,
    /// The run broke off after producing output.
    RunFailed,
    ReplyCutOff,
    Interrupted,
    ConnectionLost,
}

/// What the host knows when a run's stream ends.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunEndFacts {
    /// The run was cancelled: the person's Stop, or the host's (see
    /// `interrupted`).
    pub stopped: bool,
    /// The cancellation came from the host, not the person.
    pub interrupted: bool,
    /// The error the stream failed with, if it failed.
    pub error: Option<String>,
    /// The host's own transport told it the connection failed (iOS
    /// `URLError`), whatever the error text says.
    pub connection_failed: bool,
    /// The run was cancelled by the core before any text arrived.
    pub ended_cancelled_empty: bool,
    /// The reply holds text, reasoning or tool steps.
    pub has_output: bool,
    /// The last model call stopped at its output token limit.
    pub output_limited: bool,
}

impl RunEnding {
    pub fn new(kind: RunEndingKind) -> Self {
        Self { kind, error: None }
    }

    /// The core could not write the reply: replaces whatever ending the
    /// run had, since nothing of it is stored.
    pub fn reply_not_saved(error: impl Into<String>) -> Self {
        Self {
            kind: RunEndingKind::ReplyNotSaved,
            error: Some(error.into()),
        }
    }

    /// How a finished run ended; `None` when it completed normally. A stop
    /// outranks everything: the person asked for it. A host's stop is an
    /// interruption, which can go on later.
    pub fn classify(facts: &RunEndFacts) -> Option<Self> {
        use RunEndingKind as K;
        if facts.stopped {
            return Some(Self::new(if facts.interrupted {
                K::Interrupted
            } else {
                K::Stopped
            }));
        }
        if let Some(error) = &facts.error {
            let connection = facts.connection_failed || super::is_connection_error(error);
            // Before any output a dropped connection is a plain send
            // failure: there is nothing to continue.
            if connection && facts.has_output {
                return Some(Self::new(K::ConnectionLost));
            }
            return Some(Self {
                kind: K::Error,
                error: Some(error.clone()),
            });
        }
        if facts.ended_cancelled_empty {
            return Some(Self::new(K::NoAnswer));
        }
        if !facts.has_output {
            return Some(Self::new(K::EmptyCompletion));
        }
        if facts.output_limited {
            return Some(Self::new(K::OutputLimitReached));
        }
        None
    }

    /// How a stored reply's turn ended (`messages.outcome`, written by the
    /// core on any device), for a reply this session did not run; `None`
    /// for a completed one, a running one or an unknown value.
    pub fn saved(outcome: Option<&str>) -> Option<Self> {
        let kind = match ReplyOutcome::parse(outcome?)? {
            ReplyOutcome::Interrupted => RunEndingKind::Interrupted,
            ReplyOutcome::OutputLimited => RunEndingKind::OutputLimitReached,
            ReplyOutcome::Stopped => RunEndingKind::Stopped,
        };
        Some(Self::new(kind))
    }

    /// Failed or cancelled: only the person's Stop is a cancellation.
    pub fn outcome(&self) -> RunOutcome {
        match self.kind {
            RunEndingKind::Stopped => RunOutcome::Cancelled,
            _ => RunOutcome::Failed,
        }
    }

    /// The status line. `has_output` separates a request that never
    /// produced anything ("Send failed") from a run that broke partway
    /// ("Run failed").
    pub fn title(&self, has_output: bool) -> RunEndingTitle {
        match self.kind {
            RunEndingKind::Stopped => RunEndingTitle::Stopped,
            RunEndingKind::OutputLimitReached => RunEndingTitle::ReplyCutOff,
            RunEndingKind::Interrupted => RunEndingTitle::Interrupted,
            RunEndingKind::ConnectionLost => RunEndingTitle::ConnectionLost,
            _ if has_output => RunEndingTitle::RunFailed,
            _ => RunEndingTitle::SendFailed,
        }
    }

    /// Whether the reply may continue on its own once the app is active
    /// and online again, after `attempts` automatic continuations of it.
    /// Only a break that was not the request's fault qualifies: an
    /// interruption, a dropped connection, or any failure while the network
    /// was lost recently (`network_lost_recently`; a switch from cellular
    /// to Wi-Fi closes the old path's connections while the new one is
    /// already up). A stop or an output limit waits for the person.
    pub fn auto_continues(&self, network_lost_recently: bool, attempts: u32) -> bool {
        if attempts >= AUTO_CONTINUE_LIMIT || self.outcome() != RunOutcome::Failed {
            return false;
        }
        match self.kind {
            RunEndingKind::Interrupted | RunEndingKind::ConnectionLost => true,
            RunEndingKind::OutputLimitReached => false,
            _ => network_lost_recently,
        }
    }
}

/// Automatic continuations per reply in a session; Continue by hand is not
/// limited.
pub const AUTO_CONTINUE_LIMIT: u32 = 3;

/// The wait before each automatic continuation, by attempt: a network that
/// came back settles, and a provider still out of reach is not retried at
/// once.
const AUTO_CONTINUE_DELAYS: [Duration; 3] = [
    Duration::from_secs(1),
    Duration::from_secs(5),
    Duration::from_secs(15),
];

/// The wait before automatic continuation number `attempt` (0-based); the
/// last wait repeats past the end.
pub fn auto_continue_delay(attempt: u32) -> Duration {
    let index = (attempt as usize).min(AUTO_CONTINUE_DELAYS.len() - 1);
    AUTO_CONTINUE_DELAYS[index]
}

/// The longest error line a host shows, in characters.
pub const FAILURE_LINE_MAX_CHARS: usize = 240;

/// One readable line of an error: the first line with text, trimmed and
/// cut to [`FAILURE_LINE_MAX_CHARS`] characters (ending in `…`), never a
/// multi-line provider body. `None` when the text has no line.
pub fn readable_failure_line(text: &str) -> Option<String> {
    let line = text.lines().map(str::trim).find(|line| !line.is_empty())?;
    if line.chars().count() <= FAILURE_LINE_MAX_CHARS {
        return Some(line.to_string());
    }
    let mut cut: String = line.chars().take(FAILURE_LINE_MAX_CHARS - 1).collect();
    cut.push('\u{2026}');
    Some(cut)
}

#[cfg(test)]
mod tests {
    use super::*;
    use RunEndingKind as K;

    fn facts() -> RunEndFacts {
        RunEndFacts {
            has_output: true,
            ..Default::default()
        }
    }

    fn kind(facts: RunEndFacts) -> Option<RunEndingKind> {
        RunEnding::classify(&facts).map(|ending| ending.kind)
    }

    #[test]
    fn a_completed_run_has_no_ending() {
        assert_eq!(RunEnding::classify(&facts()), None);
    }

    #[test]
    fn a_stop_outranks_everything() {
        let all = RunEndFacts {
            stopped: true,
            error: Some("connection reset".into()),
            ended_cancelled_empty: true,
            has_output: false,
            output_limited: true,
            ..Default::default()
        };
        assert_eq!(kind(all.clone()), Some(K::Stopped));
        assert_eq!(
            kind(RunEndFacts {
                interrupted: true,
                ..all
            }),
            Some(K::Interrupted)
        );
    }

    #[test]
    fn a_dropped_connection_needs_output_to_continue() {
        let dropped = RunEndFacts {
            error: Some("error sending request: connection reset by peer".into()),
            ..facts()
        };
        assert_eq!(kind(dropped.clone()), Some(K::ConnectionLost));
        let before_output = RunEndFacts {
            has_output: false,
            ..dropped
        };
        assert_eq!(
            RunEnding::classify(&before_output),
            Some(RunEnding {
                kind: K::Error,
                error: Some("error sending request: connection reset by peer".into()),
            })
        );
        // The host's transport can say so when the text does not.
        let host_says = RunEndFacts {
            error: Some("The operation could not be completed".into()),
            connection_failed: true,
            ..facts()
        };
        assert_eq!(kind(host_says), Some(K::ConnectionLost));
    }

    #[test]
    fn errors_then_empty_endings_then_the_output_limit() {
        let error = RunEndFacts {
            error: Some("HTTP 400".into()),
            ended_cancelled_empty: true,
            output_limited: true,
            ..facts()
        };
        assert_eq!(kind(error), Some(K::Error));
        let no_answer = RunEndFacts {
            ended_cancelled_empty: true,
            has_output: false,
            ..Default::default()
        };
        assert_eq!(kind(no_answer), Some(K::NoAnswer));
        assert_eq!(kind(RunEndFacts::default()), Some(K::EmptyCompletion));
        let limited = RunEndFacts {
            output_limited: true,
            ..facts()
        };
        assert_eq!(kind(limited), Some(K::OutputLimitReached));
    }

    #[test]
    fn saved_outcomes_read_back() {
        let saved = |value| RunEnding::saved(Some(value)).map(|ending| ending.kind);
        assert_eq!(saved("interrupted"), Some(K::Interrupted));
        assert_eq!(saved("output_limited"), Some(K::OutputLimitReached));
        assert_eq!(saved("stopped"), Some(K::Stopped));
        // A reply a turn is still writing, here or on another device.
        assert_eq!(saved("running"), None);
        assert_eq!(saved("constructor"), None);
        assert_eq!(RunEnding::saved(None), None);
    }

    #[test]
    fn outcome_and_title() {
        let stopped = RunEnding::new(K::Stopped);
        assert_eq!(stopped.outcome(), RunOutcome::Cancelled);
        assert_eq!(stopped.title(true), RunEndingTitle::Stopped);
        let limited = RunEnding::new(K::OutputLimitReached);
        assert_eq!(limited.outcome(), RunOutcome::Failed);
        assert_eq!(limited.title(true), RunEndingTitle::ReplyCutOff);
        assert_eq!(
            RunEnding::new(K::Interrupted).title(true),
            RunEndingTitle::Interrupted
        );
        assert_eq!(
            RunEnding::new(K::ConnectionLost).title(true),
            RunEndingTitle::ConnectionLost
        );
        let error = RunEnding::new(K::Error);
        assert_eq!(error.title(true), RunEndingTitle::RunFailed);
        assert_eq!(error.title(false), RunEndingTitle::SendFailed);
        assert_eq!(
            RunEnding::reply_not_saved("disk full").title(true),
            RunEndingTitle::RunFailed
        );
    }

    #[test]
    fn which_endings_continue_on_their_own() {
        let ending = |kind| RunEnding::new(kind);
        assert!(ending(K::Interrupted).auto_continues(false, 0));
        assert!(ending(K::ConnectionLost).auto_continues(false, 2));
        assert!(!ending(K::ConnectionLost).auto_continues(false, AUTO_CONTINUE_LIMIT));
        assert!(!ending(K::Error).auto_continues(false, 0));
        assert!(ending(K::Error).auto_continues(true, 0));
        assert!(!ending(K::Stopped).auto_continues(true, 0));
        assert!(!ending(K::OutputLimitReached).auto_continues(true, 0));
    }

    #[test]
    fn auto_continue_waits_longer_each_time() {
        assert_eq!(auto_continue_delay(0), Duration::from_secs(1));
        assert_eq!(auto_continue_delay(1), Duration::from_secs(5));
        assert_eq!(auto_continue_delay(2), Duration::from_secs(15));
        assert_eq!(auto_continue_delay(9), Duration::from_secs(15));
    }

    #[test]
    fn failure_lines_are_one_short_line() {
        assert_eq!(readable_failure_line(""), None);
        assert_eq!(readable_failure_line(" \n\t\n"), None);
        assert_eq!(
            readable_failure_line("\n  HTTP 503  \n{\"error\": \"busy\"}").as_deref(),
            Some("HTTP 503")
        );
        let long = "\u{e9}".repeat(FAILURE_LINE_MAX_CHARS + 5);
        let cut = readable_failure_line(&long).unwrap();
        assert_eq!(cut.chars().count(), FAILURE_LINE_MAX_CHARS);
        assert!(cut.ends_with('\u{2026}'));
        let exact = "a".repeat(FAILURE_LINE_MAX_CHARS);
        assert_eq!(
            readable_failure_line(&exact).as_deref(),
            Some(exact.as_str())
        );
    }
}
