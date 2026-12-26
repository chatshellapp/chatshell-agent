//! How a chat run ended when it did not complete
//! ([`core::conversation::run_ending`]): the ranking of endings, saved
//! outcomes, the one-line error, and automatic continuation. The apps keep
//! the wording and the look.

use chatshell_agent_core as core;
use core::conversation::run_ending as re;

use crate::process_model::TurnEnding;

/// Why a run ended abnormally.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum RunEndingKind {
    /// The person stopped the run.
    Stopped,
    /// The app ended the run, or the reply was saved as `interrupted`.
    Interrupted,
    /// The connection dropped after the reply had started.
    ConnectionLost,
    /// The provider or the core failed (see [`RunEnding::error`]).
    Error,
    /// The run ended before an answer arrived.
    NoAnswer,
    /// The model returned an empty completion.
    EmptyCompletion,
    /// The reply stopped at the output token limit.
    OutputLimitReached,
    /// The core could not write the reply (see [`RunEnding::error`]).
    ReplyNotSaved,
}

impl From<re::RunEndingKind> for RunEndingKind {
    fn from(kind: re::RunEndingKind) -> Self {
        use re::RunEndingKind as K;
        match kind {
            K::Stopped => Self::Stopped,
            K::Interrupted => Self::Interrupted,
            K::ConnectionLost => Self::ConnectionLost,
            K::Error => Self::Error,
            K::NoAnswer => Self::NoAnswer,
            K::EmptyCompletion => Self::EmptyCompletion,
            K::OutputLimitReached => Self::OutputLimitReached,
            K::ReplyNotSaved => Self::ReplyNotSaved,
        }
    }
}

impl From<RunEndingKind> for re::RunEndingKind {
    fn from(kind: RunEndingKind) -> Self {
        use RunEndingKind as K;
        match kind {
            K::Stopped => Self::Stopped,
            K::Interrupted => Self::Interrupted,
            K::ConnectionLost => Self::ConnectionLost,
            K::Error => Self::Error,
            K::NoAnswer => Self::NoAnswer,
            K::EmptyCompletion => Self::EmptyCompletion,
            K::OutputLimitReached => Self::OutputLimitReached,
            K::ReplyNotSaved => Self::ReplyNotSaved,
        }
    }
}

/// How a run ended abnormally. `error` is the raw message for `Error` and
/// `ReplyNotSaved`; show it through [`readable_failure_line`].
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct RunEnding {
    pub kind: RunEndingKind,
    pub error: Option<String>,
}

impl From<re::RunEnding> for RunEnding {
    fn from(ending: re::RunEnding) -> Self {
        Self {
            kind: ending.kind.into(),
            error: ending.error,
        }
    }
}

impl From<RunEnding> for re::RunEnding {
    fn from(ending: RunEnding) -> Self {
        Self {
            kind: ending.kind.into(),
            error: ending.error,
        }
    }
}

/// The status line for an ending.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, uniffi::Enum)]
pub enum RunEndingTitle {
    Stopped,
    SendFailed,
    RunFailed,
    ReplyCutOff,
    Interrupted,
    ConnectionLost,
}

impl From<re::RunEndingTitle> for RunEndingTitle {
    fn from(title: re::RunEndingTitle) -> Self {
        use re::RunEndingTitle as T;
        match title {
            T::Stopped => Self::Stopped,
            T::SendFailed => Self::SendFailed,
            T::RunFailed => Self::RunFailed,
            T::ReplyCutOff => Self::ReplyCutOff,
            T::Interrupted => Self::Interrupted,
            T::ConnectionLost => Self::ConnectionLost,
        }
    }
}

/// What the app knows when a run's stream ends.
#[derive(Debug, Clone, Default, PartialEq, Eq, uniffi::Record)]
pub struct RunEndFacts {
    /// The run was cancelled: the person's Stop, or the app's.
    pub stopped: bool,
    /// The cancellation came from the app (it lost its background time).
    pub interrupted: bool,
    /// The error the stream failed with.
    pub error: Option<String>,
    /// The app's own transport says the connection failed.
    pub connection_failed: bool,
    /// The core cancelled the run before any text arrived.
    pub ended_cancelled_empty: bool,
    /// The reply holds text, reasoning or tool steps.
    pub has_output: bool,
    /// The last model call stopped at its output token limit.
    pub output_limited: bool,
}

impl From<RunEndFacts> for re::RunEndFacts {
    fn from(facts: RunEndFacts) -> Self {
        Self {
            stopped: facts.stopped,
            interrupted: facts.interrupted,
            error: facts.error,
            connection_failed: facts.connection_failed,
            ended_cancelled_empty: facts.ended_cancelled_empty,
            has_output: facts.has_output,
            output_limited: facts.output_limited,
        }
    }
}

/// How a finished run ended; `None` when it completed normally. A stop
/// outranks everything.
#[uniffi::export]
pub fn run_ending_classify(facts: RunEndFacts) -> Option<RunEnding> {
    re::RunEnding::classify(&facts.into()).map(Into::into)
}

/// How a stored reply's turn ended (`messages.outcome`); `None` for a
/// completed, running or unknown one.
#[uniffi::export]
pub fn run_ending_saved(outcome: Option<String>) -> Option<RunEnding> {
    re::RunEnding::saved(outcome.as_deref()).map(Into::into)
}

/// Failed or cancelled: only the person's Stop is a cancellation.
#[uniffi::export]
pub fn run_ending_outcome(ending: RunEnding) -> TurnEnding {
    re::RunEnding::from(ending).outcome().into()
}

/// The status line; `has_output` separates "Send failed" from "Run
/// failed".
#[uniffi::export]
pub fn run_ending_title(ending: RunEnding, has_output: bool) -> RunEndingTitle {
    re::RunEnding::from(ending).title(has_output).into()
}

/// Whether the reply may continue on its own once the app is active and
/// online again, after `attempts` automatic continuations of it.
#[uniffi::export]
pub fn run_ending_auto_continues(
    ending: RunEnding,
    network_lost_recently: bool,
    attempts: u32,
) -> bool {
    re::RunEnding::from(ending).auto_continues(network_lost_recently, attempts)
}

/// The wait in milliseconds before automatic continuation number
/// `attempt` (0-based).
#[uniffi::export]
pub fn auto_continue_delay_ms(attempt: u32) -> u64 {
    re::auto_continue_delay(attempt).as_millis() as u64
}

/// One readable line of an error, cut to the length the apps show; `None`
/// when the text has no line.
#[uniffi::export]
pub fn readable_failure_line(text: String) -> Option<String> {
    re::readable_failure_line(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_ffi_follows_the_core() {
        let ending = run_ending_classify(RunEndFacts {
            error: Some("connection reset by peer".into()),
            has_output: true,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(ending.kind, RunEndingKind::ConnectionLost);
        assert_eq!(run_ending_outcome(ending.clone()), TurnEnding::Failed);
        assert_eq!(
            run_ending_title(ending.clone(), true),
            RunEndingTitle::ConnectionLost
        );
        assert!(run_ending_auto_continues(ending, false, 0));
        assert_eq!(
            run_ending_saved(Some("stopped".into())).map(|e| e.kind),
            Some(RunEndingKind::Stopped)
        );
        assert_eq!(auto_continue_delay_ms(1), 5_000);
        assert_eq!(
            readable_failure_line("\n a \n b".into()).as_deref(),
            Some("a")
        );
    }
}
