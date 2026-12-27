//! A reply's generation speed ([`core::conversation::speed`]): output
//! tokens per second over the time its model calls spent generating, and
//! time to first token. The core measures and saves it; the apps show it.

use chatshell_agent_core as core;
use core::conversation::speed as sp;

/// How fast the model generated a reply (`StoredMessage::generation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Record)]
pub struct GenerationSpeed {
    /// Output tokens of the timed model calls, reasoning included.
    pub output_tokens: u64,
    /// Time those calls spent generating, in milliseconds, tool execution
    /// and prompt processing left out.
    pub generation_ms: u64,
    /// From the first model call's request to its first output, in
    /// milliseconds; `None` when that was not visible (no streaming,
    /// hidden reasoning).
    pub first_token_ms: Option<u64>,
    /// Some output tokens were estimated locally (the provider reported
    /// none): show the speed as approximate.
    pub estimated: bool,
}

impl From<sp::GenerationSpeed> for GenerationSpeed {
    fn from(value: sp::GenerationSpeed) -> Self {
        Self {
            output_tokens: value.output_tokens,
            generation_ms: value.generation_ms,
            first_token_ms: value.first_token_ms,
            estimated: value.estimated,
        }
    }
}

impl From<GenerationSpeed> for sp::GenerationSpeed {
    fn from(value: GenerationSpeed) -> Self {
        Self {
            output_tokens: value.output_tokens,
            generation_ms: value.generation_ms,
            first_token_ms: value.first_token_ms,
            estimated: value.estimated,
        }
    }
}

/// Output tokens per second of `speed`; `None` when nothing was timed.
#[uniffi::export]
pub fn generation_tokens_per_second(speed: GenerationSpeed) -> Option<f64> {
    sp::GenerationSpeed::from(speed).tokens_per_second()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_per_second_and_round_trip() {
        let speed = GenerationSpeed {
            output_tokens: 300,
            generation_ms: 1500,
            first_token_ms: Some(200),
            estimated: false,
        };
        assert_eq!(generation_tokens_per_second(speed), Some(200.0));
        assert_eq!(
            GenerationSpeed::from(sp::GenerationSpeed::from(speed)),
            speed
        );
        let none = GenerationSpeed {
            generation_ms: 0,
            ..speed
        };
        assert_eq!(generation_tokens_per_second(none), None);
    }
}
