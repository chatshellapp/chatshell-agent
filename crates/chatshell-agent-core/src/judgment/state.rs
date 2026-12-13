//! Auto-review state that outlives a turn: judge eligibility per model,
//! denial counters per conversation, and the run-anyway bookkeeping (AR-17).
//!
//! One [`ReviewState`] belongs to the host's session (desktop: the app;
//! mobile: the `ChatShellSession`). Everything here is held in memory only:
//! probe results are never reused across launches (AR-9) and denials and
//! overrides die with the process.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use serde_json::Value;

use super::engine::{DenialCounters, EligibilityCache};
use super::host::EligibilityStore;

/// Denied actions kept for run-anyway, newest last.
const MAX_RECENT_DENIALS: usize = 256;

/// An action auto mode denied (or the sandbox blocked), kept so the user
/// can run it anyway once.
#[derive(Debug, Clone, PartialEq)]
pub struct PendingAction {
    pub conversation_id: String,
    pub tool_name: String,
    pub args: Value,
    pub subject: String,
    /// Run outside the sandbox (a `jail-denied` marker).
    pub unsandboxed: bool,
}

impl PendingAction {
    /// Whether a new call is the same action. Bash matches on command and
    /// working directory (the model's free-text `description` and its
    /// timeout may differ on the retry); other tools on all arguments.
    pub fn matches(&self, conversation_id: &str, tool_name: &str, args: &Value) -> bool {
        if self.conversation_id != conversation_id || self.tool_name != tool_name {
            return false;
        }
        if tool_name == "bash" {
            let field =
                |v: &Value, key: &str| v.get(key).and_then(Value::as_str).map(str::to_string);
            return field(&self.args, "command") == field(args, "command")
                && field(&self.args, "workdir") == field(args, "workdir");
        }
        &self.args == args
    }
}

/// The session's auto-review state.
#[derive(Default)]
pub struct ReviewState {
    /// Probe results for this run, with one in-flight capability check per
    /// judge (cache key).
    eligibility: EligibilityStore,
    /// Denial counters per conversation.
    denials: DenialCounters,
    /// Decision id -> denied action, bounded.
    recent_denials: Mutex<VecDeque<(String, PendingAction)>>,
    /// One-shot human overrides armed by run-anyway taps.
    armed_overrides: Mutex<Vec<PendingAction>>,
}

impl ReviewState {
    pub fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    pub fn eligibility(&self) -> &EligibilityStore {
        &self.eligibility
    }

    pub fn eligibility_cache(&self) -> &EligibilityCache {
        self.eligibility.cache()
    }

    pub fn denial_counters(&self) -> &DenialCounters {
        &self.denials
    }

    /// Keep a larger output bound for a model after a review needed it, so
    /// its later reviews start there instead of running out first.
    pub fn raise_budget(&self, cache_key: &str, max_tokens: u32) {
        if self.eligibility.raise_budget(cache_key, max_tokens) {
            tracing::info!(
                "🛡️ [auto_review] Judge output bound raised to {max_tokens} tokens for later reviews"
            );
        }
    }

    /// Keep a denied action for a later run-anyway tap.
    pub fn remember_denial(&self, decision_id: &str, action: PendingAction) {
        let mut recent = self
            .recent_denials
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if recent.len() >= MAX_RECENT_DENIALS {
            recent.pop_front();
        }
        recent.push_back((decision_id.to_string(), action));
    }

    /// Arm a one-shot override for a denied action (run-anyway tap). Returns
    /// the action, or `None` when it is unknown (app restarted, evicted, or
    /// already used). Mints no grant: the override is consumed by the next
    /// matching call and dropped when that turn ends.
    pub fn arm_override(&self, conversation_id: &str, decision_id: &str) -> Option<PendingAction> {
        let action = {
            let mut recent = self
                .recent_denials
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let index = recent.iter().position(|(id, action)| {
                id == decision_id && action.conversation_id == conversation_id
            })?;
            recent.remove(index)?.1
        };
        self.armed_overrides
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(action.clone());
        Some(action)
    }

    /// Consume the override armed for this exact action, if any.
    pub fn take_override(
        &self,
        conversation_id: &str,
        tool_name: &str,
        args: &Value,
    ) -> Option<PendingAction> {
        let mut armed = self
            .armed_overrides
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let index = armed
            .iter()
            .position(|action| action.matches(conversation_id, tool_name, args))?;
        Some(armed.remove(index))
    }

    /// Drop a conversation's armed overrides (the turn that could use them
    /// ended, or the conversation was deleted).
    pub fn clear_overrides(&self, conversation_id: &str) {
        self.armed_overrides
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|action| action.conversation_id != conversation_id);
    }

    /// Forget everything held for a deleted conversation.
    pub fn forget_conversation(&self, conversation_id: &str) {
        self.clear_overrides(conversation_id);
        self.recent_denials
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|(_, action)| action.conversation_id != conversation_id);
        self.denials.forget(conversation_id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::judgment::engine::{Eligibility, JudgeParams};
    use serde_json::json;

    fn action(conversation: &str, command: &str) -> PendingAction {
        PendingAction {
            conversation_id: conversation.to_string(),
            tool_name: "bash".to_string(),
            args: json!({ "command": command, "description": "first try" }),
            subject: command.to_string(),
            unsandboxed: false,
        }
    }

    #[test]
    fn run_anyway_arms_a_one_shot_override() {
        let state = ReviewState::default();
        state.remember_denial("d-1", action("conv-ra", "curl https://example.com"));

        assert!(state.arm_override("other", "d-1").is_none());
        let armed = state.arm_override("conv-ra", "d-1").unwrap();
        assert_eq!(armed.subject, "curl https://example.com");
        // The denial is consumed by arming.
        assert!(state.arm_override("conv-ra", "d-1").is_none());

        assert!(
            state
                .take_override("conv-ra", "bash", &json!({ "command": "ls" }))
                .is_none()
        );
        let retry = json!({ "command": "curl https://example.com", "description": "retry" });
        assert!(state.take_override("conv-ra", "bash", &retry).is_some());
        // One shot.
        assert!(state.take_override("conv-ra", "bash", &retry).is_none());
    }

    #[test]
    fn overrides_are_dropped_with_their_turn() {
        let state = ReviewState::default();
        state.remember_denial("d-2", action("conv-clear", "rm -rf /tmp/x"));
        state.arm_override("conv-clear", "d-2").unwrap();

        state.clear_overrides("conv-clear");

        assert!(
            state
                .take_override("conv-clear", "bash", &json!({ "command": "rm -rf /tmp/x" }))
                .is_none()
        );
        // Non-bash tools match on all arguments.
        let write = PendingAction {
            conversation_id: "c".into(),
            tool_name: "write".into(),
            args: json!({ "path": "/a", "content": "x" }),
            subject: "/a".into(),
            unsandboxed: false,
        };
        assert!(write.matches("c", "write", &json!({ "path": "/a", "content": "x" })));
        assert!(!write.matches("c", "write", &json!({ "path": "/a", "content": "y" })));
    }

    #[test]
    fn forgetting_a_conversation_drops_its_denials() {
        let state = ReviewState::default();
        state.remember_denial("d-3", action("conv-gone", "ls"));
        state.remember_denial("d-4", action("conv-kept", "ls"));

        state.forget_conversation("conv-gone");

        assert!(state.arm_override("conv-gone", "d-3").is_none());
        assert!(state.arm_override("conv-kept", "d-4").is_some());
    }

    #[test]
    fn recent_denials_are_bounded() {
        let state = ReviewState::default();
        for i in 0..=MAX_RECENT_DENIALS {
            state.remember_denial(&format!("d-{i}"), action("conv-many", "ls"));
        }
        assert!(state.arm_override("conv-many", "d-0").is_none());
        assert!(
            state
                .arm_override("conv-many", &format!("d-{MAX_RECENT_DENIALS}"))
                .is_some()
        );
    }

    #[test]
    fn a_raised_budget_is_kept_for_later_reviews() {
        let state = ReviewState::default();
        let params = JudgeParams {
            max_tokens: 1024,
            ..JudgeParams::default()
        };
        state
            .eligibility_cache()
            .insert("judge".into(), Eligibility::Eligible(params));

        state.raise_budget("judge", 4096);
        let Some(Eligibility::Eligible(raised)) = state.eligibility_cache().get("judge") else {
            panic!("still eligible");
        };
        assert_eq!(raised.max_tokens, 4096);

        // Never lowered.
        state.raise_budget("judge", 2048);
        let Some(Eligibility::Eligible(kept)) = state.eligibility_cache().get("judge") else {
            panic!("still eligible");
        };
        assert_eq!(kept.max_tokens, 4096);

        // An ineligible model stays ineligible.
        state.eligibility_cache().insert(
            "other".into(),
            Eligibility::Ineligible {
                reason: "x".into(),
                cause: crate::judgment::engine::IneligibleCause::NoVerdict,
            },
        );
        state.raise_budget("other", 4096);
        assert!(matches!(
            state.eligibility_cache().get("other"),
            Some(Eligibility::Ineligible { .. })
        ));
    }
}
