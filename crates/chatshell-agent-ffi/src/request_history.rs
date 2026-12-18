//! The conversation history a turn sends, built by the core from the store
//! ([`chatshell_agent_core::request_history`]) so every app replays the
//! same compaction boundary, context window, attachment manifests, tool
//! calls and tool-output pruning.

use super::*;
use chatshell_agent_core::request_history::{self as core_history, HistoryOptions};

#[uniffi::export]
impl ChatShellStore {
    /// The history before `user_message_id` in `conversation_id`, within
    /// the conversation's context-message limit. The app adds its system
    /// prompt before it and the outgoing user message after it;
    /// `read_available` lists earlier turns' attachments for the read tool.
    pub fn request_history(
        &self,
        conversation_id: String,
        user_message_id: String,
        read_available: bool,
    ) -> Result<Vec<ChatMessage>, StoreError> {
        let db = self.db();
        let history = blocking(async move {
            let context_message_count = db
                .get_conversation_settings(&conversation_id)
                .await
                .ok()
                .and_then(|settings| settings.context_message_count);
            let options = HistoryOptions {
                user_message_id: &user_message_id,
                context_message_count: context_message_count.map(i64::from),
                read_available,
                reference: &core_history::attachment_reference,
                bash_path: None,
            };
            Ok(core_history::build_request_history(&db, &conversation_id, &options).await)
        })?;
        Ok(history.messages.into_iter().map(Into::into).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn history_of_an_unknown_conversation_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let store =
            open_chat_shell_store(dir.path().join("t.db").to_string_lossy().into_owned()).unwrap();
        let history = store
            .request_history("missing".into(), "none".into(), true)
            .unwrap();
        assert!(history.is_empty());
    }
}
