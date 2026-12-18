//! Auxiliary models (core `aux_models`): which model does side work, by
//! the synced settings and the shared fallbacks.

use super::*;
use chatshell_agent_core::aux_models::{self as core_aux, AuxRole};

/// What an auxiliary model is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum AuxModelRole {
    /// Titles, compaction summaries.
    Tiny,
    /// Image questions for a model that cannot see.
    Vision,
    /// The auto-mode judge.
    AutoReview,
}

impl From<AuxModelRole> for AuxRole {
    fn from(role: AuxModelRole) -> Self {
        match role {
            AuxModelRole::Tiny => AuxRole::Tiny,
            AuxModelRole::Vision => AuxRole::Vision,
            AuxModelRole::AutoReview => AuxRole::AutoReview,
        }
    }
}

/// Which model does a role's work.
#[derive(Debug, Clone, PartialEq, Eq, uniffi::Enum)]
pub enum AuxModelPick {
    /// The model the role's setting names (a live model of an enabled
    /// provider); the app builds the call with its own key storage.
    Configured {
        model_row_id: String,
        provider_id: String,
        model_id: String,
    },
    /// The conversation's own model.
    Conversation,
    /// No model can do it (vision, when the conversation model cannot see
    /// and none is configured).
    Unavailable,
}

/// The setting key of a role (the Settings pickers write it).
#[uniffi::export]
pub fn aux_model_setting_key(role: AuxModelRole) -> String {
    AuxRole::from(role).setting_key().to_string()
}

#[uniffi::export]
impl ChatShellStore {
    /// Which model does `role`'s work. `conversation_supports_vision`
    /// (`None` = unknown, counted as yes) matters only for vision.
    pub fn aux_model(
        &self,
        role: AuxModelRole,
        conversation_supports_vision: Option<bool>,
    ) -> Result<AuxModelPick, StoreError> {
        let db = self.db();
        let role = AuxRole::from(role);
        let configured = blocking(async move { Ok(core_aux::configured(&db, role).await) })?;
        let configured = configured.map(|choice| AuxModelPick::Configured {
            model_row_id: choice.model.id,
            provider_id: choice.provider.id,
            model_id: choice.model.model_id,
        });
        Ok(core_aux::pick(
            role,
            configured,
            AuxModelPick::Conversation,
            conversation_supports_vision,
        )
        .unwrap_or(AuxModelPick::Unavailable))
    }

    /// Whether a text-only model can take images: only with a configured
    /// vision model (the input gate's rule).
    pub fn vision_fallback_available(&self) -> Result<bool, StoreError> {
        let db = self.db();
        blocking(async move { Ok(core_aux::vision_fallback_available(&db).await) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chatshell_agent_core::store::models::{CreateModelRequest, CreateProviderRequest};

    #[test]
    fn picks_by_setting_then_fallback() {
        let dir = tempfile::tempdir().unwrap();
        let store =
            open_chat_shell_store(dir.path().join("s.db").to_string_lossy().into()).unwrap();
        assert_eq!(
            store.aux_model(AuxModelRole::Tiny, Some(false)).unwrap(),
            AuxModelPick::Conversation
        );
        assert_eq!(
            store.aux_model(AuxModelRole::Vision, Some(false)).unwrap(),
            AuxModelPick::Unavailable
        );
        assert_eq!(
            store.aux_model(AuxModelRole::Vision, None).unwrap(),
            AuxModelPick::Conversation
        );
        assert!(!store.vision_fallback_available().unwrap());

        let db = store.db();
        let (provider_id, model_row_id) = RUNTIME.block_on(async {
            let p = db
                .create_provider(CreateProviderRequest {
                    name: "P".into(),
                    provider_type: "openai".into(),
                    api_key: None,
                    base_url: None,
                    description: None,
                    is_enabled: Some(true),
                    api_style: None,
                })
                .await
                .unwrap();
            let m = db
                .create_model(CreateModelRequest {
                    name: "M".into(),
                    provider_id: p.id.clone(),
                    model_id: "vision-1".into(),
                    description: None,
                    is_starred: None,
                })
                .await
                .unwrap();
            (p.id, m.id)
        });
        store
            .set_setting(
                aux_model_setting_key(AuxModelRole::Vision),
                model_row_id.clone(),
            )
            .unwrap();
        assert_eq!(
            store.aux_model(AuxModelRole::Vision, Some(false)).unwrap(),
            AuxModelPick::Configured {
                model_row_id,
                provider_id,
                model_id: "vision-1".into()
            }
        );
        assert!(store.vision_fallback_available().unwrap());
    }
}
