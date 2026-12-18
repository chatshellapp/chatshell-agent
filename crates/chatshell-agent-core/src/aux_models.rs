//! Auxiliary models, for every host (moved from desktop's
//! `commands/chat/aux_models.rs` and the mobile `AuxModels`).
//!
//! Synced settings route side work away from the conversation's model:
//!
//! - `aux_tiny_model_id`: lightweight text work (titles, compaction
//!   summaries). Falls back to the conversation model.
//! - `aux_vision_model_id`: image questions. Falls back to the conversation
//!   model only when it accepts images, else none. There is no scan of
//!   other models: a guessed model can be stale or wrong (a 2026-10-13
//!   trial picked an unpulled `ollama/gemma3:270m` and every image question
//!   failed), and none makes the input gate ask the user to pick one.
//! - `auto_review_model_id`: the auto-mode judge. Falls back to the
//!   conversation model.
//!
//! A setting counts only while it names a live model whose provider exists
//! and is enabled. The hosts turn the chosen rows into a callable model
//! with their own key storage.

use crate::store::Database;
use crate::store::models::{Model, Provider};

pub const TINY_SETTING: &str = "aux_tiny_model_id";
pub const VISION_SETTING: &str = "aux_vision_model_id";
pub const AUTO_REVIEW_SETTING: &str = "auto_review_model_id";

/// What an auxiliary model is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AuxRole {
    Tiny,
    Vision,
    AutoReview,
}

impl AuxRole {
    pub fn setting_key(self) -> &'static str {
        match self {
            AuxRole::Tiny => TINY_SETTING,
            AuxRole::Vision => VISION_SETTING,
            AuxRole::AutoReview => AUTO_REVIEW_SETTING,
        }
    }
}

/// A configured auxiliary model and its provider.
#[derive(Debug, Clone)]
pub struct AuxChoice {
    pub model: Model,
    pub provider: Provider,
}

/// The model `role`'s setting names, when it is still usable: set, the
/// model row live, its provider present and enabled. Never an error: an
/// unreadable setting counts as unset.
pub async fn configured(db: &Database, role: AuxRole) -> Option<AuxChoice> {
    let model_row_id = db
        .get_setting(role.setting_key())
        .await
        .ok()
        .flatten()
        .filter(|id| !id.trim().is_empty())?;
    let model = db.get_model(&model_row_id).await.ok()??;
    if model.is_deleted {
        return None;
    }
    let provider = db.get_provider(&model.provider_id).await.ok()??;
    if !provider.is_enabled {
        return None;
    }
    Some(AuxChoice { model, provider })
}

/// Which model does `role`'s work: the configured one, else the
/// conversation model, except that vision falls back only when the
/// conversation model accepts images (`None` = unknown counts as yes).
pub fn pick<T>(
    role: AuxRole,
    configured: Option<T>,
    conversation: T,
    conversation_supports_vision: Option<bool>,
) -> Option<T> {
    if configured.is_some() {
        return configured;
    }
    match role {
        AuxRole::Vision if conversation_supports_vision == Some(false) => None,
        _ => Some(conversation),
    }
}

/// Whether a text-only main model can take images: only when a vision model
/// is explicitly configured (the input gate's rule).
pub async fn vision_fallback_available(db: &Database) -> bool {
    configured(db, AuxRole::Vision).await.is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::models::{CreateModelRequest, CreateProviderRequest};

    async fn test_db() -> (Database, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        (db, dir)
    }

    async fn model(db: &Database, enabled: bool) -> (Provider, Model) {
        let provider = db
            .create_provider(CreateProviderRequest {
                name: "P".into(),
                provider_type: "openai".into(),
                api_key: None,
                base_url: None,
                description: None,
                is_enabled: Some(enabled),
                api_style: None,
            })
            .await
            .unwrap();
        let model = db
            .create_model(CreateModelRequest {
                name: "M".into(),
                provider_id: provider.id.clone(),
                model_id: "m-1".into(),
                description: None,
                is_starred: None,
            })
            .await
            .unwrap();
        (provider, model)
    }

    #[tokio::test]
    async fn a_setting_counts_only_for_a_live_model_of_an_enabled_provider() {
        let (db, _dir) = test_db().await;
        assert!(configured(&db, AuxRole::Tiny).await.is_none());

        db.set_setting(TINY_SETTING, "missing").await.unwrap();
        assert!(configured(&db, AuxRole::Tiny).await.is_none());

        let (_, live) = model(&db, true).await;
        db.set_setting(TINY_SETTING, &live.id).await.unwrap();
        let choice = configured(&db, AuxRole::Tiny).await.unwrap();
        assert_eq!(choice.model.model_id, "m-1");

        let (_, off) = model(&db, false).await;
        db.set_setting(VISION_SETTING, &off.id).await.unwrap();
        assert!(configured(&db, AuxRole::Vision).await.is_none());
        assert!(!vision_fallback_available(&db).await);

        db.set_setting(AUTO_REVIEW_SETTING, " ").await.unwrap();
        assert!(configured(&db, AuxRole::AutoReview).await.is_none());
    }

    #[tokio::test]
    async fn a_deleted_model_does_not_count() {
        let (db, _dir) = test_db().await;
        let (_, m) = model(&db, true).await;
        db.set_setting(VISION_SETTING, &m.id).await.unwrap();
        assert!(vision_fallback_available(&db).await);
        db.delete_model(&m.id).await.unwrap();
        assert!(!vision_fallback_available(&db).await);
    }

    #[test]
    fn fallbacks() {
        assert_eq!(pick(AuxRole::Tiny, Some(1), 2, Some(false)), Some(1));
        assert_eq!(pick(AuxRole::Tiny, None, 2, Some(false)), Some(2));
        assert_eq!(pick(AuxRole::AutoReview, None, 2, None), Some(2));
        assert_eq!(pick(AuxRole::Vision, None, 2, Some(false)), None);
        assert_eq!(pick(AuxRole::Vision, None, 2, None), Some(2));
        assert_eq!(pick(AuxRole::Vision, None, 2, Some(true)), Some(2));
        assert_eq!(pick(AuxRole::Vision, Some(1), 2, Some(false)), Some(1));
    }
}
