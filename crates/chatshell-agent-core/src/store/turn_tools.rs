//! What a chat turn offers the model: its builtin tools, MCP servers and
//! skills. Every host resolves them here from the conversation's saved
//! selections and the active assistant (ADR 14 decision 6), the way
//! [`turn_settings`](super::turn_settings) resolves prompts and parameters,
//! so desktop, iOS and Android follow one rule. A host only says which
//! builtin tools it can run and which skills have their files on the device.

use anyhow::Result;

use super::Database;
use super::models::Skill;
use super::tools::is_builtin_tool_id;
use crate::conversation::skills::skills_in_order;
use crate::tools::skill::select_skills;

/// What the host running a turn can offer.
#[derive(Debug, Clone, Copy, Default)]
pub struct ToolSupport<'a> {
    /// Builtin tool ids the host runs; `None` runs every builtin (desktop).
    pub builtin_tool_ids: Option<&'a [String]>,
    /// The model's tool-use capability; `Some(false)` offers nothing.
    pub supports_tool_use: Option<bool>,
}

/// The stored selections one resolution reads, loaded up front.
#[derive(Debug, Clone, Default)]
pub struct TurnToolInputs {
    /// The active assistant's bound tool ids (builtins and MCP servers).
    pub assistant_tool_ids: Vec<String>,
    /// The conversation's enabled tool ids. A conversation without its own
    /// selections has the globally enabled builtins and MCP servers here.
    pub conversation_tool_ids: Vec<String>,
    /// The assistant's skills, then the conversation's, as stored.
    pub skills: Vec<Skill>,
}

/// The tools, servers and skills a turn offers.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TurnTools {
    /// Builtin tool ids (desktop ids, `builtin-*`) the turn offers.
    pub builtin_tool_ids: Vec<String>,
    /// MCP servers the turn connects.
    pub mcp_server_ids: Vec<String>,
    /// Skills in the turn's catalog, in catalog order.
    pub skill_ids: Vec<String>,
    /// Names of skills left out because they need a tool the host lacks.
    pub unsupported_skills: Vec<String>,
}

impl TurnTools {
    /// Resolve from loaded selections.
    ///
    /// Tools: the assistant's bound tools, then the conversation's, then the
    /// tools the kept skills require, each once. Builtins the host cannot
    /// run are dropped; every other id is an MCP server, including servers
    /// a kept skill requires. Skills: the
    /// assistant's, then the conversation's, kept by
    /// [`select_skills`] (offered to the model, `available`, required tools
    /// supported, first of a name). A model without tool use gets nothing.
    pub fn resolve(
        inputs: &TurnToolInputs,
        support: ToolSupport<'_>,
        available: impl Fn(&Skill) -> bool,
    ) -> Self {
        if support.supports_tool_use == Some(false) {
            return Self::default();
        }
        // MCP servers a skill requires join the turn on every host (the
        // MCP manager reports any it cannot reach); only builtins limit
        // which skills a host keeps.
        let supported: Option<Vec<String>> = support.builtin_tool_ids.map(|builtins| {
            let servers = inputs
                .skills
                .iter()
                .flat_map(|skill| &skill.required_tool_ids)
                .filter(|id| !is_builtin_tool_id(id));
            builtins.iter().chain(servers).cloned().collect()
        });
        let selection = select_skills(&inputs.skills, supported.as_deref(), available);
        let mut tools = Self {
            skill_ids: selection.skills.iter().map(|s| s.id.clone()).collect(),
            unsupported_skills: selection.unsupported,
            ..Self::default()
        };
        let ids = inputs
            .assistant_tool_ids
            .iter()
            .chain(&inputs.conversation_tool_ids)
            .chain(&selection.required_tool_ids);
        for id in ids {
            if is_builtin_tool_id(id) {
                let runs = support
                    .builtin_tool_ids
                    .is_none_or(|supported| supported.contains(id));
                if runs && !tools.builtin_tool_ids.contains(id) {
                    tools.builtin_tool_ids.push(id.clone());
                }
            } else if !tools.mcp_server_ids.contains(id) {
                tools.mcp_server_ids.push(id.clone());
            }
        }
        tools
    }

    /// Whether the turn offers the builtin tool `id`.
    pub fn offers(&self, id: &str) -> bool {
        self.builtin_tool_ids.iter().any(|offered| offered == id)
    }
}

impl Database {
    /// The tools, servers and skills a turn in `conversation_id` offers with
    /// `assistant_id` active (see [`TurnTools::resolve`]). `available` says
    /// whether a skill's instructions or files are on this device.
    pub async fn turn_tools(
        &self,
        conversation_id: &str,
        assistant_id: Option<&str>,
        support: ToolSupport<'_>,
        available: impl Fn(&Skill) -> bool,
    ) -> Result<TurnTools> {
        if support.supports_tool_use == Some(false) {
            return Ok(TurnTools::default());
        }
        let settings = self.get_conversation_settings(conversation_id).await?;
        let (assistant_tool_ids, mut skill_ids) = match assistant_id {
            Some(id) => (
                self.get_assistant_tool_ids(id).await?,
                self.get_assistant_skill_ids(id).await?,
            ),
            None => (Vec::new(), Vec::new()),
        };
        skill_ids.extend(settings.enabled_skill_ids);
        let inputs = TurnToolInputs {
            assistant_tool_ids,
            conversation_tool_ids: settings.enabled_mcp_server_ids,
            skills: skills_in_order(self, &skill_ids).await,
        };
        Ok(TurnTools::resolve(&inputs, support, available))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::models::{
        CreateAssistantRequest, CreateConversationRequest, CreateModelRequest,
        CreateProviderRequest, CreateSkillRequest, CreateToolRequest,
        UpdateConversationSettingsRequest,
    };
    use crate::store::tools::{
        BUILTIN_ASK_USER_ID, BUILTIN_BASH_ID, BUILTIN_TOOLS, BUILTIN_WEB_FETCH_ID,
        BUILTIN_WEB_SEARCH_ID, MOBILE_TOOLS, TOOL_TYPE_MCP,
    };

    fn ids(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    fn mobile() -> Vec<String> {
        MOBILE_TOOLS.iter().map(|(id, _)| id.to_string()).collect()
    }

    fn all_builtins() -> Vec<String> {
        BUILTIN_TOOLS
            .iter()
            .map(|(id, _, _)| id.to_string())
            .collect()
    }

    fn skill(id: &str, name: &str, required: &[&str]) -> Skill {
        Skill {
            id: id.into(),
            name: name.into(),
            description: None,
            source: "user".into(),
            path: name.into(),
            local_path: None,
            files_manifest: Vec::new(),
            icon: None,
            required_tool_ids: ids(required),
            allow_model_invocation: true,
            allow_user_invocation: true,
            content_hash: None,
            cached_instructions: Some("do it".into()),
            is_enabled: true,
            created_at: String::new(),
            updated_at: String::new(),
        }
    }

    fn everywhere(_: &Skill) -> bool {
        true
    }

    #[test]
    fn a_plain_chat_offers_the_conversations_selection() {
        let inputs = TurnToolInputs {
            conversation_tool_ids: ids(&[BUILTIN_WEB_SEARCH_ID, "mcp-1", BUILTIN_BASH_ID]),
            ..TurnToolInputs::default()
        };
        let desktop = TurnTools::resolve(&inputs, ToolSupport::default(), everywhere);
        assert_eq!(
            desktop.builtin_tool_ids,
            ids(&[BUILTIN_WEB_SEARCH_ID, BUILTIN_BASH_ID])
        );
        assert_eq!(desktop.mcp_server_ids, ids(&["mcp-1"]));

        // A phone drops what it cannot run and keeps the rest; a builtin
        // switched off for the conversation stays off on every device.
        let supported = mobile();
        let phone = TurnTools::resolve(
            &inputs,
            ToolSupport {
                builtin_tool_ids: Some(&supported),
                supports_tool_use: None,
            },
            everywhere,
        );
        assert_eq!(phone.builtin_tool_ids, ids(&[BUILTIN_WEB_SEARCH_ID]));
        assert!(!phone.offers(BUILTIN_WEB_FETCH_ID));
        assert_eq!(phone.mcp_server_ids, ids(&["mcp-1"]));
    }

    #[test]
    fn an_assistant_adds_its_bound_tools_once() {
        let inputs = TurnToolInputs {
            assistant_tool_ids: ids(&[BUILTIN_WEB_FETCH_ID, "mcp-a"]),
            conversation_tool_ids: ids(&[BUILTIN_WEB_FETCH_ID, "mcp-a", "mcp-b"]),
            ..TurnToolInputs::default()
        };
        let tools = TurnTools::resolve(&inputs, ToolSupport::default(), everywhere);
        assert_eq!(tools.builtin_tool_ids, ids(&[BUILTIN_WEB_FETCH_ID]));
        assert_eq!(tools.mcp_server_ids, ids(&["mcp-a", "mcp-b"]));
    }

    #[test]
    fn kept_skills_switch_on_their_required_tools() {
        let inputs = TurnToolInputs {
            skills: vec![
                skill("s1", "research", &[BUILTIN_WEB_SEARCH_ID]),
                skill("s2", "terminal", &[BUILTIN_BASH_ID]),
                skill("s3", "research", &[BUILTIN_ASK_USER_ID]),
            ],
            ..TurnToolInputs::default()
        };
        let desktop = TurnTools::resolve(&inputs, ToolSupport::default(), everywhere);
        assert_eq!(desktop.skill_ids, ids(&["s1", "s2"]));
        assert_eq!(
            desktop.builtin_tool_ids,
            ids(&[BUILTIN_WEB_SEARCH_ID, BUILTIN_BASH_ID])
        );

        let supported = mobile();
        let phone = TurnTools::resolve(
            &inputs,
            ToolSupport {
                builtin_tool_ids: Some(&supported),
                supports_tool_use: None,
            },
            everywhere,
        );
        assert_eq!(phone.skill_ids, ids(&["s1"]));
        assert_eq!(phone.unsupported_skills, ids(&["terminal"]));
        assert_eq!(phone.builtin_tool_ids, ids(&[BUILTIN_WEB_SEARCH_ID]));
    }

    #[test]
    fn a_skill_requiring_an_mcp_server_brings_it_on_a_phone() {
        let inputs = TurnToolInputs {
            skills: vec![skill("s1", "notes", &["mcp-notes", BUILTIN_WEB_FETCH_ID])],
            ..TurnToolInputs::default()
        };
        let supported = mobile();
        let phone = TurnTools::resolve(
            &inputs,
            ToolSupport {
                builtin_tool_ids: Some(&supported),
                supports_tool_use: None,
            },
            everywhere,
        );
        assert_eq!(phone.skill_ids, ids(&["s1"]));
        assert_eq!(phone.mcp_server_ids, ids(&["mcp-notes"]));
        assert_eq!(phone.builtin_tool_ids, ids(&[BUILTIN_WEB_FETCH_ID]));
    }

    #[test]
    fn skills_missing_on_the_device_are_left_out() {
        let mut fetching = skill("s1", "fetching", &[BUILTIN_WEB_FETCH_ID]);
        fetching.cached_instructions = None;
        let mut off = skill("s2", "off", &[]);
        off.allow_model_invocation = false;
        let inputs = TurnToolInputs {
            skills: vec![fetching, off],
            ..TurnToolInputs::default()
        };
        let tools = TurnTools::resolve(&inputs, ToolSupport::default(), |s| {
            s.cached_instructions.is_some()
        });
        assert!(tools.skill_ids.is_empty());
        assert!(tools.builtin_tool_ids.is_empty());
    }

    #[test]
    fn a_model_without_tool_use_gets_nothing() {
        let inputs = TurnToolInputs {
            conversation_tool_ids: ids(&[BUILTIN_WEB_SEARCH_ID, "mcp-1"]),
            skills: vec![skill("s1", "research", &[])],
            ..TurnToolInputs::default()
        };
        let tools = TurnTools::resolve(
            &inputs,
            ToolSupport {
                builtin_tool_ids: None,
                supports_tool_use: Some(false),
            },
            everywhere,
        );
        assert_eq!(tools, TurnTools::default());
    }

    async fn db() -> (Database, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        (db, dir)
    }

    async fn conversation(db: &Database) -> String {
        db.create_conversation(CreateConversationRequest {
            id: None,
            title: "t".into(),
        })
        .await
        .unwrap()
        .id
    }

    async fn mcp_server(db: &Database, name: &str) -> String {
        db.create_tool(CreateToolRequest {
            name: name.into(),
            r#type: TOOL_TYPE_MCP.into(),
            endpoint: Some(format!("http://localhost/{name}")),
            config: Some(r#"{"transport":"http"}"#.into()),
            description: None,
            is_enabled: None,
        })
        .await
        .unwrap()
        .id
    }

    async fn stored_skill(db: &Database, name: &str, required: &[&str]) -> String {
        db.create_skill(CreateSkillRequest {
            name: name.into(),
            description: None,
            source: "user".into(),
            path: name.into(),
            icon: None,
            required_tool_ids: Some(ids(required)),
            allow_model_invocation: Some(true),
            allow_user_invocation: Some(true),
            content_hash: None,
            cached_instructions: Some("do it".into()),
            is_enabled: Some(true),
            files_manifest: None,
        })
        .await
        .unwrap()
        .id
    }

    async fn assistant(db: &Database, tool_ids: Vec<String>, skill_ids: Vec<String>) -> String {
        let provider = db
            .create_provider(CreateProviderRequest {
                name: "P".into(),
                provider_type: "openai".into(),
                api_key: None,
                base_url: None,
                description: None,
                is_enabled: None,
                api_style: None,
            })
            .await
            .unwrap();
        let model = db
            .create_model(CreateModelRequest {
                name: "M".into(),
                provider_id: provider.id,
                model_id: "m".into(),
                description: None,
                is_starred: None,
            })
            .await
            .unwrap();
        db.create_assistant(CreateAssistantRequest {
            name: "A".into(),
            role: None,
            description: None,
            system_prompt: "persona".into(),
            user_prompt: None,
            model_id: model.id,
            model_parameter_preset_id: None,
            tool_ids: Some(tool_ids),
            skill_ids: Some(skill_ids),
            avatar_type: None,
            avatar_bg: None,
            avatar_text: None,
            avatar_image_path: None,
            avatar_image_url: None,
            group_name: None,
            is_starred: None,
        })
        .await
        .unwrap()
        .id
    }

    #[tokio::test]
    async fn a_new_conversation_starts_from_the_global_selection() {
        let (db, _dir) = db().await;
        let server = mcp_server(&db, "files").await;
        let id = conversation(&db).await;

        let desktop = db
            .turn_tools(&id, None, ToolSupport::default(), everywhere)
            .await
            .unwrap();
        let mut offered = desktop.builtin_tool_ids.clone();
        offered.sort();
        let mut expected = all_builtins();
        expected.sort();
        assert_eq!(offered, expected);
        assert_eq!(desktop.mcp_server_ids, vec![server.clone()]);

        let supported = mobile();
        let phone = db
            .turn_tools(
                &id,
                None,
                ToolSupport {
                    builtin_tool_ids: Some(&supported),
                    supports_tool_use: None,
                },
                everywhere,
            )
            .await
            .unwrap();
        let mut offered = phone.builtin_tool_ids.clone();
        offered.sort();
        let mut expected = mobile();
        expected.sort();
        assert_eq!(offered, expected);
        assert_eq!(phone.mcp_server_ids, vec![server]);
    }

    #[tokio::test]
    async fn a_row_without_a_selection_follows_the_global_one() {
        let (db, _dir) = db().await;
        let server = mcp_server(&db, "files").await;
        let id = conversation(&db).await;
        // A phone saving only the mode leaves the other columns NULL.
        db.save_permission_mode_section(&id, "yolo").await.unwrap();

        let tools = db
            .turn_tools(&id, None, ToolSupport::default(), everywhere)
            .await
            .unwrap();
        assert_eq!(tools.mcp_server_ids, vec![server]);
        assert_eq!(tools.builtin_tool_ids.len(), all_builtins().len());
    }

    #[tokio::test]
    async fn a_tool_switched_off_for_the_conversation_stays_off() {
        let (db, _dir) = db().await;
        let id = conversation(&db).await;
        db.update_conversation_settings(
            &id,
            UpdateConversationSettingsRequest {
                enabled_mcp_server_ids: Some(ids(&[BUILTIN_WEB_FETCH_ID])),
                ..UpdateConversationSettingsRequest::default()
            },
        )
        .await
        .unwrap();
        let supported = mobile();
        let phone = db
            .turn_tools(
                &id,
                None,
                ToolSupport {
                    builtin_tool_ids: Some(&supported),
                    supports_tool_use: None,
                },
                everywhere,
            )
            .await
            .unwrap();
        assert_eq!(phone.builtin_tool_ids, ids(&[BUILTIN_WEB_FETCH_ID]));
    }

    #[tokio::test]
    async fn an_assistant_turn_reads_its_bindings_and_skills() {
        let (db, _dir) = db().await;
        let server = mcp_server(&db, "files").await;
        let research = stored_skill(&db, "research", &[BUILTIN_WEB_SEARCH_ID]).await;
        let id = conversation(&db).await;
        let helper = assistant(
            &db,
            vec![BUILTIN_ASK_USER_ID.into(), server.clone()],
            vec![research.clone()],
        )
        .await;
        // Picking the assistant copies its selections into the conversation
        // (desktop `initSettingsFromAssistant`, iOS `initSettings`).
        db.update_conversation_settings(
            &id,
            UpdateConversationSettingsRequest {
                enabled_mcp_server_ids: Some(vec![BUILTIN_ASK_USER_ID.into(), server.clone()]),
                enabled_skill_ids: Some(vec![research.clone()]),
                ..UpdateConversationSettingsRequest::default()
            },
        )
        .await
        .unwrap();

        let tools = db
            .turn_tools(&id, Some(&helper), ToolSupport::default(), everywhere)
            .await
            .unwrap();
        assert_eq!(
            tools.builtin_tool_ids,
            ids(&[BUILTIN_ASK_USER_ID, BUILTIN_WEB_SEARCH_ID])
        );
        assert_eq!(tools.mcp_server_ids, vec![server]);
        assert_eq!(tools.skill_ids, vec![research]);
    }
}
