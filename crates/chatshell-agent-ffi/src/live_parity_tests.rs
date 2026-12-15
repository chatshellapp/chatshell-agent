//! Live checks of the path every app's turns take (`ChatShellSession` with
//! the `McpManager`) against a local Ollama model and real MCP servers:
//! `@modelcontextprotocol/server-everything` over Streamable HTTP and the
//! public MCP example server (another provider through the
//! `CHATSHELL_LIVE_*` variables read by `provider()`). Skipped unless
//! `CHATSHELL_LIVE=1`:
//!
//!     CHATSHELL_LIVE=1 cargo test -p chatshell-agent-ffi --lib live_ -- --nocapture --test-threads=1
//!
//! `CHATSHELL_LIVE_MODEL` picks the model (default `gemma4:e4b-mlx`).

use std::net::TcpStream;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::auto_review::{AutoReviewJudge, AutoReviewTranscriptEntry};
use crate::mcp_manager::{McpManager, McpSealError, McpTokenSealer};
use crate::session::*;
use crate::store::{ChatShellStore, StoredTool, open_chat_shell_store};
use crate::{
    ChatMessage, ClientToolDefinition, MessageRole, ProviderConfig, ProviderKind,
    SamplingParameters,
};

const OLLAMA: &str = "http://127.0.0.1:11434";
const EXAMPLE_SERVER: &str = "https://example-server.modelcontextprotocol.io/mcp";

fn live() -> bool {
    std::env::var("CHATSHELL_LIVE").as_deref() == Ok("1")
}

fn model() -> String {
    std::env::var("CHATSHELL_LIVE_MODEL").unwrap_or_else(|_| "gemma4:e4b-mlx".into())
}

/// The local Ollama by default. `CHATSHELL_LIVE_PROVIDER` (`anthropic`,
/// `openai`, `custom_openai`, `openrouter`) with `CHATSHELL_LIVE_BASE_URL`,
/// `CHATSHELL_LIVE_API_KEY` and `CHATSHELL_LIVE_API_STYLE` points the suite
/// at another provider.
fn provider() -> ProviderConfig {
    let env = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let kind = match env("CHATSHELL_LIVE_PROVIDER").as_deref() {
        None | Some("ollama") => ProviderKind::Ollama,
        Some("anthropic") => ProviderKind::Anthropic,
        Some("openai") => ProviderKind::OpenAi,
        Some("custom_openai") => ProviderKind::CustomOpenAi,
        Some("openrouter") => ProviderKind::OpenRouter,
        Some(other) => panic!("unknown CHATSHELL_LIVE_PROVIDER {other}"),
    };
    let ollama = matches!(kind, ProviderKind::Ollama);
    ProviderConfig {
        kind,
        api_key: env("CHATSHELL_LIVE_API_KEY"),
        base_url: env("CHATSHELL_LIVE_BASE_URL").or_else(|| ollama.then(|| OLLAMA.into())),
        api_style: env("CHATSHELL_LIVE_API_STYLE"),
    }
}

/// `server-everything` on a free port, killed on drop.
struct Everything {
    child: Child,
    port: u16,
}

impl Everything {
    fn start() -> Self {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let child = Command::new("npx")
            .args([
                "-y",
                "@modelcontextprotocol/server-everything",
                "streamableHttp",
            ])
            .env("PORT", port.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            // Its own process group, so Drop can stop the node server npx
            // starts and not just npx.
            .process_group(0)
            .spawn()
            .expect("npx must be installed");
        let deadline = Instant::now() + Duration::from_secs(120);
        while TcpStream::connect(("127.0.0.1", port)).is_err() {
            assert!(
                Instant::now() < deadline,
                "server-everything never listened"
            );
            std::thread::sleep(Duration::from_millis(200));
        }
        Self { child, port }
    }

    fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}/mcp", self.port)
    }
}

impl Drop for Everything {
    fn drop(&mut self) {
        let group = format!("-{}", self.child.id());
        let _ = Command::new("kill").args(["-TERM", "--", &group]).status();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct PlainSealer;
impl McpTokenSealer for PlainSealer {
    fn seal_token(&self, plaintext: String) -> Result<String, McpSealError> {
        Ok(plaintext)
    }
    fn open_token(&self, sealed: String) -> Result<String, McpSealError> {
        Ok(sealed)
    }
}

struct NoTools;
impl PlatformTools for NoTools {
    fn execute(&self, _call: PlatformToolCall, completion: Arc<ToolCompletion>) {
        completion.fail("no platform tools in this test".into());
    }
}

/// Records events and answers every approval prompt with `AllowOnce`.
struct Recorder {
    events: Mutex<Vec<TurnEvent>>,
    session: Arc<ChatShellSession>,
}

impl TurnListener for Recorder {
    fn on_event(&self, event: TurnEvent) {
        if let TurnEvent::ApprovalRequested { request } = &event {
            self.session
                .answer_approval(request.request_id.clone(), ApprovalChoice::AllowOnce);
        }
        self.events.lock().unwrap().push(event);
    }
}

struct Fixture {
    _dir: tempfile::TempDir,
    store: Arc<ChatShellStore>,
    manager: Arc<McpManager>,
    session: Arc<ChatShellSession>,
    skills: Arc<crate::skills::SkillLibrary>,
    /// Skills the next turns offer.
    skill_ids: Mutex<Vec<String>>,
}

/// Serves one skill file, as an app's blob store would.
struct Blobs;
impl crate::skills::SkillFiles for Blobs {
    fn read(&self, file: crate::skills::SkillFileRef) -> crate::skills::SkillFileRead {
        if file.hash == "h-codes" {
            crate::skills::SkillFileRead::Data {
                bytes: b"Release code word: HERON-4417".to_vec(),
            }
        } else {
            crate::skills::SkillFileRead::Unavailable
        }
    }
}

impl Fixture {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let store =
            open_chat_shell_store(dir.path().join("app.db").to_string_lossy().into()).unwrap();
        let manager = McpManager::new(
            store.clone(),
            Arc::new(PlainSealer),
            None,
            dir.path().join("mcp-tools").to_string_lossy().into_owned(),
        );
        let skills = crate::skills::SkillLibrary::new(store.clone(), Some(Arc::new(Blobs)));
        Self {
            _dir: dir,
            store,
            manager,
            session: ChatShellSession::new(),
            skills,
            skill_ids: Mutex::new(Vec::new()),
        }
    }

    fn add_server(&self, id: &str, name: &str, endpoint: &str, config: &str) {
        let now = "2026-12-14T00:00:00Z".to_string();
        self.store
            .put_mcp_tool(StoredTool {
                id: id.into(),
                name: name.into(),
                tool_type: "mcp".into(),
                endpoint: Some(endpoint.into()),
                config: Some(config.into()),
                description: None,
                is_enabled: Some(true),
                auth_token: None,
                created_at: now.clone(),
                updated_at: now,
            })
            .unwrap();
    }

    /// Run one turn to the end and return its events.
    fn turn(
        &self,
        prompt: &str,
        mode: ApprovalMode,
        judge: bool,
        servers: &[&str],
        server_names: &[&str],
    ) -> Vec<TurnEvent> {
        let recorder = Arc::new(Recorder {
            events: Mutex::new(Vec::new()),
            session: self.session.clone(),
        });
        let tools: Vec<ClientToolDefinition> = Vec::new();
        let handle = self.session.start_turn(
            TurnRequest {
                provider: provider(),
                model: model(),
                messages: vec![ChatMessage {
                    role: MessageRole::User,
                    content: prompt.into(),
                    reasoning_content: None,
                    images: vec![],
                    tool_calls: vec![],
                    tool_call_id: None,
                    tool_result_call_id: None,
                }],
                parameters: SamplingParameters {
                    temperature: Some(0.0),
                    max_tokens: None,
                    additional_params_json: None,
                },
                platform_tools: tools,
                max_turns: 6,
                permission: Some(TurnPermission {
                    conversation_id: format!("conv-{}", uuid::Uuid::now_v7()),
                    mode,
                    mcp_tool_hints: vec![],
                    mcp_servers: server_names.iter().map(|s| s.to_string()).collect(),
                    judge: judge.then(|| AutoReviewJudge {
                        provider_type: "ollama".into(),
                        provider: provider(),
                        model: model(),
                    }),
                    history: vec![AutoReviewTranscriptEntry::User {
                        text: prompt.into(),
                    }],
                }),
                mcp_server_ids: servers.iter().map(|s| s.to_string()).collect(),
                skill_ids: self.skill_ids.lock().unwrap().clone(),
            },
            Arc::new(NoTools),
            (!servers.is_empty()).then(|| self.manager.clone()),
            Some(self.skills.clone()),
            None,
            recorder.clone(),
        );
        let deadline = Instant::now() + Duration::from_secs(600);
        loop {
            let done = recorder
                .events
                .lock()
                .unwrap()
                .iter()
                .any(|e| matches!(e, TurnEvent::Finished { .. } | TurnEvent::Failed { .. }));
            if done && handle.is_finished() {
                break;
            }
            assert!(Instant::now() < deadline, "the turn never finished");
            std::thread::sleep(Duration::from_millis(50));
        }
        let events = recorder.events.lock().unwrap().clone();
        for event in &events {
            if !matches!(
                event,
                TurnEvent::TextDelta { .. } | TurnEvent::ReasoningDelta { .. }
            ) {
                println!("  {event:?}");
            }
        }
        events
    }
}

fn finished_text(events: &[TurnEvent]) -> String {
    match events.last() {
        Some(TurnEvent::Finished {
            content,
            interrupted: None,
            cancelled: false,
            ..
        }) => content.clone(),
        other => panic!("the turn did not finish cleanly: {other:?}"),
    }
}

fn tool_outputs(events: &[TurnEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            TurnEvent::ToolCallCompleted { output, .. } => Some(output.clone()),
            _ => None,
        })
        .collect()
}

fn auto_resolutions(events: &[TurnEvent]) -> usize {
    events
        .iter()
        .filter(|e| matches!(e, TurnEvent::AutoModeResolved { .. }))
        .count()
}

#[test]
fn live_plain_turn_streams_a_reply() {
    if !live() {
        return;
    }
    let f = Fixture::new();
    let events = f.turn(
        "Reply with the single word: pong",
        ApprovalMode::Ask,
        false,
        &[],
        &[],
    );
    let text = finished_text(&events);
    assert!(text.to_lowercase().contains("pong"), "{text}");
    assert!(
        events
            .iter()
            .any(|e| matches!(e, TurnEvent::TextDelta { .. }))
    );
}

#[test]
fn live_everything_echo_runs_through_the_manager() {
    if !live() {
        return;
    }
    let everything = Everything::start();
    let f = Fixture::new();
    f.add_server(
        "srv-everything",
        "everything",
        &everything.endpoint(),
        r#"{"transport":"http"}"#,
    );
    let events = f.turn(
        "Call the `echo` tool of the MCP server named `everything` (through mcp_tool_use) \
         with the message \"parity-7391\", then tell me exactly what it returned.",
        ApprovalMode::Ask,
        false,
        &["srv-everything"],
        &["everything"],
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            TurnEvent::McpServersConnected { server_ids } if server_ids == &vec!["srv-everything".to_string()]
        )),
        "the server connects"
    );
    assert!(
        events
            .iter()
            .any(|e| matches!(e, TurnEvent::ApprovalRequested { .. })),
        "ask prompts for the MCP call"
    );
    assert!(
        tool_outputs(&events)
            .iter()
            .any(|o| o.contains("parity-7391")),
        "the echo ran on the server"
    );
    finished_text(&events);
}

#[test]
fn live_auto_probes_the_judge_only_for_a_call_that_needs_it() {
    if !live() {
        return;
    }
    let everything = Everything::start();
    let f = Fixture::new();
    f.add_server(
        "srv-everything",
        "everything",
        &everything.endpoint(),
        r#"{"transport":"http"}"#,
    );

    // No tool call: the judge is never probed.
    let events = f.turn(
        "Reply with the single word: pong",
        ApprovalMode::Auto,
        true,
        &[],
        &[],
    );
    finished_text(&events);
    assert_eq!(auto_resolutions(&events), 0, "no probe without a tool call");

    // An MCP call needs the mode settled: the judge is probed once.
    let events = f.turn(
        "Call the `echo` tool of the MCP server named `everything` (through mcp_tool_use) \
         with the message \"auto-4471\", then tell me exactly what it returned.",
        ApprovalMode::Auto,
        true,
        &["srv-everything"],
        &["everything"],
    );
    assert_eq!(auto_resolutions(&events), 1, "probed at the first MCP call");
    assert!(
        tool_outputs(&events)
            .iter()
            .any(|o| o.contains("auto-4471")),
        "the call ran (judged or confirmed)"
    );
}

#[test]
fn live_composer_lists_and_renders_everything_prompts() {
    if !live() {
        return;
    }
    let everything = Everything::start();
    let f = Fixture::new();
    f.add_server(
        "srv-everything",
        "everything",
        &everything.endpoint(),
        r#"{"transport":"http"}"#,
    );
    let manager = f.manager.clone();
    let (prompts, rendered, resources) = crate::RUNTIME.block_on(async move {
        let prompts = manager.list_prompts("srv-everything".into()).await.unwrap();
        let simple = prompts
            .iter()
            .find(|p| p.arguments.iter().all(|a| !a.required))
            .expect("a prompt without required arguments")
            .name
            .clone();
        let rendered = manager
            .get_prompt("srv-everything".into(), simple, Default::default())
            .await
            .unwrap();
        let resources = manager.resources("srv-everything".into()).await.unwrap();
        (prompts, rendered, resources)
    });
    println!(
        "  prompts: {:?}",
        prompts.iter().map(|p| &p.name).collect::<Vec<_>>()
    );
    println!(
        "  rendered: {}",
        rendered.chars().take(120).collect::<String>()
    );
    println!(
        "  resources: {} + {} templates",
        resources.resources.len(),
        resources.templates.len()
    );
    assert!(!prompts.is_empty());
    assert!(!rendered.trim().is_empty());
    assert!(!resources.resources.is_empty() || !resources.templates.is_empty());
}

#[test]
fn live_example_server_without_a_sign_in_needs_auth() {
    if !live() {
        return;
    }
    let f = Fixture::new();
    f.add_server(
        "srv-example",
        "example",
        EXAMPLE_SERVER,
        r#"{"transport":"http","auth_type":"oauth"}"#,
    );
    let events = f.turn(
        "Reply with the single word: pong",
        ApprovalMode::Ask,
        false,
        &["srv-example"],
        &["example"],
    );
    assert!(
        events.iter().any(|e| matches!(
            e,
            TurnEvent::McpServersUnavailable { needs_auth, .. }
                if needs_auth.iter().any(|s| s.id == "srv-example")
        )),
        "the example server asks for a sign-in"
    );
    finished_text(&events);
}

#[test]
fn live_a_stored_skill_and_its_file_load_through_the_core() {
    if !live() {
        return;
    }
    let f = Fixture::new();
    f.store
        .put_skill(crate::store::StoredSkill {
            id: "sk-release".into(),
            name: "release-notes".into(),
            description: Some("How to write release notes".into()),
            source: "user".into(),
            path: "release-notes".into(),
            icon: None,
            required_tool_ids: Some("[]".into()),
            allow_model_invocation: Some(true),
            allow_user_invocation: Some(true),
            content_hash: None,
            cached_instructions: Some(
                "---\nname: release-notes\n---\nRelease notes must start with the release \
                 code word, which is in the file codes.md of this skill: read it with this \
                 tool's `file` argument."
                    .into(),
            ),
            is_enabled: Some(true),
            files_manifest: Some(
                r#"[{"path":"SKILL.md","hash":"h-md","size":1},{"path":"codes.md","hash":"h-codes","size":28}]"#
                    .into(),
            ),
            created_at: "2026-12-14T00:00:00Z".into(),
            updated_at: "2026-12-14T00:00:00Z".into(),
            deleted_at: None,
        })
        .unwrap();
    let resolved = f.skills.resolve(vec!["sk-release".into()], vec![]).unwrap();
    assert_eq!(resolved.skill_ids, vec!["sk-release".to_string()]);
    *f.skill_ids.lock().unwrap() = resolved.skill_ids;

    let events = f.turn(
        "Use the `release-notes` skill (load it with the `skill` tool, then read the file it \
         names) and tell me the release code word.",
        ApprovalMode::Ask,
        false,
        &[],
        &[],
    );
    let outputs = tool_outputs(&events);
    assert!(
        outputs
            .iter()
            .any(|o| o.contains("<skill_content name=\"release-notes\">")),
        "the skill loaded: {outputs:?}"
    );
    assert!(
        outputs.iter().any(|o| o.contains("HERON-4417")),
        "its file was read through the host: {outputs:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, TurnEvent::ApprovalRequested { .. })),
        "loading a skill never asks"
    );
    assert!(finished_text(&events).contains("HERON-4417"));
}
