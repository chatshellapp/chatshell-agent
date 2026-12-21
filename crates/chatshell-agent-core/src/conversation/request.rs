//! A complete turn from a provider request: build the provider agent with
//! the host's platform tools and the progress hook, then run the shared loop.
//!
//! This is the entry point mobile hosts use (through the FFI session). The
//! whole multi-model-call loop, including tool execution, happens here; the
//! host only executes its platform tools and observes events.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rig::agent::{Agent, AgentBuilder};
use rig::completion::Message;
use rig::tool::DynamicTool;
use tokio_util::sync::CancellationToken;

use super::platform::{CurrentToolCall, PlatformProgress, PlatformToolExecutor, platform_tools};
use super::progress::{ToolProgressEvent, ToolProgressHook};
use super::{StreamErrors, TurnEvent, TurnOptions, TurnResult, run_turn};
use crate::agent::{AgentExtras, build_messages, create_agent};
use crate::gate::PermissionGate;
use crate::reasoning_level::ReasoningTarget;
use crate::types::{
    AgentError, AgentRequest, ChatMessage, ClientToolDefinition, ProviderConfig, SamplingParameters,
};

/// One turn's input. `messages` follows [`AgentRequest::messages`]: an
/// optional system message, the history, and the new user message last.
#[derive(Debug, Clone)]
pub struct TurnRequest {
    pub provider: ProviderConfig,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub parameters: SamplingParameters,
    /// Tools the host executes through its [`PlatformToolExecutor`].
    pub platform_tools: Vec<ClientToolDefinition>,
    /// Model-call cap for the turn.
    pub max_turns: usize,
    /// Who logs stream errors: chat turns log them, probes report them.
    pub stream_errors: StreamErrors,
    /// Offer core's `ask_user` tool: a person can answer. Requests reach
    /// the host as [`SessionEvent::AskUser`](super::session::SessionEvent).
    pub ask_user: bool,
    /// Core's `web_search` and `web_fetch` tools, over the host's browser.
    pub web: crate::tools::web::WebTools,
    /// Core's `read` tool, set up by the host (the phones: references only,
    /// over the conversation's attachments).
    pub read: Option<crate::tools::read::ReadTool>,
}

/// Everything a host observes during a request turn.
#[derive(Debug, Clone, PartialEq)]
pub enum RequestEvent {
    Turn(TurnEvent),
    /// A tool call starts executing (after the batch was queued).
    ToolCallRunning {
        id: String,
    },
    /// A tool call resolved; `duration_ms` is absent when it never ran.
    ToolCallFinished {
        id: String,
        duration_ms: Option<u64>,
    },
    /// A running host tool reported progress (see
    /// [`ToolCompletion::progress`](super::platform::ToolCompletion::progress)).
    ToolCallProgress {
        id: String,
        message: Option<String>,
        fraction: Option<f64>,
    },
}

pub type RequestObserver = Arc<dyn Fn(RequestEvent) + Send + Sync>;

/// The progress hook and the platform tools for one turn, sharing the
/// current-call slot that gives platform calls their tool call ids.
pub(crate) fn turn_tooling(
    definitions: Vec<ClientToolDefinition>,
    executor: Option<Arc<dyn PlatformToolExecutor>>,
    observer: RequestObserver,
) -> (ToolProgressHook, Vec<DynamicTool>) {
    let current = CurrentToolCall::default();
    let hook_current = current.clone();
    let hook_observer = observer.clone();
    let hook = ToolProgressHook::new(Arc::new(move |event| match event {
        ToolProgressEvent::Running { tool_call_id } => {
            hook_current.set(&tool_call_id);
            hook_observer(RequestEvent::ToolCallRunning { id: tool_call_id });
        }
        ToolProgressEvent::Finished {
            tool_call_id,
            duration_ms,
        } => hook_observer(RequestEvent::ToolCallFinished {
            id: tool_call_id,
            duration_ms,
        }),
    }));
    let tools = match executor {
        Some(executor) if !definitions.is_empty() => {
            let on_progress: PlatformProgress = Arc::new(move |id, message, fraction| {
                observer(RequestEvent::ToolCallProgress {
                    id: id.to_string(),
                    message,
                    fraction,
                })
            });
            platform_tools(definitions, executor, current, Some(on_progress))
        }
        _ => Vec::new(),
    };
    (hook, tools)
}

/// Attach turn tooling to a bare agent builder (tests and custom models).
pub fn agent_with_tooling(
    builder: AgentBuilder,
    hook: ToolProgressHook,
    tools: Vec<DynamicTool>,
) -> Agent {
    let builder = builder.add_hook(hook);
    if tools.is_empty() {
        builder.build()
    } else {
        builder.dynamic_tools(tools).build()
    }
}

async fn run_with_agent(
    agent: Agent,
    prompt: Message,
    history: Vec<Message>,
    max_turns: usize,
    errors: StreamErrors,
    cancellation: &CancellationToken,
    observer: &RequestObserver,
) -> Result<TurnResult, AgentError> {
    let options = TurnOptions::new(max_turns, "turn").with_errors(errors);
    let observer = observer.clone();
    let mut sink = move |event: TurnEvent| {
        observer(RequestEvent::Turn(event));
        true
    };
    run_turn(agent, prompt, history, cancellation, &options, &mut sink).await
}

/// Run one turn of `request`, executing platform tools through `executor`.
pub async fn run_request(
    request: TurnRequest,
    executor: Option<Arc<dyn PlatformToolExecutor>>,
    cancellation: &CancellationToken,
    observer: RequestObserver,
) -> Result<TurnResult, AgentError> {
    run_request_gated(request, executor, None, Vec::new(), cancellation, observer).await
}

/// [`run_request`] with every tool call going through `gate` first, and
/// `core_tools` (tools core runs itself, such as MCP) beside the platform
/// tools.
pub async fn run_request_gated(
    request: TurnRequest,
    executor: Option<Arc<dyn PlatformToolExecutor>>,
    gate: Option<Arc<PermissionGate>>,
    core_tools: Vec<DynamicTool>,
    cancellation: &CancellationToken,
    observer: RequestObserver,
) -> Result<TurnResult, AgentError> {
    let (prompt, history, system_prompt) = build_messages(&request.messages)?;
    // A provider rejecting the conversation's reasoning value before the
    // turn showed anything retries the turn with the next value.
    let reasoning = request
        .parameters
        .reasoning_level
        .map(|level| ReasoningTarget::new(&request.provider, &request.model, level));
    loop {
        let (hook, mut tools) = turn_tooling(
            request.platform_tools.clone(),
            executor.clone(),
            observer.clone(),
        );
        tools.extend(core_tools.iter().cloned());
        let agent_request = AgentRequest {
            provider: request.provider.clone(),
            model: request.model.clone(),
            messages: Vec::new(),
            parameters: request.parameters.clone(),
        };
        let agent = create_agent(
            &agent_request,
            system_prompt.as_deref(),
            AgentExtras {
                tools,
                progress: Some(hook),
                gate: gate.clone(),
            },
        )
        .await?
        .agent;
        let emitted = Arc::new(AtomicBool::new(false));
        let watched: RequestObserver = {
            let observer = observer.clone();
            let emitted = emitted.clone();
            Arc::new(move |event| {
                emitted.store(true, Ordering::Relaxed);
                observer(event)
            })
        };
        let result = run_with_agent(
            agent,
            prompt.clone(),
            history.clone(),
            request.max_turns,
            request.stream_errors,
            cancellation,
            &watched,
        )
        .await;
        if retry_reasoning(
            reasoning.as_ref(),
            &result,
            emitted.load(Ordering::Relaxed),
            cancellation,
        ) {
            continue;
        }
        return result;
    }
}

/// Whether a turn that ended with `result` runs again with `target`'s next
/// reasoning value: the provider rejected the value, the turn showed
/// nothing yet (`emitted` is false) and was not stopped, and a value is
/// left to try.
pub(crate) fn retry_reasoning(
    target: Option<&ReasoningTarget>,
    result: &Result<TurnResult, AgentError>,
    emitted: bool,
    cancellation: &CancellationToken,
) -> bool {
    match (result, target) {
        (Err(error), Some(target)) => {
            !emitted
                && !cancellation.is_cancelled()
                && crate::reasoning_level::note_rejection(target, &error.to_string())
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use serde_json::json;

    use super::super::platform::{PlatformToolCall, ToolCompletion};
    use super::super::test_support::*;
    use super::*;

    struct UpperTool;

    impl PlatformToolExecutor for UpperTool {
        fn execute(&self, call: PlatformToolCall, completion: Arc<ToolCompletion>) {
            let args: serde_json::Value = serde_json::from_str(&call.arguments_json).unwrap();
            let text = args["text"].as_str().unwrap_or_default().to_uppercase();
            // Complete from another thread, as a host would.
            std::thread::spawn(move || {
                completion.progress(Some("Shouting".into()), Some(0.5));
                completion.succeed(format!("{}:{}", call.id, text));
            });
        }
    }

    fn upper_definition() -> ClientToolDefinition {
        ClientToolDefinition {
            name: "upper".into(),
            description: "Uppercase text".into(),
            parameters_json: json!({
                "type": "object",
                "properties": { "text": { "type": "string" } },
                "required": ["text"]
            })
            .to_string(),
        }
    }

    #[tokio::test]
    async fn platform_tools_run_inside_the_loop_with_their_call_ids_and_progress() {
        let events: Arc<Mutex<Vec<RequestEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded = events.clone();
        let observer: RequestObserver = Arc::new(move |event| {
            recorded.lock().unwrap().push(event);
        });
        let (hook, tools) = turn_tooling(
            vec![upper_definition()],
            Some(Arc::new(UpperTool)),
            observer.clone(),
        );
        let agent = agent_with_tooling(
            AgentBuilder::new(scripted_model(vec![
                vec![
                    tool_call_event("call-1", "upper", json!({"text": "hi"})),
                    final_event(),
                ],
                vec![text_event("done"), final_event()],
            ])),
            hook,
            tools,
        );
        let result = run_with_agent(
            agent,
            Message::user("go"),
            Vec::new(),
            8,
            StreamErrors::Log,
            &CancellationToken::new(),
            &observer,
        )
        .await
        .expect("turn succeeds");
        assert_eq!(result.content, "done");

        let events = events.lock().unwrap().clone();
        let running = events
            .iter()
            .position(|e| matches!(e, RequestEvent::ToolCallRunning { id } if id == "call-1"))
            .expect("running reported");
        let progress = events
            .iter()
            .position(|e| {
                matches!(e, RequestEvent::ToolCallProgress { id, message: Some(m), fraction: Some(f) }
                    if id == "call-1" && m == "Shouting" && *f == 0.5)
            })
            .expect("progress carries the call id");
        let finished = events
            .iter()
            .position(|e| matches!(e, RequestEvent::ToolCallFinished { id, duration_ms: Some(_) } if id == "call-1"))
            .expect("finished reported");
        let completed = events
            .iter()
            .position(|e| {
                matches!(e, RequestEvent::Turn(TurnEvent::ToolCallCompleted { id, output })
                    if id == "call-1" && output == "call-1:HI")
            })
            .expect("tool output carries the call id and result");
        assert!(
            running < progress && progress < finished && finished < completed,
            "{events:?}"
        );
    }

    #[tokio::test]
    async fn a_failing_platform_tool_reaches_the_model_as_an_error() {
        struct Failing;
        impl PlatformToolExecutor for Failing {
            fn execute(&self, _call: PlatformToolCall, completion: Arc<ToolCompletion>) {
                completion.fail("no network".into());
            }
        }
        let events: Arc<Mutex<Vec<RequestEvent>>> = Arc::new(Mutex::new(Vec::new()));
        let recorded = events.clone();
        let observer: RequestObserver = Arc::new(move |event| {
            recorded.lock().unwrap().push(event);
        });
        let (hook, tools) = turn_tooling(
            vec![upper_definition()],
            Some(Arc::new(Failing)),
            observer.clone(),
        );
        let agent = agent_with_tooling(
            AgentBuilder::new(scripted_model(vec![
                vec![
                    tool_call_event("call-1", "upper", json!({"text": "hi"})),
                    final_event(),
                ],
                vec![text_event("could not"), final_event()],
            ])),
            hook,
            tools,
        );
        let result = run_with_agent(
            agent,
            Message::user("go"),
            Vec::new(),
            8,
            StreamErrors::Log,
            &CancellationToken::new(),
            &observer,
        )
        .await
        .expect("the loop continues after a tool error");
        assert_eq!(result.content, "could not");
        assert!(events.lock().unwrap().iter().any(|e| matches!(
            e,
            RequestEvent::Turn(TurnEvent::ToolCallCompleted { output, .. }) if output.contains("no network")
        )));
    }

    #[tokio::test]
    async fn run_request_reports_configuration_errors() {
        let request = TurnRequest {
            provider: ProviderConfig {
                provider_type: "anthropic".into(),
                api_key: None,
                base_url: None,
                api_style: None,
            },
            model: "m".into(),
            messages: vec![ChatMessage {
                role: crate::types::MessageRole::User,
                content: "hi".into(),
                reasoning_content: None,
                images: vec![],
                tool_calls: vec![],
                tool_call_id: None,
                tool_result_call_id: None,
            }],
            parameters: SamplingParameters::default(),
            platform_tools: vec![],
            max_turns: 8,
            stream_errors: StreamErrors::Log,
            ask_user: false,
            web: Default::default(),
            read: None,
        };
        let observer: RequestObserver = Arc::new(|_| {});
        let error = run_request(request, None, &CancellationToken::new(), observer)
            .await
            .unwrap_err();
        assert!(matches!(error, AgentError::MissingApiKey(_)), "{error:?}");
    }
}
