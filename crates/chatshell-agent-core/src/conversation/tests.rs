use std::sync::{Arc, Mutex};

use rig::agent::{Agent, AgentBuilder};
use rig::completion::Message;
use rig::message::{AssistantContent, DocumentSourceKind, Image, ImageMediaType, ToolChoice};
use serde_json::json;
use tokio_util::sync::CancellationToken;

use super::progress::{ToolProgressEvent, ToolProgressHook};
use super::test_support::*;
use super::*;

async fn record_agent(agent: Agent) -> (Result<TurnResult, AgentError>, Vec<TurnEvent>) {
    let mut events = Vec::new();
    let mut sink = |event: TurnEvent| {
        events.push(event);
        true
    };
    let result = run_turn(
        agent,
        Message::user("test prompt"),
        Vec::new(),
        &CancellationToken::new(),
        &TurnOptions::new(MAX_TURNS, "test"),
        &mut sink,
    )
    .await;
    (result, events)
}

async fn record(
    calls: Vec<Vec<MockEvent>>,
    with_echo_tool: bool,
) -> (Result<TurnResult, AgentError>, Vec<TurnEvent>) {
    record_agent(scripted_agent(calls, with_echo_tool)).await
}

fn text(t: &str) -> TurnEvent {
    TurnEvent::TextDelta { text: t.into() }
}

fn reasoning(t: &str) -> TurnEvent {
    TurnEvent::ReasoningDelta { text: t.into() }
}

fn queued(id: &str, input: &str) -> TurnEvent {
    TurnEvent::ToolCallQueued {
        id: id.into(),
        // rig 0.47 gives each call one identity; there is no second id.
        call_id: None,
        name: "echo".into(),
        arguments_json: input.into(),
    }
}

fn completed(id: &str, output: &str) -> TurnEvent {
    TurnEvent::ToolCallCompleted {
        id: id.into(),
        output: output.into(),
    }
}

#[test]
fn strip_internal_prefixes_removes_each_known_prefix() {
    assert_eq!(strip_internal_prefixes("CompletionError: boom"), "boom");
    assert_eq!(strip_internal_prefixes("ProviderError: boom"), "boom");
    assert_eq!(
        strip_internal_prefixes("Error sending request: boom"),
        "boom"
    );
    assert_eq!(strip_internal_prefixes("HTTP error: boom"), "boom");
    assert_eq!(
        strip_internal_prefixes(
            "CompletionError: ProviderError: Error sending request: HTTP error: boom"
        ),
        "boom"
    );
    assert_eq!(strip_internal_prefixes("rate limited"), "rate limited");
    assert_eq!(
        strip_internal_prefixes("after HTTP error: boom"),
        "after HTTP error: boom"
    );
}

fn base64_image(data: &str, media_type: Option<ImageMediaType>) -> AssistantContent {
    AssistantContent::Image(Image {
        data: DocumentSourceKind::Base64(data.to_string()),
        media_type,
        detail: None,
        native: None,
    })
}

#[test]
fn image_data_urls_converts_base64_and_passes_urls() {
    let content = vec![
        base64_image("aGk=", Some(ImageMediaType::JPEG)),
        base64_image("eHg=", None),
        AssistantContent::Image(Image {
            data: DocumentSourceKind::Url("https://example.test/a.png".to_string()),
            media_type: Some(ImageMediaType::PNG),
            detail: None,
            native: None,
        }),
        AssistantContent::text("not an image"),
        AssistantContent::Image(Image {
            data: DocumentSourceKind::FileId("file-1".to_string()),
            media_type: Some(ImageMediaType::PNG),
            detail: None,
            native: None,
        }),
    ];
    assert_eq!(
        image_data_urls(&content),
        vec![
            "data:image/jpeg;base64,aGk=".to_string(),
            "data:image/png;base64,eHg=".to_string(),
            "https://example.test/a.png".to_string(),
        ]
    );
}

#[tokio::test]
async fn text_deltas_stream_in_order_and_aggregate() {
    let (result, events) = record(
        vec![vec![
            text_event("Hello"),
            text_event(""),
            text_event(", "),
            text_event("world"),
            final_event(),
        ]],
        false,
    )
    .await;
    let result = result.expect("turn succeeds");
    assert_eq!(result.content, "Hello, world");
    assert_eq!(result.reasoning, None);
    assert!(!result.cancelled);
    assert_eq!(result.interrupted, None);
    assert_eq!(events, vec![text("Hello"), text(", "), text("world")]);
}

#[tokio::test]
async fn output_limit_is_flagged_not_reported_as_an_error() {
    let (result, _) = record(
        vec![vec![text_event("Day 1: Santa Mon"), length_final_event()]],
        false,
    )
    .await;
    let result = result.expect("partial output is still returned");
    assert_eq!(result.content, "Day 1: Santa Mon");
    assert!(result.output_limited);
    assert_eq!(result.interrupted, None);
}

#[tokio::test]
async fn reasoning_deltas_become_reasoning_and_blocks_supersede_deltas() {
    let (result, events) = record(
        vec![vec![
            reasoning_delta_event("r1", "think "),
            reasoning_delta_event("r1", "twice"),
            reasoning_restatement_event("r1", "think twice"),
            text_event("Answer"),
            final_event(),
        ]],
        false,
    )
    .await;
    let result = result.expect("turn succeeds");
    assert_eq!(result.reasoning.as_deref(), Some("think twice"));
    assert_eq!(result.content, "Answer");
    assert_eq!(
        events,
        vec![reasoning("think "), reasoning("twice"), text("Answer")]
    );
}

#[tokio::test]
async fn standalone_reasoning_blocks_stream_once_in_order() {
    let (result, events) = record(
        vec![vec![
            reasoning_block_event("r2", "plain"),
            reasoning_block_event("r3", "summed"),
            text_event("ok"),
            final_event(),
        ]],
        false,
    )
    .await;
    let result = result.expect("turn succeeds");
    assert_eq!(result.reasoning.as_deref(), Some("plainsummed"));
    assert_eq!(
        events,
        vec![reasoning("plain"), reasoning("summed"), text("ok")]
    );
}

#[tokio::test]
async fn tool_calls_execute_and_report_in_call_order() {
    let (result, events) = record(
        vec![
            vec![
                text_event("Checking."),
                tool_call_event("call-1", "echo", json!({"text": "first"})),
                tool_call_event("call-2", "echo", json!({"text": "second"})),
                final_event(),
            ],
            vec![text_event("Done"), final_event()],
        ],
        true,
    )
    .await;
    let result = result.expect("turn succeeds");
    assert_eq!(result.content, "Checking.Done");
    assert_eq!(
        events,
        vec![
            text("Checking."),
            queued("call-1", r#"{"text":"first"}"#),
            queued("call-2", r#"{"text":"second"}"#),
            completed("call-1", "echo: first"),
            completed("call-2", "echo: second"),
            text("Done"),
        ]
    );
}

#[tokio::test]
async fn progress_hook_reports_each_call_before_the_batch_results() {
    let timeline: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let hook_timeline = timeline.clone();
    let hook = ToolProgressHook::new(Arc::new(move |event| {
        hook_timeline.lock().unwrap().push(match event {
            ToolProgressEvent::Running { tool_call_id } => format!("running {tool_call_id}"),
            ToolProgressEvent::Finished {
                tool_call_id,
                duration_ms,
            } => format!("finished {tool_call_id} {}", duration_ms.is_some()),
        });
    }));
    let agent = AgentBuilder::new(scripted_model(vec![
        vec![
            tool_call_event("call-1", "echo", json!({"text": "one"})),
            tool_call_event("call-2", "echo", json!({"text": "two"})),
            final_event(),
        ],
        vec![text_event("done"), final_event()],
    ]))
    .add_hook(hook)
    .tool(EchoTool)
    .build();

    let stream_timeline = timeline.clone();
    let mut sink = move |event: TurnEvent| {
        let entry = match event {
            TurnEvent::ToolCallQueued { id, .. } => format!("call {id}"),
            TurnEvent::ToolCallCompleted { id, .. } => format!("result {id}"),
            _ => return true,
        };
        stream_timeline.lock().unwrap().push(entry);
        true
    };
    run_turn(
        agent,
        Message::user("test prompt"),
        Vec::new(),
        &CancellationToken::new(),
        &TurnOptions::new(MAX_TURNS, "test"),
        &mut sink,
    )
    .await
    .expect("turn succeeds");

    assert_eq!(
        *timeline.lock().unwrap(),
        vec![
            "call call-1",
            "call call-2",
            "running call-1",
            "finished call-1 true",
            "running call-2",
            "finished call-2 true",
            "result call-1",
            "result call-2",
        ]
    );
}

#[tokio::test]
async fn error_after_output_returns_partial_content_marked_interrupted() {
    let (result, events) = record(
        vec![vec![text_event("Hello"), error_event("rate limited")]],
        false,
    )
    .await;
    let result = result.expect("received content should be kept");
    assert_eq!(result.content, "Hello");
    assert_eq!(result.interrupted.as_deref(), Some("rate limited"));
    assert_eq!(events, vec![text("Hello")]);

    let (result, _) = record(
        vec![vec![
            text_event("Partial answer"),
            error_event("error decoding response body: connection closed"),
        ]],
        false,
    )
    .await;
    let result = result.expect("partial content should be returned");
    assert_eq!(result.content, "Partial answer");
    assert!(result.interrupted.is_some());
}

#[tokio::test]
async fn provider_error_with_no_content_fails_with_stripped_message() {
    let (result, events) = record(vec![vec![error_event("boom")]], false).await;
    assert_eq!(result, Err(AgentError::Provider("boom".to_string())));
    assert!(events.is_empty());
}

#[tokio::test]
async fn cancellation_token_stops_after_the_current_chunk() {
    let token = CancellationToken::new();
    let cancel = token.clone();
    let mut events = Vec::new();
    let mut sink = |event: TurnEvent| {
        events.push(event);
        cancel.cancel();
        true
    };
    let result = run_turn(
        scripted_agent(
            vec![vec![
                text_event("Hel"),
                text_event("lo"),
                text_event(" world"),
                final_event(),
            ]],
            false,
        ),
        Message::user("test prompt"),
        Vec::new(),
        &token,
        &TurnOptions::new(MAX_TURNS, "test"),
        &mut sink,
    )
    .await
    .expect("cancelled turn returns the content received so far");
    assert_eq!(events, vec![text("Hel")]);
    assert_eq!(result.content, "Hel");
    assert!(result.cancelled);
    assert_eq!(result.interrupted, None);
}

#[tokio::test]
async fn sink_returning_false_stops_with_partial_content() {
    let mut events = Vec::new();
    let mut sink = |event: TurnEvent| {
        events.push(event);
        false
    };
    let result = run_turn(
        scripted_agent(
            vec![vec![text_event("A"), text_event("B"), final_event()]],
            false,
        ),
        Message::user("test prompt"),
        Vec::new(),
        &CancellationToken::new(),
        &TurnOptions::new(MAX_TURNS, "test"),
        &mut sink,
    )
    .await
    .expect("sink cancellation returns the content received so far");
    assert_eq!(events, vec![text("A")]);
    assert_eq!(result.content, "A");
    assert!(result.cancelled);
}

#[tokio::test]
async fn xml_thinking_is_extracted_and_api_reasoning_takes_precedence() {
    let (result, events) = record(
        vec![vec![
            text_event("<think>hidden step</think>The answer"),
            final_event(),
        ]],
        false,
    )
    .await;
    let result = result.expect("turn succeeds");
    assert_eq!(result.content, "The answer");
    assert_eq!(result.reasoning.as_deref(), Some("hidden step"));
    assert_eq!(events, vec![text("<think>hidden step</think>The answer")]);

    let (result, _) = record(
        vec![vec![
            reasoning_delta_event("r1", "model thoughts"),
            text_event("<think>xml thoughts</think>visible"),
            final_event(),
        ]],
        false,
    )
    .await;
    let result = result.expect("turn succeeds");
    assert_eq!(result.content, "visible");
    assert_eq!(result.reasoning.as_deref(), Some("model thoughts"));
}

#[tokio::test]
async fn turn_cap_limits_model_calls() {
    // Two scripted calls, each requesting a tool; a cap of 1 must stop
    // before the second model call is made.
    let agent = scripted_agent(
        vec![vec![
            tool_call_event("call-1", "echo", json!({"text": "x"})),
            final_event(),
        ]],
        true,
    );
    let mut sink = |_event: TurnEvent| true;
    let result = run_turn(
        agent,
        Message::user("test prompt"),
        Vec::new(),
        &CancellationToken::new(),
        &TurnOptions::new(1, "test"),
        &mut sink,
    )
    .await;
    // rig reports hitting the cap as an error; with no text output the turn
    // fails instead of calling the model a second time.
    assert!(result.is_err(), "cap reached: {result:?}");
}

#[tokio::test]
async fn empty_stream_completes_with_empty_result() {
    let (result, events) = record(vec![vec![final_event()]], false).await;
    let result = result.expect("turn succeeds");
    assert_eq!(result.content, "");
    assert_eq!(result.reasoning, None);
    assert!(events.is_empty());
}

#[tokio::test]
async fn a_call_to_an_unregistered_tool_is_answered_with_an_error() {
    let model = scripted_model(vec![
        vec![tool_call_event("call-1", "nope", json!({})), final_event()],
        vec![text_event("recovered"), final_event()],
    ]);
    let (result, events) =
        record_agent(AgentBuilder::new(model.clone()).tool(EchoTool).build()).await;
    let result = result.expect("the turn continues after an unknown tool");
    assert_eq!(result.content, "recovered");

    let message = unknown_tool::unknown_tool_message("nope", &["echo".to_string()]);
    assert!(
        message.starts_with("Error: unknown tool 'nope'"),
        "{message}"
    );
    assert_eq!(
        events,
        vec![
            TurnEvent::ToolCallQueued {
                id: "call-1".into(),
                call_id: None,
                name: "nope".into(),
                arguments_json: "{}".into(),
            },
            completed("call-1", &message),
            text("recovered"),
        ]
    );

    // The model's next call carries the error as the call's result.
    let history = &model.requests()[1].chat_history;
    let answered = history.iter().any(|message| match &**message {
        Message::User { content } => content.iter().any(
            |part| matches!(part, rig::message::UserContent::ToolResult(result) if result.is_error),
        ),
        _ => false,
    });
    assert!(answered, "{history:?}");
}

#[tokio::test]
async fn repeated_calls_to_unregistered_tools_end_the_turn() {
    let unknown = |id: &str| vec![tool_call_event(id, "nope", json!({})), final_event()];
    let mut calls: Vec<Vec<MockEvent>> = (0..unknown_tool::MAX_UNKNOWN_TOOL_CALLS)
        .map(|i| unknown(&format!("call-{i}")))
        .collect();
    calls.push(unknown("call-last"));
    let (result, events) = record(calls, true).await;
    let error = result.expect_err("the cap ends the turn");
    assert!(error.to_string().contains("nope"), "{error}");
    let answered = events
        .iter()
        .filter(|event| matches!(event, TurnEvent::ToolCallCompleted { .. }))
        .count();
    assert_eq!(answered, unknown_tool::MAX_UNKNOWN_TOOL_CALLS);
}

#[tokio::test]
async fn a_cap_of_one_allows_a_single_answering_call() {
    let mut sink = |_event: TurnEvent| true;
    let result = run_turn(
        scripted_agent(vec![vec![text_event("only call"), final_event()]], false),
        Message::user("test prompt"),
        Vec::new(),
        &CancellationToken::new(),
        &TurnOptions::new(1, "test"),
        &mut sink,
    )
    .await
    .expect("one model call fits a cap of one");
    assert_eq!(result.content, "only call");
}

async fn run_with_budget(
    model: ScriptedModel,
    max_turns: usize,
) -> (Result<TurnResult, AgentError>, Vec<TurnEvent>) {
    let agent = AgentBuilder::new(model).tool(EchoTool).build();
    let mut events = Vec::new();
    let mut sink = |event: TurnEvent| {
        events.push(event);
        true
    };
    let result = run_turn(
        agent,
        Message::user("test prompt"),
        Vec::new(),
        &CancellationToken::new(),
        &TurnOptions::new(max_turns, "test"),
        &mut sink,
    )
    .await;
    (result, events)
}

fn has_limit_notice(request: &rig::completion::CompletionRequest) -> bool {
    request.chat_history.iter().any(|message| {
        matches!(message.as_ref(), Message::System { content } if content == limit::TURN_LIMIT_NOTICE)
    })
}

#[tokio::test]
async fn final_call_at_the_limit_runs_without_tools_and_summarizes() {
    let model = scripted_model(vec![
        vec![
            tool_call_event("call-1", "echo", json!({"text": "one"})),
            final_event(),
        ],
        vec![text_event("Summary of the work"), final_event()],
    ]);
    let requests = model.clone();

    let (result, events) = run_with_budget(model, 2).await;

    let result = result.expect("turn succeeds");
    assert_eq!(result.content, "Summary of the work");
    assert_eq!(result.interrupted, None);
    assert_eq!(events.last(), Some(&text("Summary of the work")));

    let requests = requests.requests();
    assert_eq!(requests.len(), 2);
    assert_ne!(requests[0].tool_choice, Some(ToolChoice::None));
    assert!(!has_limit_notice(&requests[0]));
    assert_eq!(requests[1].tool_choice, Some(ToolChoice::None));
    assert!(has_limit_notice(&requests[1]));
    // Tool definitions stay advertised for the tool history.
    assert!(!requests[1].tools.is_empty());
}

#[tokio::test]
async fn tools_requested_on_the_final_call_are_not_run() {
    let (result, events) = run_with_budget(
        scripted_model(vec![
            vec![
                tool_call_event("call-1", "echo", json!({"text": "one"})),
                final_event(),
            ],
            vec![
                text_event("Partial summary"),
                tool_call_event("call-2", "echo", json!({"text": "two"})),
                final_event(),
            ],
        ]),
        2,
    )
    .await;

    let result = result.expect("turn ends without an error");
    assert_eq!(result.content, "Partial summary");
    assert_eq!(result.interrupted, None);
    assert!(!events.contains(&completed("call-2", "echo: two")));
}

#[tokio::test]
async fn single_call_budget_is_left_unpatched() {
    let model = scripted_model(vec![vec![text_event("Hi"), final_event()]]);
    let requests = model.clone();

    let (result, _) = run_with_budget(model, 1).await;

    assert_eq!(result.expect("turn succeeds").content, "Hi");
    let requests = requests.requests();
    assert_ne!(requests[0].tool_choice, Some(ToolChoice::None));
    assert!(!has_limit_notice(&requests[0]));
}

#[tokio::test]
async fn usage_is_summed_over_every_model_call_of_the_turn() {
    let (result, _) = record(
        vec![
            vec![
                tool_call_event("call-1", "echo", json!({"text": "first"})),
                final_event_with_usage(100, 10),
            ],
            vec![
                tool_call_event("call-2", "echo", json!({"text": "second"})),
                final_event_with_usage(150, 20),
            ],
            vec![text_event("Done"), final_event_with_usage(200, 30)],
        ],
        true,
    )
    .await;
    let result = result.expect("turn succeeds");
    assert_eq!(
        result.usage,
        TurnUsage {
            input_tokens: 450,
            output_tokens: 60,
        }
    );
}

#[tokio::test]
async fn speed_counts_every_model_calls_reported_output() {
    let (result, _) = record(
        vec![
            vec![
                tool_call_event("call-1", "echo", json!({"text": "first"})),
                final_event_with_usage(100, 10),
            ],
            vec![
                text_event("Do"),
                text_event("ne"),
                final_event_with_usage(200, 30),
            ],
        ],
        true,
    )
    .await;
    let speed = result.expect("turn succeeds").speed.expect("timed");
    assert_eq!(speed.output_tokens, 40);
    assert!(speed.generation_ms >= 1);
    assert!(!speed.estimated);
}

#[tokio::test]
async fn speed_is_estimated_when_the_provider_reports_no_usage() {
    let (result, _) = record(
        vec![vec![text_event("abcd"), text_event("efgh"), final_event()]],
        false,
    )
    .await;
    let speed = result.expect("turn succeeds").speed.expect("timed");
    assert_eq!(speed.output_tokens, 2);
    assert!(speed.estimated);
}

#[tokio::test]
async fn a_refusal_with_text_is_the_reply_not_a_failure() {
    let (result, events) = record(
        vec![vec![
            text_event("I can't help with that."),
            content_filter_final_event(),
        ]],
        false,
    )
    .await;
    let result = result.expect("the refusal is a reply");
    assert_eq!(result.content, "I can't help with that.");
    assert_eq!(result.interrupted, None);
    assert!(!result.cancelled);
    assert_eq!(events.len(), 1);
}

#[tokio::test]
async fn a_filtered_reply_without_text_still_fails() {
    let (result, _) = record(vec![vec![content_filter_final_event()]], false).await;
    assert!(result.is_err());
}

#[tokio::test]
async fn a_later_filtered_call_does_not_pass_on_earlier_text() {
    let (result, _) = record(
        vec![
            vec![
                text_event("Let me check. "),
                tool_call_event("c1", "echo", json!({ "text": "x" })),
                final_event(),
            ],
            vec![content_filter_final_event()],
        ],
        true,
    )
    .await;
    let result = result.expect("the earlier text is kept");
    assert!(
        result.interrupted.is_some(),
        "the filtered call is reported"
    );
}

/// An agent built the way every host builds one (`build_agent`).
fn shared_agent(calls: Vec<Vec<MockEvent>>, with_echo_tool: bool) -> Agent {
    let mut builder = AgentBuilder::new(scripted_model(calls));
    if with_echo_tool {
        builder = builder.tool(EchoTool);
    }
    crate::agent::build_agent(
        builder,
        None,
        &crate::types::SamplingParameters::default(),
        crate::agent::AgentExtras::default(),
    )
    .expect("agent builds")
}

#[tokio::test]
async fn an_unknown_finish_reason_ends_the_reply_normally() {
    let (result, events) = record_agent(shared_agent(
        vec![vec![text_event("Done."), unknown_final_event("eos_token")]],
        false,
    ))
    .await;
    let result = result.expect("an unknown finish reason is a stop");
    assert_eq!(result.content, "Done.");
    assert_eq!(result.interrupted, None);
    assert_eq!(events, vec![text("Done.")]);
}

#[tokio::test]
async fn tool_calls_run_after_an_unknown_finish_reason() {
    let (result, events) = record_agent(shared_agent(
        vec![
            vec![
                tool_call_event("c1", "echo", json!({ "text": "x" })),
                unknown_final_event("tool_use_custom"),
            ],
            vec![text_event("ok"), final_event()],
        ],
        true,
    ))
    .await;
    let result = result.expect("the turn continues after the tool");
    assert_eq!(result.content, "ok");
    assert_eq!(result.interrupted, None);
    assert!(events.contains(&completed("c1", "echo: x")));
}

#[tokio::test]
async fn a_filtered_reply_without_text_fails_on_a_shared_agent() {
    let (result, _) = record_agent(shared_agent(
        vec![vec![content_filter_final_event()]],
        false,
    ))
    .await;
    assert!(result.is_err());
}

/// Counts the calls running at once.
struct OverlapTool {
    running: Arc<std::sync::atomic::AtomicUsize>,
    most: Arc<std::sync::atomic::AtomicUsize>,
}

impl rig::tool::Tool for OverlapTool {
    const NAME: &'static str = "echo";
    type Args = serde_json::Value;
    type Output = String;
    type Error = std::convert::Infallible;

    fn description(&self) -> String {
        "Wait a moment".into()
    }

    fn parameters(&self) -> serde_json::Value {
        json!({ "type": "object", "properties": {} })
    }

    async fn call(
        &self,
        _context: &mut rig::tool::ToolContext,
        _args: serde_json::Value,
    ) -> Result<String, std::convert::Infallible> {
        use std::sync::atomic::Ordering;
        let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(now, Ordering::SeqCst);
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        self.running.fetch_sub(1, Ordering::SeqCst);
        Ok("done".into())
    }
}

/// A tool that states no footprint may change anything, so its calls run
/// one at a time.
#[tokio::test]
async fn calls_of_a_tool_without_a_footprint_run_one_at_a_time() {
    let most = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let model = scripted_model(vec![
        vec![
            tool_call_event("c1", "echo", json!({})),
            tool_call_event("c2", "echo", json!({})),
            tool_call_event("c3", "echo", json!({})),
            final_event(),
        ],
        vec![text_event("ok"), final_event()],
    ]);
    let agent = AgentBuilder::new(model)
        .tool(OverlapTool {
            running: Arc::default(),
            most: most.clone(),
        })
        .build();
    let (result, _) = record_agent(agent).await;
    result.expect("the turn succeeds");
    assert_eq!(most.load(std::sync::atomic::Ordering::SeqCst), 1);
}

/// What the tools of a reply did, in the order they did it.
type Steps = Arc<Mutex<Vec<(&'static str, String)>>>;

/// A dynamic tool named `name` that logs its start and end and waits a
/// moment between them, answering with its name.
fn logged_tool(name: &str, steps: &Steps) -> rig::tool::DynamicTool {
    let tool = name.to_string();
    let steps = steps.clone();
    rig::tool::DynamicTool::new(
        rig::message::ToolName::new(name).expect("a tool name"),
        "Wait a moment",
        json!({ "type": "object", "properties": {} }),
        move |_args| {
            let tool = tool.clone();
            let steps = steps.clone();
            Box::pin(async move {
                steps.lock().unwrap().push(("start", tool.clone()));
                tokio::time::sleep(std::time::Duration::from_millis(40)).await;
                steps.lock().unwrap().push(("end", tool.clone()));
                Ok(rig::tool::ToolOutput::text(tool))
            })
        },
    )
}

/// Run one reply calling `names` in order (call ids `c1`, `c2`, ...), each
/// tool registered as the turn registers tools.
async fn run_reply(names: &[&str]) -> (Vec<(&'static str, String)>, Vec<TurnEvent>) {
    let steps = Steps::default();
    let mut reply: Vec<MockEvent> = names
        .iter()
        .enumerate()
        .map(|(i, name)| tool_call_event(&format!("c{}", i + 1), name, json!({})))
        .collect();
    reply.push(final_event());
    let model = scripted_model(vec![reply, vec![text_event("ok"), final_event()]]);
    let mut unique: Vec<&str> = names.to_vec();
    unique.sort_unstable();
    unique.dedup();
    let tools = unique
        .iter()
        .map(|name| logged_tool(name, &steps))
        .collect();
    let agent = crate::tool_concurrency::register(AgentBuilder::new(model), tools).build();
    let (result, events) = record_agent(agent).await;
    result.expect("the turn succeeds");
    let steps = steps.lock().unwrap().clone();
    (steps, events)
}

/// The most calls running at once.
fn most_at_once(steps: &[(&'static str, String)]) -> usize {
    let mut running = 0usize;
    let mut most = 0;
    for (step, _) in steps {
        if *step == "start" {
            running += 1;
            most = most.max(running);
        } else {
            running -= 1;
        }
    }
    most
}

fn step(kind: &'static str, tool: &str) -> (&'static str, String) {
    (kind, tool.to_string())
}

#[tokio::test]
async fn read_only_calls_of_one_reply_run_together() {
    let (steps, _) = run_reply(&["web_search", "web_fetch", "read", "web_search"]).await;
    assert_eq!(most_at_once(&steps), 4, "{steps:?}");
}

#[tokio::test]
async fn a_call_that_may_change_anything_runs_alone_in_call_order() {
    let (steps, _) = run_reply(&["web_search", "web_fetch", "bash", "read", "grep"]).await;
    // The two reads before bash run together and both end before it
    // starts; bash ends before the reads after it start.
    let bash_start = steps
        .iter()
        .position(|s| *s == step("start", "bash"))
        .unwrap();
    let bash_end = steps
        .iter()
        .position(|s| *s == step("end", "bash"))
        .unwrap();
    assert_eq!(bash_end, bash_start + 1, "bash ran alone: {steps:?}");
    assert_eq!(most_at_once(&steps[..bash_start]), 2, "{steps:?}");
    assert_eq!(most_at_once(&steps[bash_end + 1..]), 2, "{steps:?}");
    for tool in ["web_search", "web_fetch"] {
        let end = steps.iter().position(|s| *s == step("end", tool)).unwrap();
        assert!(end < bash_start, "{tool} ends before bash: {steps:?}");
    }
    for tool in ["read", "grep"] {
        let start = steps
            .iter()
            .position(|s| *s == step("start", tool))
            .unwrap();
        assert!(start > bash_end, "{tool} starts after bash: {steps:?}");
    }
}

#[tokio::test]
async fn unknown_tools_run_one_at_a_time() {
    let (steps, _) = run_reply(&["some_platform_tool", "write", "some_platform_tool"]).await;
    assert_eq!(most_at_once(&steps), 1, "{steps:?}");
}

#[tokio::test]
async fn results_of_calls_run_together_arrive_in_call_order() {
    let (_, events) = run_reply(&["web_fetch", "web_search", "read"]).await;
    let completed: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            TurnEvent::ToolCallCompleted { id, .. } => Some(id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(completed, ["c1", "c2", "c3"]);
}

#[test]
fn connection_errors_are_told_from_provider_errors() {
    for error in [
        "HttpError: Http client error: error decoding response body",
        "ProviderError: error sending request for url (http://localhost:11434/api/chat)",
        "Connection reset by peer (os error 54)",
        "operation timed out",
        "The Internet connection appears to be offline.",
    ] {
        assert!(is_connection_error(error), "{error}");
    }
    for error in [
        "Invalid status code 401 Unauthorized: invalid api key",
        "model 'gemma9' not found",
        "Rate limit exceeded",
    ] {
        assert!(!is_connection_error(error), "{error}");
    }
}
