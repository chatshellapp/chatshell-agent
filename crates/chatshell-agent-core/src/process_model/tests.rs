use super::*;

fn text(id: &str, content: &str, order: i64) -> TextStep {
    TextStep {
        id: id.to_string(),
        content: content.to_string(),
        order,
    }
}

fn call(id: &str, order: i64) -> ToolStep {
    ToolStep {
        id: id.to_string(),
        order,
    }
}

fn thinking(id: &str, content: &str, active: bool) -> ProcessItem {
    ProcessItem::Thinking {
        id: id.to_string(),
        content: content.to_string(),
        active,
    }
}

fn tool(id: &str) -> ProcessItem {
    ProcessItem::Tool {
        id: id.to_string(),
        thinking: None,
    }
}

fn content(id: &str, body: &str) -> ProcessItem {
    ProcessItem::Content {
        id: id.to_string(),
        content: body.to_string(),
    }
}

fn ids(items: &[ProcessItem]) -> Vec<&str> {
    items.iter().map(ProcessItem::id).collect()
}

fn entry_ids(segment: &ProcessSegment) -> Vec<&str> {
    match segment {
        ProcessSegment::Line { entries, .. } => entries.iter().map(LineEntry::id).collect(),
        ProcessSegment::Content { .. } => panic!("line expected"),
    }
}

// MARK: Grouping and the answer split

#[test]
fn text_between_tool_calls_is_body_text_and_each_run_of_steps_is_one_line() {
    let turn = build_turn(&TurnSource {
        message_content: "Let me look. Found two. Here is the answer.".into(),
        tool_calls: vec![call("t1", 1), call("t2", 2), call("t3", 5)],
        thinking: vec![text("th0", "plan", 0), text("th4", "compare", 4)],
        content_blocks: vec![
            text("b3", "Found two.", 3),
            text("b6", "Here is the answer.", 6),
        ],
        ..Default::default()
    });
    assert_eq!(turn.answer, "Here is the answer.");
    let segments = segment_steps(&turn.steps);
    assert_eq!(segments.len(), 3);
    let ProcessSegment::Line { id, .. } = &segments[0] else {
        panic!("line expected")
    };
    // The line's id is its first tool call's, stable from live to saved.
    assert_eq!(id, "t1");
    // Thinking before a call is its own entry, ahead of it.
    assert_eq!(entry_ids(&segments[0]), ["t1:thinking", "t1", "t2"]);
    assert_eq!(
        segments[1],
        ProcessSegment::Content {
            id: "b3".into(),
            content: "Found two.".into()
        }
    );
    assert_eq!(entry_ids(&segments[2]), ["t3:thinking", "t3"]);
}

#[test]
fn without_text_between_tools_the_message_text_is_the_answer() {
    let turn = build_turn(&TurnSource {
        message_content: "All done.".into(),
        tool_calls: vec![call("t1", 0)],
        ..Default::default()
    });
    assert_eq!(turn.answer, "All done.");
    assert_eq!(ids(&turn.steps), ["t1"]);
}

#[test]
fn a_plain_answer_has_no_process_and_thinking_alone_is_the_process() {
    let plain = build_turn(&TurnSource {
        message_content: "Hi".into(),
        ..Default::default()
    });
    assert!(plain.steps.is_empty());
    assert_eq!(plain.answer, "Hi");

    let thought = build_turn(&TurnSource {
        message_content: "Hi".into(),
        thinking: vec![text("th", "hmm", 0)],
        ..Default::default()
    });
    assert_eq!(thought.steps, [thinking("th", "hmm", false)]);
    assert_eq!(thought.answer, "Hi");
}

#[test]
fn inline_think_tags_become_thinking_and_stay_open_while_live() {
    let saved = build_turn(&TurnSource {
        message_content: "<think>plan</think>Answer".into(),
        ..Default::default()
    });
    assert_eq!(saved.steps, [thinking("tags", "plan", false)]);
    assert_eq!(saved.answer, "Answer");
    assert!(!saved.answer_thinking_open);

    let live = build_turn(&TurnSource {
        message_content: "<think>still going".into(),
        live: true,
        ..Default::default()
    });
    assert!(live.answer_thinking_open);
    assert_eq!(live.steps, [thinking("tags", "still going", true)]);
}

#[test]
fn stored_thinking_wins_over_inline_tags() {
    let turn = build_turn(&TurnSource {
        message_content: "<think>dup</think>Answer".into(),
        thinking: vec![text("th", "stored", 0)],
        ..Default::default()
    });
    assert_eq!(turn.steps, [thinking("th", "stored", false)]);
}

#[test]
fn active_thinking_id_marks_the_streaming_segment() {
    let turn = build_turn(&TurnSource {
        thinking: vec![text("th", "hmm", 0)],
        active_thinking_id: Some("th".into()),
        live: true,
        ..Default::default()
    });
    assert_eq!(turn.steps, [thinking("th", "hmm", true)]);
}

#[test]
fn think_tags_inside_a_block_become_its_own_thinking() {
    let turn = build_turn(&TurnSource {
        tool_calls: vec![call("t1", 0)],
        content_blocks: vec![text("b", "<think>hidden</think>visible", 1)],
        ..Default::default()
    });
    assert_eq!(turn.answer, "visible");
    assert_eq!(
        turn.steps.last(),
        Some(&thinking("b:think", "hidden", false))
    );
}

#[test]
fn on_a_tie_thinking_comes_before_text_and_consecutive_thinking_merges() {
    let items = group_ordered_steps(vec![
        OrderedStep::Thinking {
            id: "a".into(),
            content: "one".into(),
            active: false,
        },
        OrderedStep::Thinking {
            id: "b".into(),
            content: "two".into(),
            active: false,
        },
        OrderedStep::Content {
            id: "c".into(),
            content: "text".into(),
        },
    ]);
    assert_eq!(
        items,
        [thinking("a", "one\n\ntwo", false), content("c", "text")]
    );

    let turn = build_turn(&TurnSource {
        tool_calls: vec![call("t", 1)],
        thinking: vec![text("th", "first", 2)],
        content_blocks: vec![text("b", "body", 2), text("end", "done", 3)],
        ..Default::default()
    });
    // Thinking on the block's tie sorts first; the answer starts at the
    // first text after the last call and takes every later block.
    assert_eq!(ids(&turn.steps), ["t", "th"]);
    assert_eq!(turn.answer, "body\n\ndone");
}

#[test]
fn streaming_thinking_stays_its_own_step_until_it_is_done() {
    let items = group_ordered_steps(vec![
        OrderedStep::Thinking {
            id: "a".into(),
            content: "live".into(),
            active: true,
        },
        OrderedStep::Tool { id: "t1".into() },
    ]);
    assert_eq!(items, [thinking("a", "live", true), tool("t1")]);
}

#[test]
fn the_fold_keeps_thinking_right_after_the_last_tool_call() {
    let split = split_run(vec![
        tool("t"),
        thinking("th", "check", false),
        content("c", "answer"),
    ]);
    assert_eq!(ids(&split.fold), ["t", "th"]);
    assert_eq!(ids(&split.after), ["c"]);

    // Without tool calls, the thinking before the first text is the process.
    let no_tools = split_run(vec![thinking("th", "x", false), content("c", "y")]);
    assert_eq!(ids(&no_tools.fold), ["th"]);
    assert!(split_run(vec![content("c", "y")]).fold.is_empty());
}

// MARK: Step lines

fn view(id: &str, kind: ToolLabelKind, status: StepStatus) -> LineToolView {
    LineToolView {
        id: id.into(),
        kind,
        status,
    }
}

fn line_tool(id: &str) -> LineEntry {
    LineEntry::Tool { id: id.into() }
}

fn line_thinking(id: &str, content: &str, active: bool) -> LineEntry {
    LineEntry::Thinking {
        id: id.into(),
        content: content.into(),
        active,
    }
}

#[test]
fn a_running_line_names_the_first_unfinished_call() {
    let entries = [line_tool("a"), line_tool("b"), line_tool("c")];
    let tools = [
        view("a", ToolLabelKind::Read, StepStatus::Completed),
        view("b", ToolLabelKind::Bash, StepStatus::Running),
        view("c", ToolLabelKind::WebSearch, StepStatus::Pending),
    ];
    let state = step_line_state(&entries, &tools, true, false);
    assert!(state.running);
    assert_eq!(state.label, LineLabel::Running(ToolLabelKind::Bash));
    assert_eq!(state.icon, LineIcon::Tool(ToolLabelKind::Bash));
    assert_eq!(state.active_entry_id.as_deref(), Some("b"));
}

#[test]
fn a_finished_line_reads_tools_used_with_the_first_tool_icon() {
    let entries = [
        line_thinking("t", "plan", false),
        line_tool("a"),
        line_tool("b"),
    ];
    let tools = [
        view("a", ToolLabelKind::WebSearch, StepStatus::Completed),
        view("b", ToolLabelKind::Bash, StepStatus::Completed),
    ];
    let state = step_line_state(&entries, &tools, false, false);
    assert!(!state.running);
    assert_eq!(state.label, LineLabel::ToolsUsed);
    assert_eq!(state.icon, LineIcon::Tool(ToolLabelKind::WebSearch));

    let thought = step_line_state(&[line_thinking("t", "x", false)], &[], false, false);
    assert_eq!(thought.icon, LineIcon::Thinking);
    assert_eq!(thought.label, LineLabel::Thought);
}

#[test]
fn a_page_just_loaded_at_the_live_end_keeps_the_line() {
    let entries = [line_tool("s"), line_tool("f")];
    let tools = [
        view("s", ToolLabelKind::WebSearch, StepStatus::Completed),
        view("f", ToolLabelKind::WebFetch, StepStatus::Completed),
    ];
    let state = step_line_state(&entries, &tools, true, true);
    assert!(!state.running);
    assert_eq!(state.label, LineLabel::Done(ToolLabelKind::WebFetch));
    assert_eq!(state.icon, LineIcon::Tool(ToolLabelKind::WebFetch));
    assert_eq!(state.active_entry_id.as_deref(), Some("f"));

    // Not the run's last segment, or the run is over: tools used.
    assert_eq!(
        step_line_state(&entries, &tools, true, false).label,
        LineLabel::ToolsUsed
    );
    assert_eq!(
        step_line_state(&entries, &tools, false, true).label,
        LineLabel::ToolsUsed
    );
    // Any other finished tool does not linger.
    let tools = [
        view("s", ToolLabelKind::WebSearch, StepStatus::Completed),
        view("f", ToolLabelKind::Bash, StepStatus::Completed),
    ];
    assert_eq!(
        step_line_state(&entries, &tools, true, true).label,
        LineLabel::ToolsUsed
    );
}

#[test]
fn a_fetch_names_its_page_by_title_once_loaded() {
    let input = Some(r#"{"url":"https://www.docs.rs/serde"}"#);
    assert_eq!(
        tool_object("web_fetch", input, None),
        Some(ToolObject::Text("docs.rs".into()))
    );
    let output = serde_json::to_string("# Serde - Rust\n\n**URL:** x").unwrap();
    assert_eq!(
        tool_object("web_fetch", input, Some(&output)),
        Some(ToolObject::Text("Serde - Rust".into()))
    );
}

#[test]
fn a_thinking_line_types_the_flattened_thought_while_live() {
    let state = step_line_state(
        &[line_thinking("t", "**Labels** panel\n1", true)],
        &[],
        true,
        false,
    );
    assert_eq!(state.label, LineLabel::Thinking);
    assert_eq!(state.icon, LineIcon::Thinking);
    assert_eq!(state.thought.as_deref(), Some("Labels panel 1"));
}

// MARK: Statuses and the summary

#[test]
fn step_status_maps_the_stored_status_and_an_unoverridden_block_wins() {
    assert_eq!(
        tool_step_status(Some("pending"), false),
        StepStatus::Pending
    );
    assert_eq!(
        tool_step_status(Some("running"), false),
        StepStatus::Running
    );
    assert_eq!(tool_step_status(Some("error"), false), StepStatus::Failed);
    assert_eq!(
        tool_step_status(Some("cancelled"), false),
        StepStatus::Canceled
    );
    assert_eq!(
        tool_step_status(Some("skipped"), false),
        StepStatus::Skipped
    );
    assert_eq!(
        tool_step_status(Some("success"), false),
        StepStatus::Completed
    );
    assert_eq!(tool_step_status(Some("SUCCESS"), true), StepStatus::Blocked);
    assert_eq!(tool_step_status(None, false), StepStatus::Completed);

    // A finished run's unfinished call was cut off with it.
    assert_eq!(
        settled_status(StepStatus::Running, false),
        StepStatus::Canceled
    );
    assert_eq!(
        settled_status(StepStatus::Running, true),
        StepStatus::Running
    );
    assert_eq!(
        settled_status(StepStatus::Failed, false),
        StepStatus::Failed
    );
}

fn summary_of(
    live: bool,
    outcome: Option<RunOutcome>,
    statuses: &[StepStatus],
    thinking_active: bool,
) -> GroupSummary {
    let tools: Vec<_> = statuses
        .iter()
        .map(|s| (ToolLabelKind::WebSearch, *s))
        .collect();
    summarize(live, outcome, 1, thinking_active, &tools)
}

#[test]
fn group_status_follows_the_first_matching_rule() {
    use StepStatus::*;
    let status =
        |live, outcome, statuses: &[StepStatus]| summary_of(live, outcome, statuses, false).status;
    assert_eq!(status(true, None, &[Failed]), GroupStatus::Running);
    assert_eq!(
        status(false, Some(RunOutcome::Failed), &[Completed]),
        GroupStatus::Failed
    );
    assert_eq!(
        status(false, Some(RunOutcome::Cancelled), &[]),
        GroupStatus::Canceled
    );
    assert_eq!(
        status(false, None, &[Blocked, Blocked]),
        GroupStatus::Blocked
    );
    assert_eq!(
        status(false, None, &[Completed, Failed]),
        GroupStatus::PartiallyFailed
    );
    assert_eq!(status(false, None, &[Failed, Blocked]), GroupStatus::Failed);
    assert_eq!(status(false, None, &[Canceled]), GroupStatus::Canceled);
    assert_eq!(status(false, None, &[Completed]), GroupStatus::Completed);
    assert_eq!(status(false, None, &[]), GroupStatus::Completed);
}

#[test]
fn while_live_the_first_unfinished_call_is_active_else_thinking() {
    let tools = [
        (ToolLabelKind::WebSearch, StepStatus::Completed),
        (ToolLabelKind::WebFetch, StepStatus::Running),
        (ToolLabelKind::Bash, StepStatus::Pending),
    ];
    let running = summarize(true, None, 0, false, &tools);
    assert_eq!(
        running.active,
        Some(ActiveStep::Tool(ToolLabelKind::WebFetch))
    );
    assert_eq!(running.tool_count, 3);
    assert!(!running.has_thinking);
    assert_eq!(
        summary_of(true, None, &[], true).active,
        Some(ActiveStep::Thinking)
    );
    assert_eq!(summary_of(false, None, &[], true).active, None);
}

#[test]
fn the_fold_is_open_while_running_or_without_an_answer() {
    let live = summary_of(true, None, &[], false);
    assert!(default_expanded(&live, true));
    let done = summary_of(false, None, &[], false);
    assert!(default_expanded(&done, false));
    assert!(!default_expanded(&done, true));
    // A failed call does not keep it open: the answer explains it.
    let failed = summary_of(false, None, &[StepStatus::Failed], false);
    assert!(!default_expanded(&failed, true));
}

// MARK: Header

fn header(f: impl FnOnce(&mut HeaderInput)) -> ProcessHeader {
    let mut input = HeaderInput {
        live: true,
        started_at_ms: Some(0),
        ..Default::default()
    };
    f(&mut input);
    process_header(input)
}

#[test]
fn before_the_first_event_the_spinner_stands_alone_until_a_slow_step_has_run_a_second() {
    let waiting = |now| {
        header(|h| {
            h.waiting = true;
            h.started_at_ms = None;
            h.now_ms = now;
            h.preparing_since_ms = Some(1_000);
        })
    };
    assert_eq!(
        waiting(1_500),
        ProcessHeader::Waiting {
            show_preparing: false
        }
    );
    assert_eq!(
        waiting(2_000),
        ProcessHeader::Waiting {
            show_preparing: true
        }
    );
}

#[test]
fn the_live_header_names_the_work_then_its_time_from_the_first_second() {
    assert_eq!(
        header(|h| {
            h.now_ms = 999;
            h.has_thinking = true;
        }),
        ProcessHeader::Now {
            only_thinking: true
        }
    );
    assert_eq!(
        header(|h| {
            h.now_ms = 12_000;
            h.has_thinking = true;
        }),
        ProcessHeader::RunningFor {
            only_thinking: true,
            elapsed_ms: 12_000
        }
    );
    // From its first tool call it works, also when it thinks again.
    assert_eq!(
        header(|h| {
            h.now_ms = 5_000;
            h.has_thinking = true;
            h.has_tools = true;
        }),
        ProcessHeader::RunningFor {
            only_thinking: false,
            elapsed_ms: 5_000
        }
    );
    // A reply that streams text without thinking works too.
    assert_eq!(
        header(|_| {}),
        ProcessHeader::Now {
            only_thinking: false
        }
    );
}

#[test]
fn a_finished_header_reads_worked_thought_or_completed() {
    let done = |f: &dyn Fn(&mut HeaderInput)| {
        header(|h| {
            h.live = false;
            f(h);
        })
    };
    assert_eq!(
        done(&|h| {
            h.has_tools = true;
            h.wall_ms = Some(49_000);
        }),
        ProcessHeader::Done {
            used_tools: true,
            wall_ms: 49_000
        }
    );
    assert_eq!(
        done(&|h| {
            h.has_thinking = true;
            h.wall_ms = Some(12_000);
        }),
        ProcessHeader::Done {
            used_tools: false,
            wall_ms: 12_000
        }
    );
    assert_eq!(
        done(&|h| h.wall_ms = Some(999)),
        ProcessHeader::NoDuration { ended: None }
    );
    assert_eq!(
        done(&|h| h.outcome = Some(RunOutcome::Cancelled)),
        ProcessHeader::NoDuration {
            ended: Some(RunOutcome::Cancelled)
        }
    );
    assert_eq!(
        run_ending(false, GroupStatus::Canceled, None),
        Some(RunOutcome::Cancelled)
    );
    assert_eq!(
        run_ending(false, GroupStatus::Failed, Some(RunOutcome::Failed)),
        Some(RunOutcome::Failed)
    );
    assert_eq!(run_ending(true, GroupStatus::Running, None), None);
}

// MARK: Durations, ticker, labels, objects

#[test]
fn durations_split_derive_from_rows_and_format_per_entry() {
    assert_eq!(split_duration(65_400), (1, 5));
    assert_eq!(split_duration(-5), (0, 0));
    assert_eq!(
        saved_wall_ms(
            Some("2026-01-01T00:00:00.000Z"),
            "2026-01-01T00:00:30.500Z",
            true
        ),
        Some(30_500)
    );
    assert_eq!(
        saved_wall_ms(
            Some("2026-12-12T10:00:00Z"),
            "2026-12-12T10:00:49.500Z",
            true
        ),
        Some(49_500)
    );
    assert_eq!(
        saved_wall_ms(
            Some("2026-01-01T00:00:00.000Z"),
            "2026-01-01T00:00:30.500Z",
            false
        ),
        None
    );
    assert_eq!(saved_wall_ms(None, "2026-01-01T00:00:30.500Z", true), None);
    assert_eq!(
        saved_wall_ms(Some("2026-01-01T00:01:00Z"), "2026-01-01T00:00:00Z", true),
        None
    );
    assert_eq!(format_step_duration(Some(0)), None);
    assert_eq!(format_step_duration(None), None);
    assert_eq!(format_step_duration(Some(350)).as_deref(), Some("350ms"));
    assert_eq!(format_step_duration(Some(1_234)).as_deref(), Some("1.2s"));
    assert_eq!(format_step_duration(Some(1_240)).as_deref(), Some("1.2s"));
}

#[test]
fn the_thought_ticker_shows_flat_text() {
    assert_eq!(
        flatten_thought("  **Labels**\n\npanel 1: `sunlight`").as_deref(),
        Some("Labels panel 1: sunlight")
    );
    assert_eq!(
        flatten_thought("  # Plan\n\n- *one*  `two`").as_deref(),
        Some("Plan - one two")
    );
    assert_eq!(flatten_thought("  \n "), None);
}

#[test]
fn tool_labels_follow_desktop() {
    assert_eq!(tool_label_kind("web_search"), ToolLabelKind::WebSearch);
    assert_eq!(tool_label_kind("mcp_tool_use"), ToolLabelKind::Mcp);
    assert_eq!(
        tool_label_kind("mcp__github__list_issues"),
        ToolLabelKind::Mcp
    );
    assert_eq!(tool_label_kind("mcp_schema"), ToolLabelKind::McpSchema);
    assert_eq!(
        tool_label_kind("mcp_resource_read"),
        ToolLabelKind::McpResource
    );
    assert_eq!(tool_label_kind("ask_user"), ToolLabelKind::AskUser);
    assert_eq!(tool_label_kind("something_else"), ToolLabelKind::Generic);
    assert_eq!(
        parse_tool_name("mcp__github__list_issues"),
        ParsedToolName {
            tool_name: "list_issues".into(),
            server_name: Some("github".into())
        }
    );
    assert_eq!(parse_tool_name("mcp__broken").server_name, None);
}

#[test]
fn tool_objects_follow_desktop() {
    let object = |name: &str, input: &str| tool_object(name, Some(input), None);
    let text = |s: &str| Some(ToolObject::Text(s.to_string()));
    assert_eq!(object("web_search", r#"{"query":"cats"}"#), text("cats"));
    assert_eq!(
        object("web_fetch", r#"{"url":"https://www.example.com/a"}"#),
        text("example.com")
    );
    assert_eq!(
        object("read", r#"{"path":"attachment://report.pdf"}"#),
        text("report.pdf")
    );
    assert_eq!(
        object(
            "mcp_tool_use",
            r#"{"server":"github","tool":"list_issues","arguments":{"query":"open bugs"}}"#
        ),
        text("github/list_issues open bugs")
    );
    assert_eq!(
        object("mcp_tool_use", r#"{"server":"github","tool":"search"}"#),
        text("github/search")
    );
    assert_eq!(
        object(
            "mcp_resource_read",
            r#"{"server":"docs","uri":"file:///a"}"#
        ),
        text("docs file:///a")
    );
    assert_eq!(
        object("ask_user", r#"{"questions":[{},{}]}"#),
        Some(ToolObject::AskUserQuestions(2))
    );
    assert_eq!(
        object("mcp__github__list_issues", "{}"),
        text("github/list_issues")
    );
    assert_eq!(
        object("bash", r#"{"command":"ls","description":"List files"}"#),
        text("List files")
    );
    assert_eq!(object("glob", r#"{"pattern":"**/*.rs"}"#), text("**/*.rs"));
    assert_eq!(object("web_search", "not json"), None);
    assert_eq!(tool_object("web_search", None, None), None);
    let long = "x".repeat(100);
    assert_eq!(
        object("custom", &format!(r#"{{"query":"{long}"}}"#)),
        Some(ToolObject::Text(format!("{}\u{2026}", "x".repeat(80))))
    );
}

// ---- MCP tool names (moved from desktop) ----

#[test]
fn sanitize_server_name_keeps_alnum_and_hyphens() {
    assert_eq!(sanitize_server_name("My Server"), "My-Server");
    assert_eq!(sanitize_server_name("already-clean"), "already-clean");
    assert_eq!(sanitize_server_name("a b_c!d"), "a-b-c-d");
    // Leading/trailing hyphens (from replaced edge chars) are trimmed
    assert_eq!(sanitize_server_name("-edges-"), "edges");
    assert_eq!(sanitize_server_name("  spaced  "), "spaced");
    // Non-ASCII chars are replaced, not passed through
    assert_eq!(sanitize_server_name("café"), "caf");
    assert_eq!(sanitize_server_name("!!!"), "");
    assert_eq!(sanitize_server_name(""), "");
}

#[test]
fn mcp_display_name_prefixes_mapped_tools() {
    let mut map = std::collections::HashMap::new();
    map.insert("search".to_string(), "My Server!".to_string());
    assert_eq!(mcp_display_name("search", &map), "mcp__My-Server__search");
    // Unmapped (built-in) tools pass through unchanged
    assert_eq!(mcp_display_name("read", &map), "read");
}

#[test]
fn mcp_display_name_from_stored_handles_composite_and_plain_keys() {
    let mut map = std::collections::HashMap::new();
    map.insert("search".to_string(), "My Server".to_string());

    // Composite "server/tool" keys bypass the map entirely
    assert_eq!(
        mcp_display_name_from_stored("fs/read_file", &map),
        "mcp__fs__read_file"
    );
    // Server part of a composite key is sanitized too
    assert_eq!(
        mcp_display_name_from_stored("My Server/tool", &map),
        "mcp__My-Server__tool"
    );
    // Only the first '/' splits: the rest stays in the tool name
    assert_eq!(mcp_display_name_from_stored("a/b/c", &map), "mcp__a__b/c");

    // Plain keys fall back to the map lookup
    assert_eq!(
        mcp_display_name_from_stored("search", &map),
        "mcp__My-Server__search"
    );
    assert_eq!(mcp_display_name_from_stored("read", &map), "read");
}

#[test]
fn resolve_tool_display_unwraps_mcp_meta_tool_envelope() {
    let map = std::collections::HashMap::new();
    let input = r#"{"server":"My Server!","tool":"search","arguments":{"q":"hi"}}"#;
    let (actual, display, args) = resolve_tool_display("mcp_tool_use", input, &map);
    assert_eq!(actual, "My Server!/search");
    assert_eq!(display, "mcp__My-Server__search");
    assert_eq!(args, r#"{"q":"hi"}"#);
}

#[test]
fn resolve_tool_display_defaults_missing_envelope_fields() {
    let map = std::collections::HashMap::new();
    // Missing server/tool fall back to placeholders; missing arguments -> "{}"
    let (actual, display, args) = resolve_tool_display("mcp_tool_use", r#"{}"#, &map);
    assert_eq!(actual, "unknown/mcp_tool_use");
    assert_eq!(display, "mcp__unknown__mcp_tool_use");
    assert_eq!(args, "{}");

    // Non-string server field also falls back to the placeholder
    let (actual, _, args) =
        resolve_tool_display("mcp_tool_use", r#"{"server":42,"tool":"t"}"#, &map);
    assert_eq!(actual, "unknown/t");
    assert_eq!(args, "{}");
}

#[test]
fn resolve_tool_display_falls_back_on_malformed_envelope_json() {
    let mut map = std::collections::HashMap::new();
    map.insert("mcp_tool_use".to_string(), "Fallback Server".to_string());

    let (actual, display, input) = resolve_tool_display("mcp_tool_use", "{not json", &map);
    assert_eq!(actual, "mcp_tool_use");
    assert_eq!(display, "mcp__Fallback-Server__mcp_tool_use");
    assert_eq!(input, "{not json");
}

#[test]
fn resolve_tool_display_passes_non_mcp_tools_through() {
    let mut map = std::collections::HashMap::new();
    map.insert("read".to_string(), "File Server".to_string());

    // Mapped MCP-routed tool gets the mcp__ prefix
    let (actual, display, input) = resolve_tool_display("read", "{\"path\":\"/x\"}", &map);
    assert_eq!(actual, "read");
    assert_eq!(display, "mcp__File-Server__read");
    assert_eq!(input, "{\"path\":\"/x\"}");

    // Unmapped built-in tool is unchanged
    let (actual, display, input) = resolve_tool_display("bash", "ls", &map);
    assert_eq!(actual, "bash");
    assert_eq!(display, "bash");
    assert_eq!(input, "ls");
}

#[test]
fn mcp_call_server_key_reads_names_and_meta_tool_inputs() {
    assert_eq!(
        mcp_call_server_key("mcp__My-Server__search", None).as_deref(),
        Some("My-Server")
    );
    for tool in ["mcp_schema", "mcp_tool_use", "mcp_resource_read"] {
        assert_eq!(
            mcp_call_server_key(tool, Some(r#"{"server":"My Server","tool":"x"}"#)).as_deref(),
            Some("My-Server"),
            "{tool}"
        );
    }
    // Input still streaming, or no server named
    assert_eq!(
        mcp_call_server_key("mcp_tool_use", Some(r#"{"server": "My"#)),
        None
    );
    assert_eq!(mcp_call_server_key("mcp_tool_use", Some("{}")), None);
    assert_eq!(mcp_call_server_key("mcp_tool_use", None), None);
    // Built-in tools never name a server
    assert_eq!(mcp_call_server_key("bash", Some(r#"{"server":"x"}"#)), None);
}
