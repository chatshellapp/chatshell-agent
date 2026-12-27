use std::sync::Mutex;

use super::*;
use crate::conversation::TurnUsage;
use crate::store::models::{CreateConversationRequest, CreateMessageRequest};

struct Fixture {
    db: Database,
    _dir: tempfile::TempDir,
    conversation_id: String,
    reply_id: String,
}

async fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.db");
    let mut f = fixture_at(&path).await;
    f._dir = dir;
    f
}

/// A fixture on the store at `path` (its directory belongs to the caller).
async fn fixture_at(path: &std::path::Path) -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::new(path.to_str().unwrap()).await.unwrap();
    let conversation = db
        .create_conversation(CreateConversationRequest {
            id: None,
            title: "c".into(),
        })
        .await
        .unwrap();
    let user = db
        .create_message(CreateMessageRequest {
            conversation_id: Some(conversation.id.clone()),
            parent_id: None,
            sender_type: "user".into(),
            sender_id: None,
            content: "hi".into(),
            tokens: None,
        })
        .await
        .unwrap();
    let reply = db
        .create_message(CreateMessageRequest {
            conversation_id: Some(conversation.id.clone()),
            parent_id: Some(user.id),
            sender_type: "model".into(),
            sender_id: None,
            content: String::new(),
            tokens: None,
        })
        .await
        .unwrap();
    Fixture {
        db,
        _dir: dir,
        conversation_id: conversation.id,
        reply_id: reply.id,
    }
}

fn text(t: &str) -> RequestEvent {
    RequestEvent::Turn(TurnEvent::TextDelta { text: t.into() })
}

fn reasoning(t: &str) -> RequestEvent {
    RequestEvent::Turn(TurnEvent::ReasoningDelta { text: t.into() })
}

fn queued(id: &str) -> RequestEvent {
    RequestEvent::Turn(TurnEvent::ToolCallQueued {
        id: id.into(),
        call_id: Some(format!("call_{id}")),
        name: "web_search".into(),
        arguments_json: r#"{"query":"x"}"#.into(),
    })
}

fn completed(id: &str, output: &str) -> RequestEvent {
    RequestEvent::Turn(TurnEvent::ToolCallCompleted {
        id: id.into(),
        output: output.into(),
    })
}

fn result(content: &str) -> TurnResult {
    TurnResult {
        content: content.into(),
        usage: TurnUsage {
            input_tokens: 10,
            output_tokens: 5,
        },
        ..Default::default()
    }
}

async fn run(f: &Fixture, events: &[RequestEvent], result: Option<&TurnResult>) -> RecordedReply {
    let mut recorder = TurnRecorder::new(f.db.clone(), &f.reply_id);
    for event in events {
        recorder.record(event).await;
    }
    let end = match result {
        Some(result) => TurnEnd::Settled(result),
        None => TurnEnd::Failed,
    };
    recorder.finish(end).await
}

#[tokio::test]
async fn a_whitespace_only_reply_is_discarded_like_an_empty_one() {
    let f = fixture().await;

    let recorded = run(
        &f,
        &[text("  \n"), reasoning("\t "), text(" ")],
        Some(&result("   \n\t")),
    )
    .await;

    assert!(recorded.discarded);
    assert!(f.db.get_message(&f.reply_id).await.unwrap().is_none());
}

#[tokio::test]
async fn a_text_reply_saves_content_and_tokens_only() {
    let f = fixture().await;
    let before = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;

    let recorded = run(
        &f,
        &[text("Hello "), text("world")],
        Some(&result("Hello world")),
    )
    .await;

    assert!(!recorded.discarded);
    assert_eq!(recorded.tokens, Some(15));
    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.content, "Hello world");
    assert_eq!(message.tokens, Some(15));
    assert!(
        message.created_at > before.created_at,
        "restamped at the end"
    );
    let (thinking, blocks) = f.db.reply_process_text(&f.reply_id).await.unwrap();
    assert!(thinking.is_empty());
    assert!(
        blocks.is_empty(),
        "no tool calls: the content is the whole reply"
    );
}

#[tokio::test]
async fn thinking_text_and_tool_calls_share_one_order() {
    let f = fixture().await;
    let events = [
        reasoning("plan"),
        text("Let me look."),
        queued("t1"),
        RequestEvent::ToolCallRunning { id: "t1".into() },
        RequestEvent::ToolCallFinished {
            id: "t1".into(),
            duration_ms: Some(42),
        },
        completed("t1", "found it"),
        reasoning("check"),
        text("Here it is."),
    ];

    run(&f, &events, Some(&result("Let me look.Here it is."))).await;

    let (thinking, blocks) = f.db.reply_process_text(&f.reply_id).await.unwrap();
    let thinking: Vec<_> = thinking
        .iter()
        .map(|s| (s.content.as_str(), s.display_order))
        .collect();
    let blocks: Vec<_> = blocks
        .iter()
        .map(|s| (s.content.as_str(), s.display_order))
        .collect();
    assert_eq!(thinking, vec![("plan", 0), ("check", 3)]);
    assert_eq!(blocks, vec![("Let me look.", 1), ("Here it is.", 4)]);
    let calls = f.db.reply_tool_calls(&f.reply_id).await.unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].display_order, 2);
    assert_eq!(calls[0].status, "success");
    assert_eq!(calls[0].tool_output.as_deref(), Some("found it"));
    assert_eq!(calls[0].duration_ms, Some(42));
    assert_eq!(calls[0].call_id.as_deref(), Some("call_t1"));
    assert!(calls[0].completed_at.is_some());
}

#[tokio::test]
async fn provider_call_ids_get_their_own_row_ids() {
    let f = fixture().await;
    let g = fixture().await;
    let v7 = Uuid::now_v7().to_string();
    run(
        &f,
        &[queued("t1"), queued(&v7), completed("t1", "ok")],
        Some(&result("x")),
    )
    .await;
    // The same provider id in another reply is another row.
    run(&g, &[queued("t1")], Some(&result("y"))).await;

    let calls = f.db.reply_tool_calls(&f.reply_id).await.unwrap();
    assert_eq!(calls.len(), 2);
    assert_ne!(calls[0].id, "t1");
    assert_eq!(Uuid::parse_str(&calls[0].id).unwrap().get_version_num(), 7);
    assert_eq!(
        calls[0].status, "success",
        "completion finds the row by the event id"
    );
    assert_eq!(calls[1].id, v7, "a UUID v7 event id is the row id");
    assert_eq!(g.db.reply_tool_calls(&g.reply_id).await.unwrap().len(), 1);
}

#[tokio::test]
async fn steps_are_saved_while_the_turn_runs() {
    let f = fixture().await;
    let mut recorder = TurnRecorder::new(f.db.clone(), &f.reply_id);
    recorder.record(&reasoning("plan")).await;
    recorder.record(&queued("t1")).await;

    let calls = f.db.reply_tool_calls(&f.reply_id).await.unwrap();
    assert_eq!(calls[0].status, "pending");
    let (thinking, _) = f.db.reply_process_text(&f.reply_id).await.unwrap();
    assert_eq!(thinking[0].content, "plan");

    recorder
        .record(&RequestEvent::ToolCallRunning { id: "t1".into() })
        .await;
    assert_eq!(
        f.db.reply_tool_calls(&f.reply_id).await.unwrap()[0].status,
        "running"
    );

    let long = "x".repeat(SAVE_EVERY_CHARS);
    recorder.record(&text(&long)).await;
    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.content, long, "long text is saved before the end");
}

#[tokio::test]
async fn an_error_output_marks_the_call_failed() {
    let f = fixture().await;
    run(
        &f,
        &[queued("t1"), completed("t1", "Error: no network")],
        Some(&result("Sorry.")),
    )
    .await;

    let call = &f.db.reply_tool_calls(&f.reply_id).await.unwrap()[0];
    assert_eq!(call.status, "error");
    assert_eq!(call.error.as_deref(), Some("Error: no network"));
}

#[tokio::test]
async fn a_denied_call_is_recorded_failed() {
    let f = fixture().await;
    let denial = format!(
        "{}User denied this tool call",
        crate::gate::PERMISSION_DENIED_PREFIX
    );
    run(
        &f,
        &[queued("t1"), completed("t1", &denial)],
        Some(&result("Understood.")),
    )
    .await;

    let call = &f.db.reply_tool_calls(&f.reply_id).await.unwrap()[0];
    assert_eq!(call.status, "error");
    assert_eq!(call.tool_output.as_deref(), Some(denial.as_str()));
}

#[tokio::test]
async fn unfinished_calls_end_cancelled_after_a_stop_and_failed_otherwise() {
    let f = fixture().await;
    let stopped = TurnResult {
        cancelled: true,
        ..result("")
    };
    run(
        &f,
        &[
            queued("t1"),
            RequestEvent::ToolCallRunning { id: "t1".into() },
        ],
        Some(&stopped),
    )
    .await;
    assert_eq!(
        f.db.reply_tool_calls(&f.reply_id).await.unwrap()[0].status,
        "cancelled"
    );

    let g = fixture().await;
    let interrupted = TurnResult {
        interrupted: Some("overloaded".into()),
        ..result("")
    };
    run(&g, &[queued("t1")], Some(&interrupted)).await;
    assert_eq!(
        g.db.reply_tool_calls(&g.reply_id).await.unwrap()[0].status,
        "error"
    );

    // A turn that failed without a result is an error, not a stop.
    for (end, status) in [(TurnEnd::Failed, "error"), (TurnEnd::Stopped, "cancelled")] {
        let h = fixture().await;
        let mut recorder = TurnRecorder::new(h.db.clone(), &h.reply_id);
        recorder.record(&queued("t1")).await;
        recorder.finish(end).await;
        assert_eq!(
            h.db.reply_tool_calls(&h.reply_id).await.unwrap()[0].status,
            status
        );
    }
}

#[tokio::test]
async fn a_turn_with_nothing_discards_the_placeholder() {
    let f = fixture().await;
    let changes = Arc::new(Mutex::new(Vec::new()));
    let seen = changes.clone();
    let recorder = TurnRecorder::new(f.db.clone(), &f.reply_id).on_change(Arc::new(
        move |conversation: &str| seen.lock().unwrap().push(conversation.to_string()),
    ));

    let recorded = recorder.finish(TurnEnd::Failed).await;

    assert!(recorded.discarded);
    assert!(f.db.get_message(&f.reply_id).await.unwrap().is_none());
    assert_eq!(*changes.lock().unwrap(), vec![f.conversation_id.clone()]);
}

#[tokio::test]
async fn a_cancelled_turn_keeps_what_it_streamed() {
    let f = fixture().await;
    let stopped = TurnResult {
        cancelled: true,
        ..Default::default()
    };

    let recorded = run(&f, &[text("partial")], Some(&stopped)).await;

    assert!(!recorded.discarded);
    assert_eq!(recorded.tokens, None);
    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.content, "partial");
}

#[tokio::test]
async fn think_tags_in_blocks_become_thinking_at_the_blocks_place() {
    let f = fixture().await;
    run(
        &f,
        &[
            text("<think>hmm</think>Searching."),
            queued("t1"),
            completed("t1", "ok"),
            text("Done."),
        ],
        Some(&result("Searching.Done.")),
    )
    .await;

    let (thinking, blocks) = f.db.reply_process_text(&f.reply_id).await.unwrap();
    assert_eq!(
        thinking
            .iter()
            .map(|s| (s.content.as_str(), s.display_order))
            .collect::<Vec<_>>(),
        vec![("hmm", 0)]
    );
    assert_eq!(
        blocks
            .iter()
            .map(|s| (s.content.as_str(), s.display_order))
            .collect::<Vec<_>>(),
        vec![("Searching.", 0), ("Done.", 2)]
    );
}

#[tokio::test]
async fn reasoning_that_came_only_with_the_result_is_one_segment() {
    let f = fixture().await;
    let with_reasoning = TurnResult {
        reasoning: Some("all at once".into()),
        ..result("answer")
    };

    run(&f, &[text("answer")], Some(&with_reasoning)).await;

    let (thinking, _) = f.db.reply_process_text(&f.reply_id).await.unwrap();
    assert_eq!(thinking.len(), 1);
    assert_eq!(thinking[0].content, "all at once");
    assert_eq!(thinking[0].display_order, 0);
}

#[tokio::test]
async fn images_are_returned_once_each() {
    let f = fixture().await;
    let image = |url: &str| {
        RequestEvent::Turn(TurnEvent::Image {
            data_url: url.into(),
        })
    };
    let recorded = run(
        &f,
        &[
            image("data:image/png;base64,AAAA"),
            image("data:image/png;base64,AAAA"),
        ],
        Some(&result("")),
    )
    .await;

    assert!(!recorded.discarded, "an image alone is a reply");
    assert_eq!(
        recorded.images,
        vec!["data:image/png;base64,AAAA".to_string()]
    );
}

#[test]
fn duplicate_images_match_exact_and_near_size_copies() {
    let a = "x".repeat(1000);
    assert!(is_duplicate_image(
        std::slice::from_ref(&a),
        &"x".repeat(995)
    ));
    assert!(!is_duplicate_image(
        std::slice::from_ref(&a),
        &"x".repeat(980)
    ));
    assert!(!is_duplicate_image(&[], "img"));
    assert!(!is_duplicate_image(&[String::new()], "img"));
}

#[test]
fn every_row_id_is_a_uuid_v7() {
    for provider_id in [
        "call_8f2a9c1d7b",
        "toolu_01A09q90qw90lq917835lq9",
        "fc_68af3e2b",
        "D681PevKs",
        "call_0",
        "0",
    ] {
        let row_id = row_id_for(provider_id);
        assert_eq!(
            Uuid::parse_str(&row_id).unwrap().get_version_num(),
            7,
            "{provider_id}"
        );
    }
    // An id that already is a row id keeps it.
    let row_id = Uuid::now_v7().to_string();
    assert_eq!(row_id_for(&row_id), row_id);
}

#[test]
fn the_provider_id_travels_as_the_call_id() {
    let ids = RowIds::default();
    let event = ids.map_event(RequestEvent::Turn(TurnEvent::ToolCallQueued {
        id: "toolu_01A09q90qw90lq917835lq9".into(),
        call_id: None,
        name: "read".into(),
        arguments_json: "{}".into(),
    }));
    let RequestEvent::Turn(TurnEvent::ToolCallQueued { id, call_id, .. }) = event else {
        panic!("a queued call");
    };
    assert_eq!(Uuid::parse_str(&id).unwrap().get_version_num(), 7);
    assert_eq!(call_id.as_deref(), Some("toolu_01A09q90qw90lq917835lq9"));
    // A Responses call keeps its own correlator.
    let event = ids.map_event(RequestEvent::Turn(TurnEvent::ToolCallQueued {
        id: "fc_68af3e2b".into(),
        call_id: Some("call_8f2a9c1d7b".into()),
        name: "read".into(),
        arguments_json: "{}".into(),
    }));
    let RequestEvent::Turn(TurnEvent::ToolCallQueued { call_id, .. }) = event else {
        panic!("a queued call");
    };
    assert_eq!(call_id.as_deref(), Some("call_8f2a9c1d7b"));
}

#[tokio::test]
async fn a_repeated_provider_id_never_takes_another_replys_row() {
    let f = fixture().await;
    let other =
        f.db.create_message(CreateMessageRequest {
            conversation_id: Some(f.conversation_id.clone()),
            parent_id: Some(f.reply_id.clone()),
            sender_type: "model".into(),
            sender_id: None,
            content: String::new(),
            tokens: None,
        })
        .await
        .unwrap();
    let row = ReplyToolCall {
        id: "call_8f2a9c1d7b".into(),
        call_id: None,
        tool_name: "web_search".into(),
        tool_input: None,
        tool_output: None,
        status: "success".into(),
        error: None,
        duration_ms: None,
        display_order: 0,
        completed_at: None,
    };
    f.db.put_reply_tool_call(&f.reply_id, &row).await.unwrap();
    f.db.put_reply_tool_call(
        &other.id,
        &ReplyToolCall {
            status: "pending".into(),
            ..row.clone()
        },
    )
    .await
    .unwrap();

    assert_eq!(
        f.db.reply_tool_calls(&f.reply_id).await.unwrap()[0].status,
        "success"
    );
    assert!(f.db.reply_tool_calls(&other.id).await.unwrap().is_empty());
}

async fn new_reply(f: &Fixture) -> NewReply {
    let user =
        f.db.get_message(&f.reply_id)
            .await
            .unwrap()
            .unwrap()
            .parent_id
            .unwrap();
    NewReply {
        id: Uuid::now_v7().to_string(),
        conversation_id: f.conversation_id.clone(),
        parent_id: user,
        sender_type: "model".into(),
        sender_id: Some("m1".into()),
    }
}

#[tokio::test]
async fn a_new_reply_is_written_on_the_first_output() {
    let f = fixture().await;
    let reply = new_reply(&f).await;
    let mut recorder = TurnRecorder::new_reply(f.db.clone(), reply.clone());

    recorder
        .record(&RequestEvent::ToolCallRunning { id: "x".into() })
        .await;
    assert!(
        f.db.get_message(&reply.id).await.unwrap().is_none(),
        "no output yet"
    );

    recorder.record(&text("Hi")).await;
    let row = f.db.get_message(&reply.id).await.unwrap().unwrap();
    assert_eq!(row.parent_id.as_deref(), Some(reply.parent_id.as_str()));
    assert_eq!(row.sender_id.as_deref(), Some("m1"));

    let recorded = recorder.finish(TurnEnd::Settled(&result("Hi"))).await;
    assert!(!recorded.discarded);
    assert_eq!(
        f.db.get_message(&reply.id).await.unwrap().unwrap().content,
        "Hi"
    );
}

#[tokio::test]
async fn a_new_reply_without_output_leaves_no_row_at_all() {
    let f = fixture().await;
    let reply = new_reply(&f).await;

    let recorded = TurnRecorder::new_reply(f.db.clone(), reply.clone())
        .finish(TurnEnd::Failed)
        .await;

    assert!(recorded.discarded);
    let rows: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM messages WHERE id = ?")
        .bind(&reply.id)
        .fetch_one(f.db.pool())
        .await
        .unwrap();
    assert_eq!(rows, 0, "not even a tombstone");
}

#[tokio::test]
async fn a_new_reply_whose_output_came_only_with_the_result_is_written() {
    let f = fixture().await;
    let reply = new_reply(&f).await;

    TurnRecorder::new_reply(f.db.clone(), reply.clone())
        .finish(TurnEnd::Settled(&result("all at once")))
        .await;

    assert_eq!(
        f.db.get_message(&reply.id).await.unwrap().unwrap().content,
        "all at once"
    );
}

/// Make inserting `id` into `messages` fail until [`unblock_insert`].
async fn block_insert(f: &Fixture, id: &str) {
    sqlx::query(&format!(
        "CREATE TRIGGER block_reply BEFORE INSERT ON messages WHEN NEW.id = '{id}' \
         BEGIN SELECT RAISE(ABORT, 'insert blocked'); END"
    ))
    .execute(f.db.pool())
    .await
    .unwrap();
}

async fn unblock_insert(f: &Fixture) {
    sqlx::query("DROP TRIGGER block_reply")
        .execute(f.db.pool())
        .await
        .unwrap();
}

#[tokio::test]
async fn a_reply_row_that_failed_to_write_is_retried_on_the_next_output() {
    let f = fixture().await;
    let reply = new_reply(&f).await;
    let mut recorder = TurnRecorder::new_reply(f.db.clone(), reply.clone());

    block_insert(&f, &reply.id).await;
    recorder.record(&text("Hel")).await;
    recorder.record(&queued("t1")).await;
    assert!(f.db.get_message(&reply.id).await.unwrap().is_none());

    unblock_insert(&f).await;
    recorder.record(&text("lo")).await;
    assert!(f.db.get_message(&reply.id).await.unwrap().is_some());

    recorder.record(&completed("t1", "done")).await;
    let recorded = recorder.finish(TurnEnd::Settled(&result("Hello"))).await;
    assert!(!recorded.discarded);
    assert_eq!(recorded.error, None);
    assert_eq!(
        f.db.get_message(&reply.id).await.unwrap().unwrap().content,
        "Hello"
    );
    let calls = f.db.reply_tool_calls(&reply.id).await.unwrap();
    assert_eq!(calls.len(), 1, "the call queued before the row existed");
    assert_eq!(calls[0].status, "success");
}

#[tokio::test]
async fn a_reply_row_that_never_writes_is_reported_not_saved() {
    let f = fixture().await;
    let reply = new_reply(&f).await;
    let mut recorder = TurnRecorder::new_reply(f.db.clone(), reply.clone());

    block_insert(&f, &reply.id).await;
    recorder.record(&text("Hello")).await;
    let recorded = recorder.finish(TurnEnd::Settled(&result("Hello"))).await;

    assert!(!recorded.discarded);
    let error = recorded.error.expect("the lost reply is reported");
    assert!(error.contains("insert blocked"), "{error}");
    assert!(f.db.get_message(&reply.id).await.unwrap().is_none());
}

#[tokio::test]
async fn a_reply_row_that_fails_until_the_end_is_written_by_the_final_attempts() {
    let f = fixture().await;
    let reply = new_reply(&f).await;
    let mut recorder = TurnRecorder::new_reply(f.db.clone(), reply.clone());

    block_insert(&f, &reply.id).await;
    recorder.record(&text("Hello")).await;
    let db = f.db.clone();
    let unblock = tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        sqlx::query("DROP TRIGGER block_reply")
            .execute(db.pool())
            .await
            .unwrap();
    });
    let recorded = recorder.finish(TurnEnd::Settled(&result("Hello"))).await;
    unblock.await.unwrap();

    assert_eq!(recorded.error, None);
    assert_eq!(
        f.db.get_message(&reply.id).await.unwrap().unwrap().content,
        "Hello"
    );
}

async fn outcome_of(f: &Fixture) -> Option<String> {
    f.db.get_message(&f.reply_id)
        .await
        .unwrap()
        .unwrap()
        .outcome
}

#[tokio::test]
async fn a_reply_that_did_not_complete_records_how_it_ended() {
    let cases: [(TurnResult, Option<&str>); 4] = [
        (result("done"), None),
        (
            TurnResult {
                interrupted: Some("connection reset".into()),
                ..result("half")
            },
            Some("interrupted"),
        ),
        (
            TurnResult {
                output_limited: true,
                ..result("long")
            },
            Some("output_limited"),
        ),
        (
            TurnResult {
                cancelled: true,
                ..result("stop")
            },
            Some("stopped"),
        ),
    ];
    for (settled, expected) in cases {
        let f = fixture().await;
        run(&f, &[text(&settled.content)], Some(&settled)).await;
        assert_eq!(outcome_of(&f).await.as_deref(), expected, "{settled:?}");
    }

    // A failure after output is an interruption.
    let f = fixture().await;
    run(&f, &[text("partial")], None).await;
    assert_eq!(outcome_of(&f).await.as_deref(), Some("interrupted"));
}

#[tokio::test]
async fn a_stop_the_host_made_is_saved_as_an_interruption() {
    let f = fixture().await;
    let mut recorder = TurnRecorder::new(f.db.clone(), &f.reply_id);
    recorder.record(&text("partial")).await;
    recorder.mark_system_stop();
    recorder.finish(TurnEnd::Stopped).await;
    assert_eq!(outcome_of(&f).await.as_deref(), Some("interrupted"));
}

/// A reply cut off after a finished tool call and some text.
async fn cut_off_reply(f: &Fixture) {
    let interrupted = TurnResult {
        interrupted: Some("connection reset".into()),
        ..result("Searching. Found the ")
    };
    run(
        f,
        &[
            text("Searching. "),
            queued("t1"),
            completed("t1", "results"),
            text("Found the "),
        ],
        Some(&interrupted),
    )
    .await;
}

#[tokio::test]
async fn a_continuation_appends_after_what_the_reply_held() {
    let f = fixture().await;
    cut_off_reply(&f).await;
    let (_, blocks_before) = f.db.reply_process_text(&f.reply_id).await.unwrap();
    let last_order = blocks_before.iter().map(|b| b.display_order).max().unwrap();

    let mut recorder = TurnRecorder::continuing(f.db.clone(), &f.reply_id)
        .await
        .unwrap();
    for event in [
        text("answer. "),
        queued("t2"),
        completed("t2", "more"),
        text("Done."),
    ] {
        recorder.record(&event).await;
    }
    let recorded = recorder
        .finish(TurnEnd::Settled(&result("answer. Done.")))
        .await;

    assert!(!recorded.discarded);
    assert_eq!(recorded.tokens, Some(30), "both turns' tokens");
    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.content, "Searching. Found the answer. Done.");
    assert_eq!(message.outcome, None, "the continuation completed it");

    let calls = f.db.reply_tool_calls(&f.reply_id).await.unwrap();
    assert_eq!(calls.len(), 2, "the first call is kept");
    assert_eq!(calls[0].tool_output.as_deref(), Some("results"));
    assert!(calls[1].display_order > last_order, "new steps go after");
    let (_, blocks) = f.db.reply_process_text(&f.reply_id).await.unwrap();
    let texts: Vec<&str> = blocks.iter().map(|b| b.content.as_str()).collect();
    assert_eq!(texts, ["Searching.", "Found the", "answer.", "Done."]);
    let mut orders: Vec<i32> = blocks.iter().map(|b| b.display_order).collect();
    orders.extend(calls.iter().map(|c| c.display_order));
    let count = orders.len();
    orders.sort();
    orders.dedup();
    assert_eq!(orders.len(), count, "one order sequence, no collisions");
}

#[tokio::test]
async fn a_text_reply_continued_with_a_tool_keeps_its_text_first() {
    let f = fixture().await;
    let limited = TurnResult {
        output_limited: true,
        ..result("Part one")
    };
    run(&f, &[text("Part one")], Some(&limited)).await;
    assert_eq!(outcome_of(&f).await.as_deref(), Some("output_limited"));

    let mut recorder = TurnRecorder::continuing(f.db.clone(), &f.reply_id)
        .await
        .unwrap();
    for event in [queued("t1"), completed("t1", "r"), text(" and two")] {
        recorder.record(&event).await;
    }
    recorder.finish(TurnEnd::Settled(&result(" and two"))).await;

    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.content, "Part one and two");
    let (_, blocks) = f.db.reply_process_text(&f.reply_id).await.unwrap();
    let calls = f.db.reply_tool_calls(&f.reply_id).await.unwrap();
    assert_eq!(blocks[0].content, "Part one");
    assert!(blocks[0].display_order < calls[0].display_order);
    assert_eq!(blocks.last().unwrap().content.trim(), "and two");
}

#[tokio::test]
async fn a_continuation_that_adds_nothing_keeps_the_reply_cut_off() {
    let f = fixture().await;
    cut_off_reply(&f).await;

    let recorder = TurnRecorder::continuing(f.db.clone(), &f.reply_id)
        .await
        .unwrap();
    let recorded = recorder.finish(TurnEnd::Failed).await;

    assert!(!recorded.discarded);
    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.content, "Searching. Found the ");
    assert_eq!(message.outcome.as_deref(), Some("interrupted"));
    assert_eq!(f.db.reply_tool_calls(&f.reply_id).await.unwrap().len(), 1);
}

#[tokio::test]
async fn a_continuation_joins_the_text_the_reply_ends_with() {
    let f = fixture().await;
    cut_off_reply(&f).await;
    let recorder = TurnRecorder::continuing(f.db.clone(), &f.reply_id)
        .await
        .unwrap();
    let mut seam = recorder
        .continuation_seam()
        .expect("the reply ends on text");
    // The seam is after "Searching. Found the ": a repeat of the words
    // after the tool call goes, the ellipsis too.
    assert_eq!(seam.push("...Searching. Found the answer."), "answer.");
}

#[tokio::test]
async fn a_continuation_saves_its_joined_text_not_the_results() {
    let f = fixture().await;
    run(&f, &[text("Dawn was not")], Some(&result("Dawn was not"))).await;

    // The session streams the seam's fixed text; the result still holds
    // the model's own.
    let mut recorder = TurnRecorder::continuing(f.db.clone(), &f.reply_id)
        .await
        .unwrap();
    recorder.record(&text(" the moment.")).await;
    recorder
        .finish(TurnEnd::Settled(&result("the moment.")))
        .await;
    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.content, "Dawn was not the moment.");

    // Text that came only with the result is joined the same way.
    let f = fixture().await;
    run(&f, &[text("Dawn was not")], Some(&result("Dawn was not"))).await;
    let recorder = TurnRecorder::continuing(f.db.clone(), &f.reply_id)
        .await
        .unwrap();
    recorder
        .finish(TurnEnd::Settled(&result("...the moment.")))
        .await;
    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.content, "Dawn was not the moment.");
}

#[tokio::test]
async fn a_reply_ending_on_a_tool_call_has_no_seam() {
    let f = fixture().await;
    run(&f, &[text("Looking. "), queued("t1")], None).await;
    let recorder = TurnRecorder::continuing(f.db.clone(), &f.reply_id)
        .await
        .unwrap();
    assert!(recorder.continuation_seam().is_none());

    let new = TurnRecorder::new(f.db.clone(), "unsaved");
    assert!(
        new.continuation_seam().is_none(),
        "a new reply joins nothing"
    );
}

#[tokio::test]
async fn text_is_saved_after_a_pause_however_little_it_grew() {
    let f = fixture().await;
    let mut recorder = TurnRecorder::new(f.db.clone(), &f.reply_id);
    recorder.record(&text("Hi")).await;
    tokio::time::sleep(SAVE_EVERY).await;
    recorder.record(&text(" there")).await;
    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.content, "Hi there");
}

#[tokio::test]
async fn only_a_reply_can_be_continued() {
    let f = fixture().await;
    let reply = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    let user_id = reply.parent_id.unwrap();
    assert!(
        TurnRecorder::continuing(f.db.clone(), &user_id)
            .await
            .is_err()
    );
    assert!(
        TurnRecorder::continuing(f.db.clone(), "missing")
            .await
            .is_err()
    );
}

async fn live_count(db: &Database) -> i64 {
    let (count,): (i64,) = sqlx::query_as("SELECT COUNT(*) FROM live_replies")
        .fetch_one(db.local_pool())
        .await
        .unwrap();
    count
}

#[tokio::test]
async fn a_reply_is_running_while_its_turn_writes_it() {
    let f = fixture().await;
    let mut recorder = TurnRecorder::new(f.db.clone(), &f.reply_id);
    recorder.record(&text("partial")).await;
    assert_eq!(outcome_of(&f).await.as_deref(), Some("running"));
    assert_eq!(live_count(&f.db).await, 1);

    recorder.finish(TurnEnd::Settled(&result("partial"))).await;
    assert_eq!(outcome_of(&f).await, None);
    assert_eq!(live_count(&f.db).await, 0);
}

#[tokio::test]
async fn a_turn_killed_mid_reply_is_interrupted_at_the_next_launch() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.db");
    let f = fixture_at(&path).await;
    let mut recorder = TurnRecorder::new(f.db.clone(), &f.reply_id);
    recorder.record(&text("Half of the ")).await;
    recorder
        .record(&text(&"answer ".repeat(SAVE_EVERY_CHARS)))
        .await;
    // The process dies here: `finish` never runs.
    drop(recorder);
    let reply_id = f.reply_id.clone();
    drop(f);

    let db = Database::new(path.to_str().unwrap()).await.unwrap();
    let message = db.get_message(&reply_id).await.unwrap().unwrap();
    assert_eq!(message.outcome.as_deref(), Some("interrupted"));
    assert!(message.content.starts_with("Half of the "), "{message:?}");
    assert_eq!(live_count(&db).await, 0);
}

#[tokio::test]
async fn a_continuation_killed_before_any_output_stays_interrupted() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("t.db");
    let f = fixture_at(&path).await;
    cut_off_reply(&f).await;
    let recorder = TurnRecorder::continuing(f.db.clone(), &f.reply_id)
        .await
        .unwrap();
    drop(recorder);
    let reply_id = f.reply_id.clone();
    drop(f);

    let db = Database::new(path.to_str().unwrap()).await.unwrap();
    let message = db.get_message(&reply_id).await.unwrap().unwrap();
    assert_eq!(message.outcome.as_deref(), Some("interrupted"));
}

#[tokio::test]
async fn a_reply_records_how_long_its_run_ran() {
    let f = fixture().await;
    let mut recorder = TurnRecorder::new(f.db.clone(), &f.reply_id);
    recorder.record(&text("Hello")).await;
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    recorder.record(&text(" there.")).await;
    recorder
        .finish(TurnEnd::Settled(&result("Hello there.")))
        .await;

    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    let duration = message.duration_ms.expect("the run's time is saved");
    assert!(
        (40..5_000).contains(&duration),
        "timed from the first event: {duration}"
    );
}

#[tokio::test]
async fn a_continuation_adds_its_run_to_the_reply_duration() {
    let f = fixture().await;
    cut_off_reply(&f).await;
    // The first run's time, as it was saved.
    f.db.set_message_duration(&f.reply_id, 40_000)
        .await
        .unwrap();

    let mut recorder = TurnRecorder::continuing(f.db.clone(), &f.reply_id)
        .await
        .unwrap();
    recorder.record(&text("answer.")).await;
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;
    recorder.record(&text(" Done.")).await;
    recorder
        .finish(TurnEnd::Settled(&result("answer. Done.")))
        .await;

    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    let duration = message.duration_ms.unwrap();
    assert!(
        (40_040..45_000).contains(&duration),
        "carries on from the first run, not from zero: {duration}"
    );
}

#[tokio::test]
async fn a_continuation_that_adds_nothing_keeps_the_duration() {
    let f = fixture().await;
    cut_off_reply(&f).await;
    f.db.set_message_duration(&f.reply_id, 40_000)
        .await
        .unwrap();

    let recorder = TurnRecorder::continuing(f.db.clone(), &f.reply_id)
        .await
        .unwrap();
    recorder.finish(TurnEnd::Failed).await;

    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.duration_ms, Some(40_000));
}

#[tokio::test]
async fn generation_speed_is_saved_and_a_continuation_adds_to_it() {
    use crate::conversation::speed::GenerationSpeed;
    let f = fixture().await;
    let first = TurnResult {
        output_limited: true,
        speed: Some(GenerationSpeed {
            output_tokens: 100,
            generation_ms: 1000,
            first_token_ms: Some(250),
            estimated: false,
        }),
        ..result("Part one")
    };
    run(&f, &[text("Part one")], Some(&first)).await;
    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.generation, first.speed);

    let mut recorder = TurnRecorder::continuing(f.db.clone(), &f.reply_id)
        .await
        .unwrap();
    recorder.record(&text(" and two")).await;
    let next = TurnResult {
        speed: Some(GenerationSpeed {
            output_tokens: 50,
            generation_ms: 1000,
            first_token_ms: Some(800),
            estimated: true,
        }),
        ..result(" and two")
    };
    recorder.finish(TurnEnd::Settled(&next)).await;

    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(
        message.generation,
        Some(GenerationSpeed {
            output_tokens: 150,
            generation_ms: 2000,
            first_token_ms: Some(250),
            estimated: true,
        })
    );
}

#[tokio::test]
async fn a_reply_with_nothing_timed_saves_no_speed() {
    let f = fixture().await;
    run(&f, &[text("Hi")], Some(&result("Hi"))).await;
    let message = f.db.get_message(&f.reply_id).await.unwrap().unwrap();
    assert_eq!(message.generation, None);
}
