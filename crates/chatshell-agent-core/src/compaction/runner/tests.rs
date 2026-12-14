use std::sync::Mutex as StdMutex;

use super::*;
use crate::snapcompact::build_archive;
use crate::store::models::{CreateConversationRequest, CreateMessageRequest};

fn row(method: &str, archive_json: Option<String>, summary: &str) -> Compaction {
    Compaction {
        id: format!("row-{method}"),
        conversation_id: "conv".to_string(),
        summary: summary.to_string(),
        first_kept_message_id: "keep".to_string(),
        tokens_before: 90_000,
        method: method.to_string(),
        archive_json,
        created_at: "2026-10-14T00:00:00Z".to_string(),
    }
}

fn fixture_transcript(pages: usize) -> String {
    (0..pages)
        .map(|page| {
            (0..40)
                .map(|line| format!("page {page} line {line} of archived transcript"))
                .collect::<Vec<_>>()
                .join("\n")
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn parse_archive_round_trips_archive_fields() {
    let archive =
        build_archive(&fixture_transcript(24), "custom_anthropic").expect("archive builds");
    let json = serde_json::to_string(&archive).expect("serializes");
    let parsed = parse_archive(&json).expect("parses");
    assert_eq!(parsed.shape, archive.shape);
    assert_eq!(parsed.head_text, archive.head_text);
    assert_eq!(parsed.tail_text, archive.tail_text);
    assert_eq!(parsed.chars_dropped, archive.chars_dropped);
    assert_eq!(parsed.frames.len(), archive.frames.len());
    for (got, want) in parsed.frames.iter().zip(archive.frames.iter()) {
        assert_eq!(got.width, want.width);
        assert_eq!(got.height, want.height);
        assert_eq!(got.png_base64, want.png_base64);
    }
}

#[test]
fn shell_row_re_renders_frames_for_projection() {
    let archive = build_archive(&fixture_transcript(6), "custom_anthropic").unwrap();
    let shell_json = serde_json::to_string(&archive.persisted_shell()).unwrap();
    let shell = row("snapcompact", Some(shell_json), "archived");

    let resolved = archive_for_projection(&shell).expect("resolves");
    assert_eq!(resolved.frames.len(), archive.frames.len());
    for (got, want) in resolved.frames.iter().zip(archive.frames.iter()) {
        assert_eq!(got.png_base64, want.png_base64);
    }

    // Legacy rows with inline frames skip the re-render entirely.
    let legacy_json = serde_json::to_string(&archive).unwrap();
    let legacy = row("snapcompact", Some(legacy_json), "archived");
    assert_eq!(
        archive_for_projection(&legacy).unwrap().frames.len(),
        archive.frames.len()
    );
}

#[test]
fn prior_projection_tokens_counts_frames_and_edges() {
    let archive = build_archive(&fixture_transcript(6), "custom_anthropic").unwrap();
    let shell_json = serde_json::to_string(&archive.persisted_shell()).unwrap();
    let shell = row("snapcompact", Some(shell_json), "tiny");

    let tokens = prior_projection_tokens(&shell, "custom_anthropic");
    let expected = snapcompact::archive_token_estimate(
        &archive,
        snapcompact::billing_family("custom_anthropic"),
    ) + estimate_tokens(&archive.head_text)
        + estimate_tokens(&archive.tail_text);
    assert_eq!(tokens, expected);
    assert!(tokens > estimate_tokens("tiny") * 10);

    // Soft rows still count their summary text.
    let soft = row("soft", None, "a summary of the migration");
    assert_eq!(
        prior_projection_tokens(&soft, "custom_anthropic"),
        estimate_tokens("a summary of the migration")
    );
}

#[test]
fn merged_transcript_source_chains_the_prior_archive() {
    let prior_archive = build_archive(&fixture_transcript(6), "custom_anthropic").unwrap();
    let shell_json = serde_json::to_string(&prior_archive.persisted_shell()).unwrap();
    let snapcompact_prior = row("snapcompact", Some(shell_json), "line");

    let merged = merged_transcript_source(Some(&snapcompact_prior), "NEW REGION");
    assert!(merged.starts_with(&prior_archive.source_text));
    assert!(merged.ends_with("NEW REGION"));

    // Soft prior: the summary ages in instead.
    let soft_prior = row("soft", None, "SOFT SUMMARY");
    let merged = merged_transcript_source(Some(&soft_prior), "NEW REGION");
    assert_eq!(merged, "SOFT SUMMARY\n\nNEW REGION");

    // No prior: passthrough.
    assert_eq!(merged_transcript_source(None, "NEW REGION"), "NEW REGION");
}

/// A conversation of `turns` user/reply pairs, each side about
/// `tokens_per_message` tokens.
async fn conversation(
    turns: usize,
    tokens_per_message: usize,
) -> (Database, tempfile::TempDir, String) {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::new(dir.path().join("t.db").to_str().unwrap())
        .await
        .unwrap();
    let conversation = db
        .create_conversation(CreateConversationRequest {
            id: None,
            title: "c".into(),
        })
        .await
        .unwrap();
    let body = "lorem ipsum dolor sit amet ".repeat(tokens_per_message * 4 / 27 + 1);
    for turn in 0..turns {
        for sender in ["user", "model"] {
            db.create_message(CreateMessageRequest {
                conversation_id: Some(conversation.id.clone()),
                parent_id: None,
                sender_type: sender.into(),
                sender_id: None,
                content: format!("{sender} {turn}: {body}"),
                tokens: None,
            })
            .await
            .unwrap();
        }
    }
    (db, dir, conversation.id)
}

fn model(vision: bool) -> CompactionModel {
    CompactionModel {
        provider_type: "custom_anthropic".into(),
        context_window: Some(40_000),
        supports_vision: vision,
    }
}

/// A summarizer that answers `summary` and records the prompts it got.
fn summarizer(summary: &'static str, seen: Arc<StdMutex<Vec<(String, String)>>>) -> Summarizer {
    Box::new(move |system, user| {
        seen.lock().unwrap().push((system, user));
        Box::pin(async move { Ok(summary.to_string()) })
    })
}

#[tokio::test]
async fn a_short_conversation_needs_nothing() {
    let (db, _dir, conversation) = conversation(2, 500).await;
    let seen = Arc::new(StdMutex::new(Vec::new()));

    let outcome = compact_if_needed(
        &db,
        &conversation,
        &model(false),
        summarizer("x", seen.clone()),
    )
    .await
    .unwrap();

    assert_eq!(outcome, CompactionOutcome::NotNeeded);
    assert!(seen.lock().unwrap().is_empty());
    assert!(
        db.latest_active_compaction(&conversation)
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn a_long_conversation_records_a_soft_summary_before_the_kept_turns() {
    let (db, _dir, conversation) = conversation(8, 3_000).await;
    let seen = Arc::new(StdMutex::new(Vec::new()));

    let outcome = compact_if_needed(
        &db,
        &conversation,
        &model(false),
        summarizer("  the handoff  ", seen.clone()),
    )
    .await
    .unwrap();

    assert_eq!(outcome, CompactionOutcome::Soft);
    let row = db
        .latest_active_compaction(&conversation)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(row.method, METHOD_SOFT);
    assert_eq!(row.summary, "the handoff");
    // The boundary is a user message after the first turn; the oldest turn
    // went to the summarizer.
    let messages = db
        .list_messages_by_conversation(&conversation, None, None)
        .await
        .unwrap();
    let kept = messages
        .iter()
        .position(|m| m.id == row.first_kept_message_id)
        .unwrap();
    assert!(kept > 0);
    assert_eq!(messages[kept].sender_type, "user");
    let prompts = seen.lock().unwrap();
    assert_eq!(prompts[0].0, super::super::SUMMARIZATION_SYSTEM_PROMPT);
    assert!(prompts[0].1.contains("user 0:"));
}

#[tokio::test]
async fn a_vision_model_gets_a_snapcompact_archive() {
    let (db, _dir, conversation) = conversation(8, 3_000).await;
    let seen = Arc::new(StdMutex::new(Vec::new()));

    let outcome = compact_if_needed(
        &db,
        &conversation,
        &model(true),
        summarizer("x", seen.clone()),
    )
    .await
    .unwrap();

    assert_eq!(outcome, CompactionOutcome::Snapcompact);
    assert!(seen.lock().unwrap().is_empty(), "no summary call");
    let row = db
        .latest_active_compaction(&conversation)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(row.method, METHOD_SNAPCOMPACT);
    let archive = archive_for_projection(&row).expect("the archive re-renders");
    assert!(!archive.frames.is_empty());
}

#[tokio::test]
async fn an_empty_summary_records_nothing() {
    let (db, _dir, conversation) = conversation(8, 3_000).await;
    let seen = Arc::new(StdMutex::new(Vec::new()));

    let outcome = compact_if_needed(&db, &conversation, &model(false), summarizer("   ", seen))
        .await
        .unwrap();

    assert_eq!(outcome, CompactionOutcome::NotNeeded);
    assert!(
        db.latest_active_compaction(&conversation)
            .await
            .unwrap()
            .is_none()
    );
}

#[tokio::test]
async fn a_failed_summary_call_is_an_error_and_records_nothing() {
    let (db, _dir, conversation) = conversation(8, 3_000).await;
    let summarize = model_summarizer(
        crate::types::ProviderConfig {
            kind: crate::types::ProviderKind::OpenRouter,
            api_key: None,
            base_url: None,
            api_style: None,
        },
        "m".into(),
    );

    let outcome = compact_if_needed(&db, &conversation, &model(false), summarize).await;

    assert!(outcome.is_err());
    assert!(
        db.latest_active_compaction(&conversation)
            .await
            .unwrap()
            .is_none()
    );
}
