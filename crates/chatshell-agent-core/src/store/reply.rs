//! Writes for a reply in flight: the turn recorder
//! ([`crate::conversation::recorder`]) saves a reply's tool calls and its
//! ordered process text while the turn runs, under ids it chose when each
//! step started.
//!
//! Every write is guarded by the reply being live: a conversation deleted
//! under a running turn must not grow live child rows under its tombstoned
//! messages (they would ride every sync snapshot).

use anyhow::Result;
use chrono::Utc;

use super::Database;

/// One ordered text segment of a reply's process: a thinking block or the
/// text the model wrote between tool calls. `display_order` shares one
/// sequence with `tool_calls.display_order`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProcessSegment {
    pub id: String,
    pub content: String,
    pub display_order: i32,
}

/// A tool call row as the recorder knows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplyToolCall {
    pub id: String,
    pub call_id: Option<String>,
    pub tool_name: String,
    pub tool_input: Option<String>,
    pub tool_output: Option<String>,
    /// `pending` | `running` | `success` | `error` | `cancelled`
    pub status: String,
    pub error: Option<String>,
    pub duration_ms: Option<i64>,
    pub display_order: i32,
    pub completed_at: Option<String>,
}

const LIVE_MESSAGE: &str = "EXISTS (SELECT 1 FROM messages WHERE id = ? AND deleted_at IS NULL)";

impl Database {
    /// Insert or update one tool call of `message_id`. The row keeps its
    /// creation time across updates.
    pub async fn put_reply_tool_call(&self, message_id: &str, call: &ReplyToolCall) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        sqlx::query(&format!(
            "INSERT INTO tool_calls (id, call_id, message_id, tool_name, tool_input, tool_output, \
                 status, error, duration_ms, display_order, created_at, completed_at, updated_at) \
             SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ? WHERE {LIVE_MESSAGE} \
             ON CONFLICT(id) DO UPDATE SET \
                 call_id = excluded.call_id, tool_name = excluded.tool_name, \
                 tool_input = excluded.tool_input, tool_output = excluded.tool_output, \
                 status = excluded.status, error = excluded.error, \
                 duration_ms = excluded.duration_ms, display_order = excluded.display_order, \
                 completed_at = excluded.completed_at, updated_at = excluded.updated_at, \
                 deleted_at = NULL \
             WHERE tool_calls.message_id = excluded.message_id"
        ))
        .bind(&call.id)
        .bind(&call.call_id)
        .bind(message_id)
        .bind(&call.tool_name)
        .bind(&call.tool_input)
        .bind(&call.tool_output)
        .bind(&call.status)
        .bind(&call.error)
        .bind(call.duration_ms)
        .bind(call.display_order)
        .bind(&now)
        .bind(&call.completed_at)
        .bind(&now)
        .bind(message_id)
        .execute(self.pool.as_ref())
        .await?;
        Ok(())
    }

    /// Make `thinking` and `blocks` the reply's live process text: rows are
    /// written under their ids, and the message's other live thinking steps
    /// and content blocks are tombstoned. One transaction.
    pub async fn replace_reply_process_text(
        &self,
        message_id: &str,
        thinking: &[ProcessSegment],
        blocks: &[ProcessSegment],
    ) -> Result<()> {
        let now = Utc::now().to_rfc3339();
        let mut tx = self.pool.begin().await?;
        let live: bool = sqlx::query_scalar(&format!("SELECT {LIVE_MESSAGE}"))
            .bind(message_id)
            .fetch_one(&mut *tx)
            .await?;
        if !live {
            return Ok(());
        }
        for (table, segments, extra_columns, extra_values) in [
            ("thinking_steps", thinking, ", source", ", 'llm'"),
            ("content_blocks", blocks, "", ""),
        ] {
            let keep: Vec<&str> = segments.iter().map(|s| s.id.as_str()).collect();
            let placeholders = vec!["?"; keep.len()].join(", ");
            let exclude = if keep.is_empty() {
                String::new()
            } else {
                format!(" AND id NOT IN ({placeholders})")
            };
            let sql = crate::store::soft_delete::tombstone_update(
                table,
                &format!("message_id = ? AND deleted_at IS NULL{exclude}"),
            );
            // `?1` is the timestamp; number the rest after it.
            let sql = crate::store::soft_delete::number_placeholders(&sql, 2);
            let mut query = sqlx::query(&sql).bind(&now).bind(message_id);
            for id in &keep {
                query = query.bind(*id);
            }
            query.execute(&mut *tx).await?;

            for segment in segments {
                sqlx::query(&format!(
                    "INSERT INTO {table} (id, message_id, content, display_order, created_at, \
                         updated_at{extra_columns}) \
                     VALUES (?, ?, ?, ?, ?, ?{extra_values}) \
                     ON CONFLICT(id) DO UPDATE SET content = excluded.content, \
                         display_order = excluded.display_order, \
                         updated_at = excluded.updated_at, deleted_at = NULL"
                ))
                .bind(&segment.id)
                .bind(message_id)
                .bind(&segment.content)
                .bind(segment.display_order)
                .bind(&now)
                .bind(&now)
                .execute(&mut *tx)
                .await?;
            }
        }
        tx.commit().await?;
        Ok(())
    }

    /// The live process text of a reply, ordered: (thinking, blocks).
    pub async fn reply_process_text(
        &self,
        message_id: &str,
    ) -> Result<(Vec<ProcessSegment>, Vec<ProcessSegment>)> {
        let mut out = Vec::with_capacity(2);
        for table in ["thinking_steps", "content_blocks"] {
            let rows: Vec<(String, String, i32)> = sqlx::query_as(&format!(
                "SELECT id, content, display_order FROM {table} \
                 WHERE message_id = ? AND deleted_at IS NULL ORDER BY display_order, created_at"
            ))
            .bind(message_id)
            .fetch_all(self.pool.as_ref())
            .await?;
            out.push(
                rows.into_iter()
                    .map(|(id, content, display_order)| ProcessSegment {
                        id,
                        content,
                        display_order,
                    })
                    .collect::<Vec<_>>(),
            );
        }
        let blocks = out.pop().unwrap_or_default();
        let thinking = out.pop().unwrap_or_default();
        Ok((thinking, blocks))
    }

    /// The live tool calls of a reply, in display order.
    pub async fn reply_tool_calls(&self, message_id: &str) -> Result<Vec<ReplyToolCall>> {
        let calls = self.get_tool_calls_by_message(message_id).await?;
        Ok(calls
            .into_iter()
            .map(|call| ReplyToolCall {
                id: call.id,
                call_id: call.call_id,
                tool_name: call.tool_name,
                tool_input: call.tool_input,
                tool_output: call.tool_output,
                status: call.status,
                error: call.error,
                duration_ms: call.duration_ms,
                display_order: call.display_order,
                completed_at: call.completed_at,
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::models::{CreateConversationRequest, CreateMessageRequest};

    async fn reply() -> (Database, tempfile::TempDir, String, String) {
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
        (db, dir, conversation.id, reply.id)
    }

    fn segment(id: &str, content: &str, order: i32) -> ProcessSegment {
        ProcessSegment {
            id: id.into(),
            content: content.into(),
            display_order: order,
        }
    }

    fn call(id: &str, status: &str) -> ReplyToolCall {
        ReplyToolCall {
            id: id.into(),
            call_id: Some(format!("call-{id}")),
            tool_name: "web_search".into(),
            tool_input: Some("{}".into()),
            tool_output: None,
            status: status.into(),
            error: None,
            duration_ms: None,
            display_order: 1,
            completed_at: None,
        }
    }

    #[tokio::test]
    async fn tool_calls_update_in_place() {
        let (db, _dir, _, reply) = reply().await;
        db.put_reply_tool_call(&reply, &call("t1", "pending"))
            .await
            .unwrap();
        let mut done = call("t1", "success");
        done.tool_output = Some("out".into());
        done.duration_ms = Some(12);
        db.put_reply_tool_call(&reply, &done).await.unwrap();

        let calls = db.reply_tool_calls(&reply).await.unwrap();
        assert_eq!(calls, vec![done]);
    }

    #[tokio::test]
    async fn process_text_replaces_what_the_reply_no_longer_has() {
        let (db, _dir, _, reply) = reply().await;
        db.replace_reply_process_text(
            &reply,
            &[segment("a", "think", 0)],
            &[segment("b", "draft", 1), segment("c", "gone", 3)],
        )
        .await
        .unwrap();
        db.replace_reply_process_text(
            &reply,
            &[segment("a", "think more", 0), segment("d", "tag", 1)],
            &[segment("b", "final", 1)],
        )
        .await
        .unwrap();

        let (thinking, blocks) = db.reply_process_text(&reply).await.unwrap();
        assert_eq!(
            thinking,
            vec![segment("a", "think more", 0), segment("d", "tag", 1)]
        );
        assert_eq!(blocks, vec![segment("b", "final", 1)]);
        let dead: i64 = sqlx::query_scalar(
            "SELECT COUNT(*) FROM content_blocks WHERE id = 'c' AND deleted_at IS NOT NULL",
        )
        .fetch_one(db.pool())
        .await
        .unwrap();
        assert_eq!(dead, 1);
    }

    #[tokio::test]
    async fn an_empty_list_retires_every_segment() {
        let (db, _dir, _, reply) = reply().await;
        db.replace_reply_process_text(&reply, &[segment("a", "x", 0)], &[segment("b", "y", 1)])
            .await
            .unwrap();
        db.replace_reply_process_text(&reply, &[], &[])
            .await
            .unwrap();
        let (thinking, blocks) = db.reply_process_text(&reply).await.unwrap();
        assert!(thinking.is_empty() && blocks.is_empty());
    }

    #[tokio::test]
    async fn a_deleted_reply_gains_no_rows() {
        let (db, _dir, conversation, reply) = reply().await;
        db.delete_conversation(&conversation).await.unwrap();

        db.put_reply_tool_call(&reply, &call("t1", "pending"))
            .await
            .unwrap();
        db.replace_reply_process_text(&reply, &[segment("a", "x", 0)], &[])
            .await
            .unwrap();

        let rows: i64 = sqlx::query_scalar(
            "SELECT (SELECT COUNT(*) FROM tool_calls) + (SELECT COUNT(*) FROM thinking_steps)",
        )
        .fetch_one(db.pool())
        .await
        .unwrap();
        assert_eq!(rows, 0);
    }
}
