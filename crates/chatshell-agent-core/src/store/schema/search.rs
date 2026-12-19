use anyhow::Result;
use sqlx::SqlitePool;

/// FTS5 virtual table for message content search.
/// Content column holds jieba-tokenized text (space-separated); message_id and
/// conversation_id are UNINDEXED and used only for JOINs.
pub async fn create_messages_fts_table(pool: &SqlitePool) -> Result<()> {
    sqlx::query(
        "CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
            content,
            message_id UNINDEXED,
            conversation_id UNINDEXED,
            tokenize='unicode61'
        )",
    )
    .execute(pool)
    .await?;
    Ok(())
}

/// Create `messages_fts` when it is missing and index every live message.
///
/// The ladder creates it at v9, but an adopted file is stamped with the
/// current version without running the ladder, and an iOS file from before
/// search existed has no such table: without this, every message insert
/// fails. Idempotent; a file that has the table is left as it is.
pub async fn ensure_messages_fts_table(pool: &SqlitePool) -> Result<()> {
    let exists: Option<String> = sqlx::query_scalar(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'messages_fts'",
    )
    .fetch_optional(pool)
    .await?;
    if exists.is_some() {
        return Ok(());
    }

    let mut tx = pool.begin().await?;
    sqlx::query(
        "CREATE VIRTUAL TABLE messages_fts USING fts5(
            content,
            message_id UNINDEXED,
            conversation_id UNINDEXED,
            tokenize='unicode61'
        )",
    )
    .execute(&mut *tx)
    .await?;
    let rows: Vec<(String, Option<String>, String)> = sqlx::query_as(
        "SELECT id, conversation_id, content FROM messages WHERE deleted_at IS NULL",
    )
    .fetch_all(&mut *tx)
    .await?;
    for (id, conversation_id, content) in &rows {
        sqlx::query(
            "INSERT INTO messages_fts(content, message_id, conversation_id) VALUES (?, ?, ?)",
        )
        .bind(crate::tokenizer::tokenize_for_search(content))
        .bind(id)
        .bind(conversation_id.as_deref().unwrap_or(""))
        .execute(&mut *tx)
        .await?;
    }
    tx.commit().await?;
    tracing::info!("Created messages_fts and indexed {} messages", rows.len());
    Ok(())
}
