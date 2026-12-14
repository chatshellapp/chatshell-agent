//! Statements given as text, for tests and diagnostics: a host that no
//! longer links a SQLite library of its own seeds and inspects rows through
//! the store's connections instead of opening the file a second time.

use std::collections::HashMap;

use anyhow::Result;
use sqlx::{Column, Row};

use super::Database;

impl Database {
    /// Run `sql` (one or more statements) in one go.
    pub async fn execute_sql(&self, sql: &str) -> Result<()> {
        sqlx::raw_sql(sql).execute(self.pool.as_ref()).await?;
        Ok(())
    }

    /// Run one query; each row maps column name to the value as text (NULL
    /// as None, numbers in SQLite's text form).
    pub async fn query_sql(&self, sql: &str) -> Result<Vec<HashMap<String, Option<String>>>> {
        let rows = sqlx::query(sql).fetch_all(self.pool.as_ref()).await?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            let mut values = HashMap::new();
            for (index, column) in row.columns().iter().enumerate() {
                let value: Option<String> = row.try_get_unchecked(index)?;
                values.insert(column.name().to_string(), value);
            }
            out.push(values);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn statements_and_text_rows() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::new(dir.path().join("t.db").to_str().unwrap())
            .await
            .unwrap();
        db.execute_sql(
            "INSERT INTO settings (key, value, updated_at) VALUES ('a', '1', 'x'); \
             INSERT INTO settings (key, value, updated_at) VALUES ('b', '2', 'x');",
        )
        .await
        .unwrap();
        let rows = db
            .query_sql("SELECT key, value, 7 AS n, 1.5 AS f, NULL AS z FROM settings WHERE key IN ('a', 'b') ORDER BY key")
            .await
            .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["value"].as_deref(), Some("1"));
        assert_eq!(rows[0]["n"].as_deref(), Some("7"));
        assert_eq!(rows[0]["f"].as_deref(), Some("1.5"));
        assert_eq!(rows[1]["z"], None);
    }
}
