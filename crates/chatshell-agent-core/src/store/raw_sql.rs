//! Statements given as text, for tests and diagnostics: a host that no
//! longer links a SQLite library of its own seeds and inspects rows through
//! the store's connections instead of opening the file a second time.

use anyhow::Result;
use sqlx::{Column, Row, TypeInfo, ValueRef};

use super::Database;

/// One value as SQLite stored it.
#[derive(Debug, Clone, PartialEq)]
pub enum SqlValue {
    Null,
    Integer(i64),
    Real(f64),
    Text(String),
    Blob(Vec<u8>),
}

impl Database {
    /// Run `sql` (one or more statements) in one go.
    pub async fn execute_sql(&self, sql: &str) -> Result<()> {
        sqlx::raw_sql(sql).execute(self.pool.as_ref()).await?;
        Ok(())
    }

    /// Run one query: each row's columns in order, by name, with the value
    /// as SQLite stored it.
    pub async fn query_sql(&self, sql: &str) -> Result<Vec<Vec<(String, SqlValue)>>> {
        let rows = sqlx::query(sql).fetch_all(self.pool.as_ref()).await?;
        let mut out = Vec::with_capacity(rows.len());
        for row in &rows {
            let mut columns = Vec::with_capacity(row.columns().len());
            for (index, column) in row.columns().iter().enumerate() {
                let raw = row.try_get_raw(index)?;
                let value = if raw.is_null() {
                    SqlValue::Null
                } else {
                    match raw.type_info().name() {
                        "INTEGER" => SqlValue::Integer(row.try_get_unchecked(index)?),
                        "REAL" => SqlValue::Real(row.try_get_unchecked(index)?),
                        "BLOB" => SqlValue::Blob(row.try_get_unchecked(index)?),
                        _ => SqlValue::Text(row.try_get_unchecked(index)?),
                    }
                };
                columns.push((column.name().to_string(), value));
            }
            out.push(columns);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn statements_and_typed_rows() {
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
            .query_sql(
                "SELECT key, value, 7 AS n, 1.5 AS f, NULL AS z, x'00ff' AS b \
                 FROM settings WHERE key IN ('a', 'b') ORDER BY key",
            )
            .await
            .unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(
            rows[0],
            vec![
                ("key".to_string(), SqlValue::Text("a".into())),
                ("value".to_string(), SqlValue::Text("1".into())),
                ("n".to_string(), SqlValue::Integer(7)),
                ("f".to_string(), SqlValue::Real(1.5)),
                ("z".to_string(), SqlValue::Null),
                ("b".to_string(), SqlValue::Blob(vec![0, 255])),
            ]
        );
    }
}
