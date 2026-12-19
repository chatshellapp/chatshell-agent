//! Snapshot-sync engine (ADR 01: file transport + atomic snapshot publish +
//! record-level LWW merge). Graduated from the Phase-0 spike crate with the
//! production table registry.

use anyhow::{Context, Result, bail};
use rusqlite::Connection;
use std::path::{Path, PathBuf};

use crate::sync_crypto::{self, ArtifactHeader, SyncCrypto};

/// Meta keys for in-DB snapshot versioning.
pub const META_SYNC_VERSION: &str = "sync_version";
pub const META_DEVICE_ID: &str = "device_id";

/// Name of the plain snapshot file this engine publishes from.
pub const SNAPSHOT_FILE: &str = "snapshot.db";

/// Encrypted transport artifact (ADR 04). The plaintext `.zst` form never
/// shipped beyond developer devices, so the encrypted artifact takes its own
/// filename and a stale plaintext copy in a dev container is never read. On
/// any artifact the engine does open, an unexpected magic means corrupt or
/// foreign: error, never a plaintext parse.
pub const ENCRYPTED_SNAPSHOT_FILE: &str = "snapshot.db.enc";

/// One table in the merge registry.
#[derive(Debug, Clone, Copy)]
pub struct TableSpec {
    pub name: &'static str,
    /// Primary-key column (default `id`; overridden by key-value tables).
    pub pk: &'static str,
    /// Mutable tables carry `updated_at` and merge with last-writer-wins.
    /// Immutable (append-only) tables merge with INSERT OR IGNORE.
    pub mutable: bool,
    /// Natural UNIQUE conflict target columns (e.g. `"name"`, `"name, source"`).
    /// Two devices may independently create the same logical row under
    /// different UUIDs (seeded defaults are the classic case); a second
    /// conflict clause drops the remote copy instead of failing the merge.
    /// First-seen wins; later edits still propagate through the pk clause.
    pub natural_key: Option<&'static str>,
    /// Row-level exchange filter for tables that mix synced and
    /// device-local rows. Given a row alias and the schema the row lives in
    /// (`main` or `remote_db`), returns a SQL predicate that holds for rows
    /// that travel between devices. Rows failing it are never merged in and
    /// never count as unshipped local rows, so a device-local row can
    /// neither leak to peers nor trigger a republish loop.
    pub exchange_filter: Option<fn(alias: &str, schema: &str) -> String>,
}

const fn t(name: &'static str) -> TableSpec {
    TableSpec {
        name,
        pk: "id",
        mutable: true,
        natural_key: None,
        exchange_filter: None,
    }
}

/// Append-only spec. No production table is append-only today (every synced
/// table carries tombstones); the test registry still exercises the path.
#[cfg(test)]
const fn immut(name: &'static str) -> TableSpec {
    TableSpec {
        name,
        pk: "id",
        mutable: false,
        natural_key: None,
        exchange_filter: None,
    }
}

const fn tpk(name: &'static str, pk: &'static str) -> TableSpec {
    TableSpec {
        name,
        pk,
        mutable: true,
        natural_key: None,
        exchange_filter: None,
    }
}

/// Mutable table with a natural UNIQUE key (conflict target expression).
const fn tnk(name: &'static str, natural_key: &'static str) -> TableSpec {
    TableSpec {
        natural_key: Some(natural_key),
        ..t(name)
    }
}

/// Skill sources whose rows sync between devices. ChatShell's own skills
/// (`user`) travel with their files as blobs; `builtin` skills ship with
/// every app build. Skills discovered in other agents' directories
/// (`~/.claude/skills`, `~/.agents/skills`, ...) belong to the device that
/// found them: peers cannot resolve their files, and a peer treating such a
/// row as stale would tombstone it for every device.
pub const SYNCED_SKILL_SOURCES: &[&str] = &["user", "builtin"];

fn synced_skill_sources_sql() -> String {
    SYNCED_SKILL_SOURCES
        .iter()
        .map(|s| format!("'{s}'"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// When a seeded row was written: the Unix epoch, before any choice a
/// user makes. A seed loses every last-writer-wins merge against a real
/// value, and [`settings_exchange_filter`] keeps it on its own device.
pub const SEEDED_AT: &str = "1970-01-01T00:00:00+00:00";

/// `settings` exchange filter: a seeded value (a new install's default
/// permission mode) stays on its device. A peer without the setting keeps
/// its own fallback instead of taking another device's seed; a value a
/// user chose carries a real timestamp and travels.
fn settings_exchange_filter(alias: &str, _schema: &str) -> String {
    format!("{alias}.updated_at <> '{SEEDED_AT}'")
}

/// `skills` exchange filter: only synced sources travel.
fn skills_exchange_filter(alias: &str, _schema: &str) -> String {
    format!("{alias}.source IN ({})", synced_skill_sources_sql())
}

/// `assistant_skills` exchange filter: a link travels only when its skill
/// does (looked up in the same database as the link row).
fn assistant_skills_exchange_filter(alias: &str, schema: &str) -> String {
    format!(
        "EXISTS (SELECT 1 FROM {schema}.skills s \
         WHERE s.id = {alias}.skill_id AND s.source IN ({}))",
        synced_skill_sources_sql()
    )
}

/// Production merge registry, ordered parents-first so FK constraints hold
/// during the merge with `PRAGMA foreign_keys = ON`.
///
/// Mutable = rows updated in place after insert (needs `updated_at`, which the
/// desktop schema maintains since v11). Immutable = insert-only rows; natural
/// UNIQUE constraints (junction tables) make cross-device re-creation dedup.
/// `meta` and the FTS virtual table are not merged.
pub const PRODUCTION_MERGE_TABLES: &[TableSpec] = &[
    t("conversations"),
    tnk("users", "username"),
    t("providers"),
    t("models"),
    tnk("model_parameter_presets", "name"),
    t("assistants"),
    t("tools"),
    TableSpec {
        exchange_filter: Some(skills_exchange_filter),
        ..tnk("skills", "name, source")
    },
    t("prompts"),
    TableSpec {
        exchange_filter: Some(settings_exchange_filter),
        ..tpk("settings", "key")
    },
    t("fetch_results"),
    t("files"),
    t("messages"),
    t("search_results"),
    // Tables whose rows can be removed on one device are mutable-with-
    // natural-key: whole-row LWW carries `deleted_at` tombstones to peers.
    // Immutable (INSERT OR IGNORE) specs would swallow the tombstone update
    // on any peer that already has the row, so removals could not propagate.
    t("search_decisions"),
    t("thinking_steps"),
    t("tool_calls"),
    t("code_executions"),
    t("compactions"),
    t("content_blocks"),
    tnk("message_attachments", "message_id, attachment_id"),
    tnk("message_contexts", "message_id, context_type, context_id"),
    tnk("assistant_tools", "assistant_id, tool_id"),
    TableSpec {
        exchange_filter: Some(assistant_skills_exchange_filter),
        ..tnk("assistant_skills", "assistant_id, skill_id")
    },
    tpk("conversation_settings", "conversation_id"),
    tnk(
        "conversation_participants",
        "conversation_id, participant_type, participant_id",
    ),
];

/// Per-table outcome of one merge pass.
#[derive(Debug, Default, PartialEq)]
pub struct TableReport {
    pub inserted: usize,
    pub updated: usize,
}

/// Outcome of a full merge.
#[derive(Debug, Default)]
pub struct MergeReport {
    pub tables: Vec<(&'static str, TableReport)>,
}

impl MergeReport {
    pub fn total_inserted(&self) -> usize {
        self.tables.iter().map(|(_, r)| r.inserted).sum()
    }
    pub fn total_updated(&self) -> usize {
        self.tables.iter().map(|(_, r)| r.updated).sum()
    }
}

/// Validate that a database satisfies the registry's merge preconditions:
/// every table exists with its primary key, and mutable tables carry
/// `updated_at`. Call before the first sync to fail fast on schema drift.
pub fn validate_registry(conn: &Connection, tables: &[TableSpec]) -> Result<()> {
    for spec in tables {
        let columns = table_columns(conn, spec.name)
            .with_context(|| format!("registry validation: table {}", spec.name))?;
        if !columns.iter().any(|c| c == spec.pk) {
            bail!(
                "table {} lacks primary-key column {} (has {:?})",
                spec.name,
                spec.pk,
                columns
            );
        }
        if spec.mutable && !columns.iter().any(|c| c == "updated_at") {
            bail!(
                "mutable table {} lacks updated_at (has {:?})",
                spec.name,
                columns
            );
        }
    }
    Ok(())
}
/// One declared foreign key of a table: child columns -> parent columns.
struct ForeignKey {
    parent: String,
    /// `(child_column, parent_column)` pairs; composite keys carry more
    /// than one, `PRAGMA foreign_key_list` reports them sharing an id.
    pairs: Vec<(String, String)>,
}

/// The table's declared foreign keys, grouped by constraint id in
/// declaration order (`PRAGMA foreign_key_list` emits one row per child
/// column, ordered by `seq` within each constraint).
/// One `PRAGMA foreign_key_list` row: (id, seq, parent table, from, to).
type ForeignKeyRow = (i64, i64, Option<String>, String, Option<String>);

fn table_foreign_keys(local: &Connection, table: &str) -> Result<Vec<ForeignKey>> {
    let mut stmt = local.prepare(&format!("PRAGMA main.foreign_key_list({table})"))?;
    let mut rows: Vec<ForeignKeyRow> = stmt
        .query_map([], |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get(3)?,
                row.get(4)?,
            ))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    rows.sort_by_key(|(id, seq, ..)| (*id, *seq));

    let mut fks: Vec<ForeignKey> = Vec::new();
    let mut current_id: Option<i64> = None;
    for (id, _seq, parent, from, to) in rows {
        // SQLite resolves the parent column even for implicit `REFERENCES
        // parent` clauses, so both are always present for schema created
        // by this project's DDL; a NULL would mean a malformed schema.
        let (Some(parent), Some(to)) = (parent, to) else {
            continue;
        };
        if current_id == Some(id)
            && let Some(fk) = fks.last_mut()
        {
            fk.pairs.push((from, to));
            continue;
        }
        current_id = Some(id);
        fks.push(ForeignKey {
            parent,
            pairs: vec![(from, to)],
        });
    }
    Ok(fks)
}

/// SQL predicates (evaluated over the remote row alias `r`) that keep only
/// rows whose declared foreign-key parents exist in the local database.
///
/// The merge runs with `PRAGMA foreign_keys = ON` and the registry is
/// parents-first, so after a table's parents merged, a satisfied guard
/// means the row's INSERT/UPDATE cannot trip the constraint. A row whose
/// parent is still missing — a legacy orphan the publishing device carries
/// because its rows were hard-deleted out-of-band (real-device finding
/// 2026-10-28: 14 such rows wedged a TestFlight client on error 787
/// forever, every pass aborting on the same first orphan) — is skipped
/// this pass instead of aborting the whole merge, and stays in the remote
/// snapshot to merge once its parent ever appears.
///
/// NULL child columns follow SQLite's MATCH-simple rule: any NULL
/// satisfies the constraint. Self-referential tables would probe the
/// half-merged local state and may skip rows unnecessarily — none exist
/// in the registry (`messages.parent_id` is not a declared FK).
fn fk_guards(local: &Connection, table: &str) -> Result<Vec<String>> {
    Ok(table_foreign_keys(local, table)?
        .into_iter()
        .filter(|fk| !fk.pairs.is_empty())
        .map(|fk| {
            let nulls = fk
                .pairs
                .iter()
                .map(|(from, _)| format!("r.{from} IS NULL"))
                .collect::<Vec<_>>()
                .join(" OR ");
            let eqs = fk
                .pairs
                .iter()
                .map(|(from, to)| format!("p.{to} = r.{from}"))
                .collect::<Vec<_>>()
                .join(" AND ");
            format!(
                "({nulls} OR EXISTS (SELECT 1 FROM main.{parent} p WHERE {eqs}))",
                parent = fk.parent
            )
        })
        .collect())
}

/// Merge a remote snapshot (a published database file) into `local` under the
/// given table registry.
///
/// Mutable tables upsert with last-writer-wins on `updated_at` (strictly
/// greater — same-timestamp writes never flap). Tombstones (`deleted_at`) are
/// ordinary column values: an edit newer than a tombstone resurrects the row.
/// Immutable tables merge with INSERT OR IGNORE (PK + natural UNIQUE dedup).
/// Remote rows referencing a foreign-key parent that is missing locally
/// after the parents-first pass are skipped (see [`fk_guards`]), so one
/// orphaned row on the publishing device can no longer abort the pass.
pub fn merge_remote(
    local: &Connection,
    remote_path: &Path,
    tables: &[TableSpec],
) -> Result<MergeReport> {
    if !remote_path.exists() {
        bail!("remote snapshot not found: {}", remote_path.display());
    }
    local
        .pragma_update(None, "foreign_keys", "ON")
        .context("enable foreign_keys")?;

    local.execute(
        "ATTACH DATABASE ?1 AS remote_db",
        [remote_path.to_string_lossy().as_ref()],
    )?;
    let merge_pass = || -> Result<MergeReport> {
        let mut report = MergeReport::default();
        // Schema-shape provenance: log (don't reject) when the snapshot was
        // written under a different canonical-schema version. Column
        // intersection below keeps mismatched shapes merging safely for
        // additive changes; the warning makes silent column freeze visible
        // and marks where a future hard gate would go.
        if let (Some(local_v), Some(remote_v)) = (
            crate::sync_schema::read_schema_version(local)?,
            local
                .query_row(
                    "SELECT value FROM remote_db.meta WHERE key = ?1",
                    [crate::sync_schema::META_SCHEMA_VERSION],
                    |row| row.get::<_, String>(0),
                )
                .ok()
                .and_then(|v| v.parse::<i64>().ok()),
        ) && local_v != remote_v
        {
            tracing::warn!(
                local_schema_version = local_v,
                remote_schema_version = remote_v,
                "merging snapshot written under a different canonical schema \
                 version; columns absent on either side are not exchanged"
            );
        }
        for spec in tables {
            // Skip tables the remote snapshot predates (devices upgrade at
            // different times; a fresh local table must not abort the merge
            // against an older remote).
            let remote_has_table: bool = local
                .query_row(
                    "SELECT COUNT(*) FROM remote_db.sqlite_master                      WHERE type = 'table' AND name = ?1",
                    [spec.name],
                    |row| row.get::<_, i64>(0),
                )
                .is_ok_and(|count| count > 0);
            if !remote_has_table {
                continue;
            }
            // Column intersection: only columns present on BOTH sides enter
            // the INSERT/UPDATE. This makes the merge tolerant of deployment
            // skew (one device upgraded ahead of the other) instead of
            // aborting with "no such column" on the first divergent pass.
            let local_cols = table_columns(local, spec.name)?;
            let remote_cols: Vec<String> = {
                let mut stmt = local.prepare(&format!(
                    "SELECT name FROM pragma_table_info('{}') WHERE schema = 'remote_db'",
                    spec.name
                ))?;
                stmt.query_map([], |row| row.get::<_, String>(0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            };
            let cols: Vec<String> = local_cols
                .iter()
                .filter(|c| remote_cols.contains(c))
                .cloned()
                .collect();
            if cols.is_empty() {
                bail!(
                    "table {} has no common columns between local and remote",
                    spec.name
                );
            }
            let col_list = cols.join(", ");
            // FK orphan guard: rows whose declared parents are missing
            // locally (after this registry's parents-first pass) are
            // excluded from the INSERT instead of aborting it with
            // SQLITE_CONSTRAINT_FOREIGNKEY — see [`fk_guards`].
            let fk = fk_guards(local, spec.name)?;
            // Device-local rows (exchange filter) are excluded before the FK
            // orphan count: they are withheld by design, not orphaned.
            let exchange = spec.exchange_filter.map(|f| f("r", "remote_db"));
            let exchange_conj = exchange
                .as_deref()
                .map(|e| format!(" AND ({e})"))
                .unwrap_or_default();
            if !fk.is_empty() {
                let fk_conjunction = fk.join(" AND ");
                let orphaned: i64 = local.query_row(
                    &format!(
                        "SELECT COUNT(*) FROM remote_db.{name} r \
                         WHERE NOT ({fk_conjunction}){exchange_conj}",
                        name = spec.name
                    ),
                    [],
                    |row| row.get(0),
                )?;
                if orphaned > 0 {
                    tracing::warn!(
                        table = spec.name,
                        orphaned,
                        "remote snapshot carries rows whose FK parents are \
                         absent locally; skipping them this pass"
                    );
                }
            }
            let guards: Vec<String> = exchange.into_iter().chain(fk).collect();
            let guard_conjunction = guards.join(" AND ");
            let src = format!("SELECT {col_list} FROM remote_db.{} r", spec.name);
            // The mutable upsert already opens with `WHERE true` (upsert
            // parse disambiguation); the immutable INSERT OR IGNORE takes
            // the guard as its own WHERE. With no declared FKs both forms
            // stay byte-identical to the unguarded statements.
            let guard_conj = if guards.is_empty() {
                String::new()
            } else {
                format!(" AND ({guard_conjunction})")
            };
            let immutable_guard = if guards.is_empty() {
                String::new()
            } else {
                format!(" WHERE ({guard_conjunction})")
            };
            let sql = if spec.mutable {
                let assignments = cols
                    .iter()
                    .filter(|c| c.as_str() != spec.pk)
                    .map(|c| format!("{c} = excluded.{c}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                // Second conflict clause for natural-UNIQUE tables: the
                // remote row loses to the local natural-key twin instead of
                // aborting the merge (SQLite >= 3.35 multi-clause upsert).
                let natural_clause = spec
                    .natural_key
                    .map(|nk| format!(" ON CONFLICT({nk}) DO NOTHING"))
                    .unwrap_or_default();
                // Compare instants, not byte order: iOS stamps RFC3339 with a
                // "Z" suffix while desktop writes chrono's "+00:00" form with
                // variable fraction width, and lexicographic order across
                // those shapes does not match time order ('Z' and '+'
                // terminate the fraction, digits continue it). julianday()
                // normalizes every notation to one comparable value at
                // millisecond resolution - matching what the iOS stamp
                // carries anyway. Sub-millisecond cross-device races on one
                // row resolve as ties (strict > keeps the merged-in row),
                // which is deterministic and flap-free; unparseable values
                // (e.g. the '' schema default) coalesce to 0.0 so any real
                // timestamp beats them.
                format!(
                    "INSERT INTO main.{name} ({col_list}) {src} WHERE true{guard_conj} \
                     ON CONFLICT({pk}) DO UPDATE SET {assignments} \
                     WHERE COALESCE(julianday(excluded.updated_at), 0.0) > \
                     COALESCE(julianday(main.{name}.updated_at), 0.0){natural_clause}",
                    name = spec.name,
                    pk = spec.pk
                )
            } else {
                format!(
                    "INSERT OR IGNORE INTO main.{name} ({col_list}) \
                     {src}{immutable_guard}",
                    name = spec.name
                )
            };

            let overlap_before: usize = local.query_row(
                &format!(
                    "SELECT COUNT(*) FROM main.{name} m \
                     JOIN remote_db.{name} r ON r.{pk} = m.{pk}",
                    name = spec.name,
                    pk = spec.pk
                ),
                [],
                |row| row.get::<_, i64>(0),
            )? as usize;

            let changed = local.execute(&sql, [])?;

            let overlap_after: usize = local.query_row(
                &format!(
                    "SELECT COUNT(*) FROM main.{name} m \
                     JOIN remote_db.{name} r ON r.{pk} = m.{pk}",
                    name = spec.name,
                    pk = spec.pk
                ),
                [],
                |row| row.get::<_, i64>(0),
            )? as usize;

            let inserted = overlap_after - overlap_before;
            let updated = changed - inserted;
            report
                .tables
                .push((spec.name, TableReport { inserted, updated }));
        }
        Ok(report)
    };
    local.execute_batch("BEGIN IMMEDIATE")?;
    let report = match merge_pass() {
        Ok(report) => {
            local.execute_batch("COMMIT")?;
            Ok(report)
        }
        Err(err) => {
            // A failed pass must not strand the side connection's write lock
            // (it would stall every app-pool commit until busy timeout) nor
            // leave remote_db attached (the next ATTACH would fail for the
            // whole process lifetime).
            let _ = local.execute_batch("ROLLBACK");
            Err(err)
        }
    };
    let _ = local.execute("DETACH DATABASE remote_db", []);
    report
}

/// Publish a consistent standalone snapshot via `VACUUM INTO` a temp path +
/// atomic rename. WAL content is folded in, no side files land next to the
/// target, and the source connection stays usable.
pub fn publish_snapshot(conn: &Connection, target: &Path) -> Result<()> {
    if target.exists() {
        std::fs::remove_file(target).context("remove stale snapshot")?;
    }
    let tmp = target.with_extension("tmp-publishing");
    if tmp.exists() {
        std::fs::remove_file(&tmp).context("remove stale temp snapshot")?;
    }
    conn.execute("VACUUM INTO ?1", [tmp.to_string_lossy().as_ref()])
        .context("VACUUM INTO temp snapshot")?;
    std::fs::rename(&tmp, target).context("atomic rename of snapshot")?;
    Ok(())
}

/// Name of the compressed cloud artifact for snapshot `snapshot.db`.
pub fn compressed_snapshot_name(target: &Path) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(".zst");
    PathBuf::from(os)
}

/// Name of the encrypted cloud artifact for snapshot `snapshot.db`.
pub fn encrypted_snapshot_name(target: &Path) -> PathBuf {
    let mut os = target.as_os_str().to_os_string();
    os.push(".enc");
    PathBuf::from(os)
}

/// True for a name-collision copy of the encrypted artifact that iCloud
/// Drive creates when two devices each create `snapshot.db.enc` without
/// seeing the other's file (`snapshot.db 2.enc`, `snapshot.db 13.enc`).
/// Publishing writes a temp file and renames it over the artifact, which
/// the provider treats as a new item; a device whose view of the server is
/// stale (incident 2026-12-05: the Mac's iCloud account lost its CloudKit
/// token for a week) then lands its whole snapshot in such a copy, where
/// no engine looked.
pub fn is_collision_copy_name(name: &str) -> bool {
    let Some(stem) = ENCRYPTED_SNAPSHOT_FILE.strip_suffix(".enc") else {
        return false;
    };
    name.strip_prefix(stem)
        .and_then(|rest| rest.strip_prefix(' '))
        .and_then(|rest| rest.strip_suffix(".enc"))
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Compress `src` into `dst` (zstd level 3). Level 3 measured ~70% size
/// reduction on the real database with compression time comparable to the
/// `VACUUM INTO` itself; higher levels cost 8x CPU for a few more percent.
fn compress_file_zst(src: &Path, dst: &Path) -> Result<()> {
    let input = std::fs::File::open(src).with_context(|| format!("open {}", src.display()))?;
    let output = std::fs::File::create(dst).with_context(|| format!("create {}", dst.display()))?;
    zstd::stream::copy_encode(input, output, 3)
        .with_context(|| format!("zstd compress {}", src.display()))
}

/// Decompress a [`compress_file_zst`] artifact into `dst`.
fn decompress_file_zst(src: &Path, dst: &Path) -> Result<()> {
    let input = std::fs::File::open(src).with_context(|| format!("open {}", src.display()))?;
    let output = std::fs::File::create(dst).with_context(|| format!("create {}", dst.display()))?;
    zstd::stream::copy_decode(input, output)
        .with_context(|| format!("zstd decompress {}", src.display()))
}

/// Publish the snapshot in its transport form: plain `VACUUM INTO` temp,
/// zstd-compress to a temp artifact, atomic rename over `<target>.zst`, then
/// drop both the plain temp and any legacy uncompressed cloud copy.
///
/// Peers either see the previous `.zst` or the new one - never a partial
/// file. Devices running pre-compression engines are out of scope by design:
/// this lands inside the migration-free window before any sync-enabled
/// release ships.
pub fn publish_snapshot_compressed(conn: &Connection, target: &Path, staging: &Path) -> Result<()> {
    std::fs::create_dir_all(staging)
        .with_context(|| format!("provision staging dir {}", staging.display()))?;
    let zst_target = compressed_snapshot_name(target);
    // Plaintext temps stage app-private (see publish_snapshot_encrypted):
    // the cloud provider uploads whatever appears in the container.
    // Unique per publish: a fixed name lets two engines (diagnostics, a
    // future second process) sharing a staging dir delete each other's
    // VACUUM output mid-write — the read then races a half-written or
    // zero-extended file and publishes garbage (real-device finding).
    let tmp_plain = staging.join(format!("snapshot-plain-{}.tmp", uuid::Uuid::now_v7()));
    if tmp_plain.exists() {
        std::fs::remove_file(&tmp_plain).context("remove stale temp snapshot")?;
    }
    conn.execute("VACUUM INTO ?1", [tmp_plain.to_string_lossy().as_ref()])
        .context("VACUUM INTO temp snapshot")?;
    let tmp_zst = zst_target.with_extension(format!("tmp-{}", uuid::Uuid::now_v7()));
    compress_file_zst(&tmp_plain, &tmp_zst)?;
    std::fs::rename(&tmp_zst, &zst_target).context("atomic rename of compressed snapshot")?;
    let _ = std::fs::remove_file(&tmp_plain);
    let _ = std::fs::remove_file(target);
    Ok(())
}

/// The header's `sync_version`: the in-DB version id with its device part
/// hashed, `<counter>:<blake3_hex(id)>`, so the provider sees no device
/// census or per-device activity timeline (ADR 04 §4).
///
/// The hashed id is the one carried by the VERSION STRING, not this
/// device's `device_id` meta: a device that adopted a peer's version and
/// republishes it unchanged ships the peer's content under the peer's id.
/// [`plan_sync_header`] hashes the version-string id on the reading side,
/// so hashing the publisher's own id here made such a republish look like
/// divergent content (and its staged meta disagree with its own header).
fn hashed_sync_version(conn: &Connection) -> Result<String> {
    let version = get_meta(conn, META_SYNC_VERSION)?.unwrap_or_else(|| "0:none".into());
    Ok(hash_version_id(&version))
}

/// `<counter>:<id>` -> `<counter>:<blake3_hex(id)>` (the header form).
fn hash_version_id(version: &str) -> String {
    let id = version.split_once(':').map(|(_, id)| id).unwrap_or("");
    format!(
        "{}:{}",
        counter_of(version),
        crate::crypto::blake3_hex(id.as_bytes())
    )
}

/// Canonical schema version for the header; falls back to the built-in
/// constant when the meta stamp is missing.
fn canonical_schema_version(conn: &Connection) -> u64 {
    crate::sync_schema::read_schema_version(conn)
        .ok()
        .flatten()
        .unwrap_or(crate::sync_schema::CANONICAL_SCHEMA_VERSION)
        .max(0) as u64
}

/// Publish the snapshot in its encrypted transport form (ADR 04 §1):
/// plain `VACUUM INTO` temp → zstd → AEAD under the content key → atomic
/// rename over `snapshot.db.enc`. Compression is strictly before
/// encryption. Legacy plaintext artifacts are dropped so the container
/// converges on the encrypted form.
///
/// `staging` is an app-private directory for the PLAINTEXT temp: the
/// cloud container must never hold plaintext bytes, not even transiently —
/// the sync provider uploads whatever appears in the container, so a
/// plaintext `VACUUM INTO` temp written there can travel (real-device
/// finding on iOS: bird grabs new container files within seconds). Only
/// the encrypted temp (harmless if uploaded) and the final artifact are
/// written into the container; the encrypted temp's rename stays
/// same-filesystem and therefore atomic.
pub fn publish_snapshot_encrypted(
    conn: &Connection,
    target: &Path,
    staging: &Path,
    crypto: &SyncCrypto,
) -> Result<()> {
    std::fs::create_dir_all(staging)
        .with_context(|| format!("provision staging dir {}", staging.display()))?;
    let enc_target = encrypted_snapshot_name(target);
    // Unique per publish: a fixed name lets two engines (diagnostics, a
    // future second process) sharing a staging dir delete each other's
    // VACUUM output mid-write — the read then races a half-written or
    // zero-extended file and publishes garbage (real-device finding).
    let tmp_plain = staging.join(format!("snapshot-plain-{}.tmp", uuid::Uuid::now_v7()));
    if tmp_plain.exists() {
        std::fs::remove_file(&tmp_plain).context("remove stale temp snapshot")?;
    }
    conn.execute("VACUUM INTO ?1", [tmp_plain.to_string_lossy().as_ref()])
        .context("VACUUM INTO temp snapshot")?;
    let plain_bytes = std::fs::read(&tmp_plain).context("read temp snapshot")?;
    let mut zst = Vec::with_capacity(plain_bytes.len() / 2);
    zstd::stream::copy_encode(&plain_bytes[..], &mut zst, 3).context("zstd compress snapshot")?;
    let (header, salt) = crypto
        .build_header(&hashed_sync_version(conn)?, canonical_schema_version(conn))
        .map_err(anyhow::Error::from)?;
    let payload = sync_crypto::encrypt_snapshot_payload(crypto.current_key(), &salt, &zst)
        .map_err(anyhow::Error::from)?;
    let artifact = sync_crypto::build_artifact(&header, &payload);
    // Unique per publish — same rationale as the staging temp: concurrent
    // engines in one process (or processes sharing the container) must not
    // rename each other's temp away mid-publish.
    let tmp_enc = enc_target.with_extension(format!("tmp-{}", uuid::Uuid::now_v7()));
    std::fs::write(&tmp_enc, &artifact).context("write temp encrypted snapshot")?;
    std::fs::rename(&tmp_enc, &enc_target).context("atomic rename of encrypted snapshot")?;
    // The plaintext temp lived in app-private storage and never traveled.
    let _ = std::fs::remove_file(&tmp_plain);
    Ok(())
}

/// What the local device should do with a remote snapshot.
#[derive(Debug, PartialEq)]
pub enum SyncAction {
    UpToDate,
    Adopt,
    Merge,
}

/// Header-first version compare (ADR 04 §1): decides from the parsed
/// artifact header alone — no decryption, no staging, so idle ticks skip
/// the payload entirely. The local meta keeps the full `<counter>:<device>`
/// form; the header carries `<counter>:<blake3_hex(device)>`, so the local
/// device id is hashed before the equality check. Only the counter orders
/// lineage; a counter tie with a different device hash means divergent
/// snapshots → Merge (the lossless union).
pub fn plan_sync_header(local: &Connection, header: &ArtifactHeader) -> Result<SyncAction> {
    let local_version = get_meta(local, META_SYNC_VERSION)?.unwrap_or_else(|| "0:none".into());
    // The id comes from the LOCAL VERSION STRING, not the device meta: a
    // device that adopted a peer's version id carries the publisher's id in
    // its meta, and that adoption is exactly what must compare equal here.
    let local_id = local_version
        .split_once(':')
        .map(|(_, id)| id)
        .unwrap_or("");
    let local_hash = crate::crypto::blake3_hex(local_id.as_bytes());
    let remote_id = header
        .sync_version
        .split_once(':')
        .map(|(_, id)| id)
        .unwrap_or("");
    let local_counter = counter_of(&local_version);
    let remote_counter = counter_of(&header.sync_version);

    if remote_counter == local_counter && remote_id == local_hash {
        return Ok(SyncAction::UpToDate);
    }
    if remote_counter > local_counter {
        return Ok(SyncAction::Adopt);
    }
    if remote_counter == local_counter {
        return Ok(SyncAction::Merge);
    }
    plan_lower_counter(local, &header.sync_version)
}

/// Verdict for a remote artifact whose lineage counter is BELOW ours.
///
/// A lower counter does not mean older content: the counter only counts a
/// device's own publishes, so a peer that published from a stale view (cloud
/// propagation lag) and then won the provider's file-level conflict leaves a
/// lower-counter artifact carrying rows we never saw. Treating every such
/// artifact as stale stranded those rows while both devices reported
/// up-to-date (the counter-strand failure, ADR 06). The merge is a lossless,
/// idempotent union, so a lower-counter artifact is merged exactly once:
/// `META_LAST_MERGED_REMOTE` remembers the last remote version merged, which
/// keeps idle ticks against an unchanged artifact on the header-only path.
fn plan_lower_counter(local: &Connection, remote_version: &str) -> Result<SyncAction> {
    let last_merged = get_meta(local, META_LAST_MERGED_REMOTE)?;
    if last_merged.as_deref() == Some(remote_version) {
        return Ok(SyncAction::UpToDate);
    }
    Ok(SyncAction::Merge)
}

/// Version compare. Version ids are `<counter>:<device_id>` — unique per
/// publish (a bare counter collides when two devices branch from one base
/// and both mint the same number). Only the counter orders lineage; an id
/// tie means the snapshot was published by us (or already adopted). A lower
/// remote counter merges once (see [`plan_lower_counter`]).
pub fn plan_sync(local: &Connection, remote: &Connection) -> Result<SyncAction> {
    let local_version = get_meta(local, META_SYNC_VERSION)?.unwrap_or_else(|| "0:none".into());
    let remote_version = get_meta(remote, META_SYNC_VERSION)?.unwrap_or_else(|| "0:none".into());

    if remote_version == local_version {
        return Ok(SyncAction::UpToDate);
    }

    let local_counter = counter_of(&local_version);
    let remote_counter = counter_of(&remote_version);

    if remote_counter > local_counter {
        return Ok(SyncAction::Adopt);
    }
    if remote_counter == local_counter {
        return Ok(SyncAction::Merge);
    }
    plan_lower_counter(local, &remote_version)
}

/// Count local rows the remote snapshot does not carry: rows whose primary
/// key is absent remotely, or present only with an OLDER `updated_at`
/// (tombstones included — a newer local `deleted_at` is content too).
///
/// A zero-row merge alone does not prove local == remote: it proves only
/// remote ⊆ local. Adopting the remote id on a strict superset marked the
/// extra local rows as shipped and stranded them (real-device
/// counter-strand finding 2026-08-28). This check supplies the other
/// direction.
///
/// Deliberately one-directional so it cannot ping-pong with rows the local
/// merge legitimately refused: remote FK orphans and remote natural-key
/// twins are remote-only rows and never count here. A local natural-key
/// twin (same natural key, different id) counts as present, because the
/// peer would drop it on merge anyway.
fn local_rows_absent_from_remote(
    local: &Connection,
    remote_path: &Path,
    tables: &[TableSpec],
) -> Result<usize> {
    local.execute(
        "ATTACH DATABASE ?1 AS remote_db",
        [remote_path.to_string_lossy().as_ref()],
    )?;
    let count = || -> Result<usize> {
        let mut total = 0usize;
        for spec in tables {
            let remote_cols: Vec<String> = {
                let mut stmt = local.prepare(&format!(
                    "SELECT name FROM pragma_table_info('{}') WHERE schema = 'remote_db'",
                    spec.name
                ))?;
                stmt.query_map([], |row| row.get::<_, String>(0))?
                    .collect::<std::result::Result<Vec<_>, _>>()?
            };
            // Remote predates the table: nothing to compare against; the
            // peer's merge skips the table too, so it cannot be "unshipped"
            // in any way a republish would fix.
            if remote_cols.is_empty() {
                continue;
            }
            let local_cols = table_columns(local, spec.name)?;
            let has =
                |c: &str| local_cols.iter().any(|x| x == c) && remote_cols.iter().any(|x| x == c);
            // Same instant-based LWW compare as the merge (strict `>` there,
            // so a tie keeps the peer's row and counts as present here).
            let freshness = if spec.mutable && has("updated_at") {
                " AND COALESCE(julianday(r.updated_at), 0.0) >= \
                 COALESCE(julianday(m.updated_at), 0.0)"
            } else {
                ""
            };
            let natural = spec
                .natural_key
                .map(|nk| {
                    let cols: Vec<&str> = nk.split(',').map(str::trim).collect();
                    if cols.iter().all(|c| has(c)) {
                        let eqs = cols
                            .iter()
                            .map(|c| format!("r.{c} = m.{c}"))
                            .collect::<Vec<_>>()
                            .join(" AND ");
                        format!(
                            " OR EXISTS (SELECT 1 FROM remote_db.{name} r WHERE {eqs})",
                            name = spec.name
                        )
                    } else {
                        String::new()
                    }
                })
                .unwrap_or_default();
            // Device-local rows never ship, so they are never "missing".
            let exchange = spec
                .exchange_filter
                .map(|f| format!("({}) AND ", f("m", "main")))
                .unwrap_or_default();
            let n: i64 = local.query_row(
                &format!(
                    "SELECT COUNT(*) FROM main.{name} m WHERE {exchange}NOT ( \
                     EXISTS (SELECT 1 FROM remote_db.{name} r \
                             WHERE r.{pk} = m.{pk}{freshness}){natural})",
                    name = spec.name,
                    pk = spec.pk
                ),
                [],
                |row| row.get(0),
            )?;
            if n > 0 {
                tracing::info!(
                    table = spec.name,
                    rows = n,
                    "local rows missing from the remote snapshot"
                );
            }
            total += n.max(0) as usize;
        }
        Ok(total)
    };
    let result = count();
    let _ = local.execute("DETACH DATABASE remote_db", []);
    result
}

/// Wall-clock marker for the meta table's own `updated_at` (never merged, so
/// the compact unix form is fine despite what an RFC3339 name would suggest).
fn now_unix_marker() -> String {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| format!("unix:{}", d.as_secs()))
        .unwrap_or_else(|_| "unknown".to_string())
}

fn counter_of(version: &str) -> u64 {
    version
        .split(':')
        .next()
        .and_then(|c| c.parse().ok())
        .unwrap_or(0)
}

pub fn get_meta(conn: &Connection, key: &str) -> Result<Option<String>> {
    let mut stmt = conn.prepare("SELECT value FROM meta WHERE key = ?1")?;
    let mut rows = stmt.query([key])?;
    Ok(rows.next()?.map(|r| r.get::<_, String>(0)).transpose()?)
}

pub fn set_meta(conn: &Connection, key: &str, value: &str) -> Result<()> {
    conn.execute(
        "INSERT INTO meta(key, value, updated_at) VALUES(?1, ?2, ?3)
         ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at",
        rusqlite::params![key, value, now_unix_marker()],
    )?;
    Ok(())
}

fn table_columns(conn: &Connection, table: &str) -> Result<Vec<String>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let cols = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if cols.is_empty() {
        bail!("table {table} has no columns (missing?)");
    }
    Ok(cols)
}

/// Mini-schema mirroring production shapes + sync columns (shared by tests
/// and the column-intersection test module).
#[cfg(test)]
const SCHEMA_SQL: &str = r#"
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE conversations (
    id TEXT PRIMARY KEY, title TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, deleted_at TEXT);
CREATE TABLE messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    sender_type TEXT NOT NULL, content TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, deleted_at TEXT);
CREATE TABLE files (
    id TEXT PRIMARY KEY, file_name TEXT NOT NULL, content_hash TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, deleted_at TEXT);
CREATE TABLE message_attachments (
    id TEXT PRIMARY KEY,
    message_id TEXT NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
    attachment_id TEXT NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    UNIQUE(message_id, attachment_id));
"#;

/// Mini merge registry for tests.
#[cfg(test)]
const TEST_TABLES: &[TableSpec] = &[
    t("conversations"),
    t("files"),
    t("messages"),
    immut("message_attachments"),
];

/// What one `sync_now` pass did.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SyncOutcome {
    pub action: String,
    pub rows_merged: usize,
    pub republished: bool,
}

/// Drives [`merge_remote`]/[`publish_snapshot`]/[`plan_sync`] against a live
/// database file through a dedicated side connection (the app's own async
/// pool keeps running; WAL allows the mix).
///
/// - **publish**: `VACUUM INTO` temp + atomic rename; the version id bumps
///   only when another connection committed since the last publish (dirty
///   detection via `PRAGMA data_version`).
/// - **sync_now**: merge is the only mutating path (adopt collapses into
///   merge - same result for a clean local, no file swap under the live
///   pool). An empty merge report means the local content already equals the
///   remote, so the local version id adopts the remote id and two devices
///   converge instead of ping-ponging counters. A non-empty merge mints a
///   fresh version and republishes. When the remote is already up to date,
///   pending local writes still ship via a throttled flush (`maybe_flush`),
///   so timer-driven ticks both pull and push without fixed-cadence churn.
pub struct SyncEngine {
    conn: Connection,
    cloud_dir: PathBuf,
    /// App-private staging directory for decrypted remote snapshots —
    /// never the shared OS temp dir: per-user temp is readable by
    /// same-user processes and swept by backup/forensic scans, which would
    /// undercut the threat model transport encryption exists to close
    /// (ADR 04 §1).
    cache_dir: PathBuf,
    /// Transport encryption state (ADR 04). `None` keeps the legacy
    /// plaintext `.zst` artifacts — a debug-only staging mode now that
    /// release wiring always encrypts.
    crypto: Option<SyncCrypto>,
    tables: &'static [TableSpec],
    /// `PRAGMA data_version` observed at the last publish (or adoption).
    /// `None` until this process publishes/adopts; `None` makes
    /// [`Self::dirty_since_last_publish`] report dirty so the first mint of
    /// a real version id (`0:local` -> `<counter>:<device>`) always happens.
    last_published_data_version: Option<i64>,
    /// `PRAGMA data_version` captured at construction and refreshed at each
    /// publish. Pool commits since then mean unshipped local writes.
    pool_baseline_data_version: i64,
    /// Wall-clock guard for tick-driven flushes so an idle app never
    /// republishes more often than this interval. Exit-time publishes bypass
    /// it. Defaults to [`PUBLISH_MIN_INTERVAL`]; tests shrink it to zero.
    min_publish_interval: std::time::Duration,
    /// Instant of the last publish; `None` until this process publishes.
    last_publish_at: Option<std::time::Instant>,
    /// Armed at construction when the previous process may have died with
    /// unshipped writes (no clean-exit marker); consumed by the first
    /// `maybe_flush`, which then forces a publish regardless of the pool
    /// baseline.
    force_first_flush: bool,
    /// Age threshold for [`sweep_stale_staged`]; tests shrink it to zero.
    staged_max_age: std::time::Duration,
    /// Collision copies this process could not absorb (wrong key, not
    /// downloaded yet), so the warning is logged once per copy, not on
    /// every pass.
    unabsorbable_copies: std::collections::HashSet<String>,
    /// Test hook run between the encrypted header probe and the full
    /// artifact read, to simulate the provider swapping file versions.
    #[cfg(test)]
    after_header_probe: Option<Box<dyn FnMut() + Send>>,
}
/// Meta key recording whether the previous process ended with a successful
/// publish (diagnostic only; the forced-flush decision uses
/// [`META_SHIPPED_ROW_WATERMARK`]).
const META_CLEAN_EXIT: &str = "sync_clean_exit";
/// Meta key carrying the row watermark of the last publish; a fresh engine
/// arms a forced flush when the current watermark differs (audit F2 —
/// data_version is unusable for this: fresh WAL connections don't observe
/// prior processes' commits). Value format is opaque ([`row_watermark`]).
const META_SHIPPED_ROW_WATERMARK: &str = "sync_shipped_row_watermark";
/// Meta key carrying the remote version (header form in encrypted mode) of
/// the last artifact this device merged; a lower-counter artifact is merged
/// only when it differs from this (see [`plan_lower_counter`]).
const META_LAST_MERGED_REMOTE: &str = "sync_last_merged_remote";

/// Modulus for the watermark's stamp sum: keeps every per-row term below
/// 2^30 so SQLite's 64-bit integer SUM cannot overflow at any realistic
/// row count, while two different edits colliding stays negligible.
const WATERMARK_MODULUS: i64 = 1_000_000_007;

/// Change detector over the registry's live rows: `<count>:<sum>` where
/// `sum` adds every live row's `updated_at` as integer Unix milliseconds
/// (reduced modulo [`WATERMARK_MODULUS`]).
///
/// The merge path compares timestamps via `julianday()` because desktop
/// (`+00:00` suffix, variable fraction width) and iOS (`Z` suffix) stamp
/// shapes do not order lexicographically across devices; the previous
/// raw-string `MAX(updated_at)` watermark inherited exactly that flaw —
/// under cross-device clock skew, a new or edited row whose stamp sorts
/// below the current max moved nothing and stranded as "shipped", even
/// across engine restarts and manual passes (audit 2026-08-28, M1).
///
/// Count catches inserts and soft-deletes independent of stamps; the sum
/// catches any edit because an edit always advances that row's stamp. The
/// sum is exact integer milliseconds: the previous float sum of julianday
/// DAYS printed with three decimals resolved only 0.001 day (86.4 s), so
/// an edit landing within about a minute of the row's previous stamp — a
/// streaming reply finishing after a mid-stream publish — left the
/// watermark unchanged and stranded as "shipped" across restarts.
/// Unparseable stamps contribute 0, as in the merge's LWW compare. A
/// watermark stored by an older engine simply mismatches once, arming one
/// idempotent republish on the first pass after the upgrade.
fn row_watermark(conn: &Connection, tables: &[TableSpec]) -> String {
    let mut count: u64 = 0;
    let mut sum: i64 = 0;
    for spec in tables {
        let Ok((rows, stamped)) = conn.query_row(
            &format!(
                "SELECT COUNT(*), COALESCE(SUM( \
                 COALESCE(CAST(ROUND((julianday(updated_at) - 2440587.5) * 86400000.0) \
                 AS INTEGER), 0) % {WATERMARK_MODULUS}), 0) \
                 FROM {} WHERE deleted_at IS NULL",
                spec.name
            ),
            [],
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?)),
        ) else {
            continue;
        };
        count += rows.max(0) as u64;
        sum = (sum + stamped.rem_euclid(WATERMARK_MODULUS)) % WATERMARK_MODULUS;
    }
    format!("{count}:{sum}")
}

/// Minimum wall-clock spacing between tick-driven publishes. Each publish is
/// a full `VACUUM INTO` of the database plus a cloud upload, so an idle or
/// lightly-used app must not republish on every timer tick.
///
/// Deliberately shorter than the hosts' 5-minute tick: `last_publish_at` is
/// stamped when a publish *finishes*, so with throttle == tick the next tick
/// always saw `elapsed = tick - pass_duration < throttle` and skipped,
/// doubling the effective ship cadence to 10 minutes. The slack absorbs the
/// pass duration plus timer jitter.
pub const PUBLISH_MIN_INTERVAL: std::time::Duration = std::time::Duration::from_secs(5 * 60 - 30);

/// Age at which leftover staging files in the cache dir become sweepable
/// (audit 2026-08-28, low): a crashed pass can leave decrypted snapshots
/// behind because per-pass cleanup is best-effort. Only files older than
/// this are touched, so a concurrent pass in another process is never
/// sabotaged. Tests shrink this to zero.
const STALE_STAGED_AGE: std::time::Duration = std::time::Duration::from_secs(24 * 60 * 60);

/// File-name prefixes this engine's staging paths use inside the cache
/// dir: decrypted remote snapshots (`chatshell-staged-*` / the legacy
/// `chatshell-snapshot-*`) and publish-time plaintext temps
/// (`snapshot-plain-*`).
const STAGED_PREFIXES: [&str; 3] = [
    "chatshell-staged-",
    "chatshell-snapshot-",
    "snapshot-plain-",
];

/// Best-effort removal of staging leftovers older than `max_age`. Failures
/// are ignored: the sweep is hygiene, never a pass precondition.
fn sweep_stale_staged(cache_dir: &Path, max_age: std::time::Duration) {
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else {
            continue;
        };
        if !STAGED_PREFIXES.iter().any(|p| name.starts_with(p)) {
            continue;
        }
        let stale = entry
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|modified| modified.elapsed().ok())
            .is_some_and(|age| age >= max_age);
        if stale {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// Placeholder version id before a device mints its first real version.
const INITIAL_VERSION: &str = "0:local";

impl SyncEngine {
    /// Open a side connection against the live database and validate the
    /// production registry. The cloud directory must already exist (the
    /// device that owns the iCloud container provisions it).
    pub fn new(
        db_path: &Path,
        cloud_dir: PathBuf,
        cache_dir: PathBuf,
        crypto: Option<SyncCrypto>,
    ) -> Result<Self> {
        Self::new_with_tables(
            db_path,
            cloud_dir,
            cache_dir,
            crypto,
            PRODUCTION_MERGE_TABLES,
        )
    }

    /// Same as [`SyncEngine::new`] with an explicit table registry (tests,
    /// schema variants).
    pub fn new_with_tables(
        db_path: &Path,
        cloud_dir: PathBuf,
        cache_dir: PathBuf,
        crypto: Option<SyncCrypto>,
        tables: &'static [TableSpec],
    ) -> Result<Self> {
        let conn = Connection::open(db_path)
            .with_context(|| format!("open sync connection {}", db_path.display()))?;
        conn.busy_timeout(std::time::Duration::from_secs(5))?;
        let pool_baseline_data_version =
            conn.query_row("PRAGMA data_version", [], |row| row.get::<_, i64>(0))?;
        let mut engine = Self {
            conn,
            cloud_dir,
            cache_dir,
            crypto,
            tables,
            last_published_data_version: None,
            pool_baseline_data_version,
            min_publish_interval: PUBLISH_MIN_INTERVAL,
            last_publish_at: None,
            force_first_flush: false,
            staged_max_age: STALE_STAGED_AGE,
            unabsorbable_copies: std::collections::HashSet::new(),
            #[cfg(test)]
            after_header_probe: None,
        };
        engine.ensure_device_id()?;
        // Cross-process unshipped-write detection (audit F2, fixed
        // 2026-08-27): `PRAGMA data_version` cannot serve here — a fresh
        // WAL connection does not observe prior processes' commits (the
        // header change counter only advances at checkpoints; verified
        // empirically). Instead every publish persists a row-timestamp
        // watermark (max updated_at over the registry); a fresh engine
        // arms one forced flush when the current watermark is newer than
        // the shipped one — some row changed that no publish carried.
        // This replaces the old clean-exit marker, which missed the
        // "published cleanly, THEN wrote while the engine was gone" case
        // (confirmed live twice in real-device testing).
        let shipped = get_meta(&engine.conn, META_SHIPPED_ROW_WATERMARK)?;
        let watermark = row_watermark(&engine.conn, engine.tables);
        engine.force_first_flush = engine.current_version() != INITIAL_VERSION
            && shipped.as_deref().is_none_or(|seen| seen != watermark);
        set_meta(&engine.conn, META_CLEAN_EXIT, "0")?;
        sweep_stale_staged(&engine.cache_dir, engine.staged_max_age);
        validate_registry(&engine.conn, engine.tables)
            .context("sync registry validation against live schema")?;
        Ok(engine)
    }

    /// Access the underlying connection (tests, meta inspection).
    pub fn connection(&self) -> &Connection {
        &self.conn
    }

    pub fn cloud_dir(&self) -> &Path {
        &self.cloud_dir
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Transport-encryption state, when this engine encrypts (ADR 04).
    /// Platforms read the (possibly slot-refreshed) chain back from here
    /// to persist their cache after passes.
    pub fn crypto(&self) -> Option<&SyncCrypto> {
        self.crypto.as_ref()
    }

    fn ensure_device_id(&mut self) -> Result<()> {
        if get_meta(&self.conn, META_DEVICE_ID)?.is_none() {
            let id = uuid::Uuid::now_v7().to_string();
            set_meta(&self.conn, META_DEVICE_ID, &id)?;
        }
        if get_meta(&self.conn, META_SYNC_VERSION)?.is_none() {
            set_meta(&self.conn, META_SYNC_VERSION, INITIAL_VERSION)?;
        }
        Ok(())
    }

    fn device_id(&self) -> String {
        get_meta(&self.conn, META_DEVICE_ID)
            .ok()
            .flatten()
            .unwrap_or_else(|| "unknown".to_string())
    }

    fn current_version(&self) -> String {
        get_meta(&self.conn, META_SYNC_VERSION)
            .ok()
            .flatten()
            .unwrap_or_else(|| INITIAL_VERSION.to_string())
    }

    fn data_version(&self) -> Result<i64> {
        Ok(self
            .conn
            .query_row("PRAGMA data_version", [], |row| row.get::<_, i64>(0))?)
    }

    fn snapshot_path(&self) -> PathBuf {
        self.cloud_dir.join(SNAPSHOT_FILE)
    }

    /// True when another connection committed since the last publish.
    fn dirty_since_last_publish(&self) -> Result<bool> {
        match self.last_published_data_version {
            None => Ok(true),
            Some(seen) => Ok(self.data_version()? != seen),
        }
    }

    /// Publish the current database state to the cloud dir. Bumps the
    /// version id only when the database changed since the last publish;
    /// otherwise the snapshot is republished under the same id. Unthrottled:
    /// used for exit/background flushes where terminal state must land.
    pub fn publish(&mut self) -> Result<()> {
        self.publish_inner(false)
    }

    /// Manual escape hatch: publish unconditionally WITH a version bump,
    /// even when the engine believes everything is up-to-date. The lineage
    /// counter is the only merge ordering signal, and it can lie under
    /// concurrent publishers (real-device counter-strand finding
    /// 2026-08-28: a peer's rows became "stale remote" forever while every
    /// pass reported up-to-date). A forced bump re-ships this device's full
    /// state so stranded peers see it as newer. No data is destroyed — the
    /// merge is the same lossless union as every other publish.
    pub fn force_publish(&mut self) -> Result<()> {
        self.publish_inner(true)
    }

    fn publish_inner(&mut self, force_bump: bool) -> Result<()> {
        if force_bump || self.dirty_since_last_publish()? {
            let counter = self
                .current_version()
                .split(':')
                .next()
                .and_then(|c| c.parse::<u64>().ok())
                .unwrap_or(0);
            let new_version = format!("{}:{}", counter + 1, self.device_id());
            set_meta(&self.conn, META_SYNC_VERSION, &new_version)?;
        }
        // Capture the row watermark BEFORE serializing the snapshot
        // (real-device finding 2026-08-28 #4: capturing it after meant a
        // write racing the serialization advanced the watermark past rows
        // the snapshot did NOT contain — `shipped == local` forever, rows
        // stranded until a later unrelated publish). The pre-read can only
        // err the other way: a racy write lands IN the snapshot while the
        // watermark says unshipped, and the next pass republishes once —
        // idempotent, never lossy.
        let shipped_watermark = row_watermark(&self.conn, self.tables);
        match self.crypto.as_ref() {
            Some(crypto) => publish_snapshot_encrypted(
                &self.conn,
                &self.snapshot_path(),
                &self.cache_dir,
                crypto,
            )?,
            None => {
                publish_snapshot_compressed(&self.conn, &self.snapshot_path(), &self.cache_dir)?
            }
        }
        let seen = self.data_version()?;
        self.last_published_data_version = Some(seen);
        self.pool_baseline_data_version = seen;
        self.last_publish_at = Some(std::time::Instant::now());
        // Any successful publish ships everything this process knew about;
        // the construction-time suspicion is resolved either way. Persist
        // the shipped data_version so the NEXT engine process can detect
        // writes committed after this publish (audit F2).
        self.force_first_flush = false;
        set_meta(&self.conn, META_CLEAN_EXIT, "1")?;
        set_meta(&self.conn, META_SHIPPED_ROW_WATERMARK, &shipped_watermark)?;
        Ok(())
    }

    /// True when the app pool committed since this process last published
    /// (or since construction, if it has not published yet). The placeholder
    /// version [`INITIAL_VERSION`] means this device never minted a real
    /// version - the published-initial / adopt paths own that first
    /// transition, so a tick flush stays out of their way.
    fn pool_has_unshipped_writes(&self) -> Result<bool> {
        if self.current_version() == INITIAL_VERSION {
            return Ok(false);
        }
        Ok(self.data_version()? != self.pool_baseline_data_version)
    }

    /// True when rows exist that no publish carried: the live row
    /// watermark differs from the shipped one (real-device finding
    /// 2026-08-28 #4/#6). Unlike `pool_has_unshipped_writes` this sees
    /// commits from ANY connection — including the engine's own and
    /// same-session writes that `data_version` baselines absorbed — so a
    /// pass can never strand local rows as "shipped".
    fn unshipped_by_watermark(&self) -> Result<bool> {
        if self.current_version() == INITIAL_VERSION {
            return Ok(false);
        }
        let shipped = get_meta(&self.conn, META_SHIPPED_ROW_WATERMARK)?;
        Ok(shipped.as_deref() != Some(row_watermark(&self.conn, self.tables).as_str()))
    }

    /// Throttled flush for timer-driven ticks; `manual` (a user-triggered
    /// pass) bypasses the interval so same-session writes ship immediately.
    /// Returns true when a snapshot was published.
    fn maybe_flush(&mut self, manual: bool) -> Result<bool> {
        // Armed at construction: the previous process may have died with
        // unshipped writes that the pool baseline cannot see. Consume the
        // flag once and force the publish (bypassing the throttle - this is
        // the startup pass, before any publish in this process).
        if self.force_first_flush {
            self.force_first_flush = false;
            self.publish_inner(true)?;
            return Ok(true);
        }
        if !self.pool_has_unshipped_writes()? && !self.unshipped_by_watermark()? {
            return Ok(false);
        }
        if !manual
            && let Some(at) = self.last_publish_at
            && at.elapsed() < self.min_publish_interval
        {
            return Ok(false);
        }
        // Forced bump: the DB may carry an id just adopted from the remote
        // while content has moved on - publishing under an unchanged id
        // would make peers treat the new rows as already-synced.
        self.publish_inner(true)?;
        Ok(true)
    }

    /// The UpToDate tail: nothing to pull, but local writes since the last
    /// publish must still ship (throttled for ticks, immediate when
    /// `manual` — see `maybe_flush`).
    fn up_to_date_tail(&mut self, manual: bool) -> Result<SyncOutcome> {
        let flushed = self.maybe_flush(manual)?;
        Ok(SyncOutcome {
            action: if flushed { "flushed" } else { "up-to-date" }.into(),
            rows_merged: 0,
            republished: flushed,
        })
    }
}

impl SyncEngine {
    /// One scheduled pass: merge remote changes, then republish when
    /// needed. Tick-driven flushes honor the publish throttle.
    pub fn sync_now(&mut self) -> Result<SyncOutcome> {
        self.sync_now_inner(false)
    }

    /// One user-triggered pass (Settings → Sync Now): identical to
    /// [`SyncEngine::sync_now`] except the flush ignores the publish
    /// throttle — a manual pass must ship same-session writes immediately
    /// (real-device finding 2026-08-28 #6: writes only ever shipped on
    /// relaunch).
    pub fn sync_now_manual(&mut self) -> Result<SyncOutcome> {
        self.sync_now_inner(true)
    }

    fn sync_now_inner(&mut self, manual: bool) -> Result<SyncOutcome> {
        if self.crypto.is_some() {
            // Absorb collision copies first: their rows join the local
            // union, so the pass below publishes them under the real name
            // (the watermark / local-ahead checks see the new rows).
            let absorbed = self.absorb_collision_copies();
            let mut outcome = self.sync_now_encrypted(manual)?;
            outcome.rows_merged += absorbed;
            return Ok(outcome);
        }
        let staged = self.stage_remote_snapshot()?;
        match staged {
            Some((snapshot, is_temp)) => {
                let result = self.sync_against(&snapshot, manual);
                if is_temp {
                    let _ = std::fs::remove_file(&snapshot);
                }
                result
            }
            None => {
                // First run on this device: publish so the other side
                // can see us.
                self.publish()?;
                Ok(SyncOutcome {
                    action: "published-initial".into(),
                    ..Default::default()
                })
            }
        }
    }

    /// Merge every decryptable collision copy in the cloud dir into the
    /// local database and delete it. The merge is the same lossless union
    /// as any pass; the rows then ship in this pass's publish. Copies that
    /// cannot be read or decrypted (not downloaded yet, another key) stay
    /// in place and are retried next pass. Returns the rows merged.
    fn absorb_collision_copies(&mut self) -> usize {
        let Ok(entries) = std::fs::read_dir(&self.cloud_dir) else {
            return 0;
        };
        let mut copies: Vec<PathBuf> = entries
            .flatten()
            .filter(|e| e.file_name().to_str().is_some_and(is_collision_copy_name))
            .map(|e| e.path())
            .collect();
        copies.sort();
        let mut total = 0;
        for copy in copies {
            let name = copy
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            match self.absorb_collision_copy(&copy) {
                Ok(rows) => {
                    self.unabsorbable_copies.remove(&name);
                    tracing::info!(copy = %name, rows, "absorbed a sync artifact collision copy");
                    total += rows;
                }
                Err(err) => {
                    if self.unabsorbable_copies.insert(name.clone()) {
                        tracing::warn!(
                            copy = %name,
                            "sync artifact collision copy not absorbed yet: {err:#}"
                        );
                    }
                }
            }
        }
        total
    }

    fn absorb_collision_copy(&mut self, copy: &Path) -> Result<usize> {
        let (staged, _) = self.stage_encrypted(copy)?;
        let merged = merge_remote(&self.conn, &staged, self.tables);
        let _ = std::fs::remove_file(&staged);
        let report = merged?;
        std::fs::remove_file(copy)
            .with_context(|| format!("remove absorbed copy {}", copy.display()))?;
        Ok(report.total_inserted() + report.total_updated())
    }

    fn sync_now_encrypted(&mut self, manual: bool) -> Result<SyncOutcome> {
        let enc = encrypted_snapshot_name(&self.snapshot_path());
        if !enc.exists() {
            // First run in this cloud dir: publish so the other side
            // can see us.
            self.publish()?;
            return Ok(SyncOutcome {
                action: "published-initial".into(),
                ..Default::default()
            });
        }
        let header = sync_crypto::read_artifact_header(&enc).map_err(anyhow::Error::from)?;
        if let Some(crypto) = self.crypto.as_mut() {
            crypto.adopt_slot_from(&header);
        }
        let action = plan_sync_header(&self.conn, &header)?;
        match action {
            SyncAction::UpToDate => self.up_to_date_tail(manual),
            SyncAction::Adopt | SyncAction::Merge => {
                // The header probe and the full read are two opens of
                // a file the cloud provider replaces in place. When it
                // swaps versions in between (two devices published
                // from the same base and the provider is resolving the
                // conflict), the payload belongs to a different
                // artifact than the probed header. Planning and the
                // merged-remote marker must follow the header of the
                // bytes actually decrypted: recording the probed
                // header after merging other content marked a peer's
                // artifact as merged while its rows never arrived, so
                // every later pass skipped it (real-device finding
                // 2026-11-13: an iOS conversation stranded this way).
                #[cfg(test)]
                if let Some(hook) = self.after_header_probe.as_mut() {
                    hook();
                }
                let (staged, staged_header) = self.stage_encrypted(&enc)?;
                let outcome = if staged_header == header {
                    self.merge_against_staged(&staged, Some(&header), action, manual)
                } else {
                    tracing::warn!(
                        probed = %header.sync_version,
                        read = %staged_header.sync_version,
                        "cloud artifact changed between the header probe and \
                         the full read; planning from the bytes read"
                    );
                    if let Some(crypto) = self.crypto.as_mut() {
                        crypto.adopt_slot_from(&staged_header);
                    }
                    match plan_sync_header(&self.conn, &staged_header) {
                        Ok(SyncAction::UpToDate) => self.up_to_date_tail(manual),
                        Ok(action) => {
                            self.merge_against_staged(&staged, Some(&staged_header), action, manual)
                        }
                        Err(err) => Err(err),
                    }
                };
                let _ = std::fs::remove_file(&staged);
                outcome
            }
        }
    }

    /// Decrypt + decompress the encrypted artifact into the app-private
    /// cache dir (never the OS temp dir). Returns the staged path together
    /// with the header parsed from the SAME bytes that were decrypted. The
    /// staged file is removed by the caller after the pass.
    fn stage_encrypted(&self, enc: &Path) -> Result<(PathBuf, ArtifactHeader)> {
        let Some(crypto) = self.crypto.as_ref() else {
            bail!("stage_encrypted without crypto state");
        };
        let bytes = std::fs::read(enc).context("read encrypted artifact")?;
        let (parsed, payload) = sync_crypto::split_artifact(&bytes).map_err(anyhow::Error::from)?;
        let zst = sync_crypto::decrypt_snapshot_payload(
            crypto.current_key(),
            &parsed.payload_salt,
            payload,
        )
        .map_err(anyhow::Error::from)?;
        std::fs::create_dir_all(&self.cache_dir)
            .with_context(|| format!("provision cache dir {}", self.cache_dir.display()))?;
        let plain = self.cache_dir.join(format!(
            "chatshell-staged-{}-{}.db",
            std::process::id(),
            uuid::Uuid::now_v7()
        ));
        let mut out = std::fs::File::create(&plain)
            .with_context(|| format!("create staged snapshot {}", plain.display()))?;
        zstd::stream::copy_decode(&zst[..], &mut out)
            .with_context(|| format!("zstd decompress into {}", plain.display()))?;
        Ok((plain, parsed))
    }

    /// Resolve the cloud artifact to a readable plain SQLite path. Prefers
    /// the compressed `snapshot.db.zst`; falls back to a legacy uncompressed
    /// `snapshot.db`. Decompressed copies land in the app-private cache dir
    /// (never the OS temp dir, ADR 04 §1) and are flagged so the caller
    /// removes them after the pass. `None` = no snapshot in the cloud dir
    /// yet. Debug/staging path — the encrypted transport plans from the
    /// header instead and stages via [`Self::stage_encrypted`].
    fn stage_remote_snapshot(&self) -> Result<Option<(PathBuf, bool)>> {
        let zst = compressed_snapshot_name(&self.snapshot_path());
        if zst.exists() {
            let plain = self.cache_dir.join(format!(
                "chatshell-snapshot-{}-{}.db",
                std::process::id(),
                uuid::Uuid::now_v7()
            ));
            std::fs::create_dir_all(&self.cache_dir).ok();
            decompress_file_zst(&zst, &plain)?;
            Ok(Some((plain, true)))
        } else if self.snapshot_path().exists() {
            Ok(Some((self.snapshot_path(), false)))
        } else {
            Ok(None)
        }
    }

    fn sync_against(&mut self, snapshot: &Path, manual: bool) -> Result<SyncOutcome> {
        let remote = Connection::open(snapshot)?;
        let action = plan_sync(&self.conn, &remote)?;
        drop(remote);

        match action {
            SyncAction::UpToDate => self.up_to_date_tail(manual),
            SyncAction::Adopt | SyncAction::Merge => {
                self.merge_against_staged(snapshot, None, action, manual)
            }
        }
    }

    /// Adopt/Merge tail over an already-staged plaintext snapshot. In
    /// encrypted mode `header` is the parsed remote header and the staged
    /// DB's meta `sync_version` is asserted against it: a mismatch (bug,
    /// torn write) degrades to Merge — the lossless union — with a warning,
    /// never silence, because the post-merge version arithmetic below reads
    /// the meta value and a quiet disagreement would skew it (ADR 04 §1).
    fn merge_against_staged(
        &mut self,
        snapshot: &Path,
        header: Option<&ArtifactHeader>,
        _action: SyncAction,
        manual: bool,
    ) -> Result<SyncOutcome> {
        if let Some(header) = header {
            let staged = Connection::open(snapshot).ok();
            let staged_version = staged
                .as_ref()
                .and_then(|c| get_meta(c, META_SYNC_VERSION).ok().flatten())
                .unwrap_or_default();
            let staged_device = staged
                .as_ref()
                .and_then(|c| get_meta(c, META_DEVICE_ID).ok().flatten())
                .unwrap_or_default();
            // Publishers hash the version-string id (see
            // `hashed_sync_version`); builds before that fix hashed their
            // own `device_id` meta, which still describes the same bytes.
            let legacy_form = format!(
                "{}:{}",
                counter_of(&staged_version),
                crate::crypto::blake3_hex(staged_device.as_bytes())
            );
            if header.sync_version != hash_version_id(&staged_version)
                && header.sync_version != legacy_form
            {
                tracing::warn!(
                    staged = %staged_version,
                    header = %header.sync_version,
                    "staged snapshot meta disagrees with the artifact header; \
                     merging losslessly (never silently)"
                );
            }
        }
        // Both verdicts share this body: adopt collapses into merge — the
        // same lossless union a degraded Merge needs.
        let report = merge_remote(&self.conn, snapshot, self.tables)?;
        let rows_merged = report.total_inserted() + report.total_updated();
        let remote_version = Connection::open(snapshot)
            .ok()
            .and_then(|c| get_meta(&c, META_SYNC_VERSION).ok().flatten())
            .unwrap_or_else(|| "0:none".to_string());
        // Remember what was merged, in the same form the planner compares
        // (header form when encrypted), so a lower-counter artifact is
        // merged once rather than on every tick.
        let merged_marker = header
            .map(|h| h.sync_version.clone())
            .unwrap_or_else(|| remote_version.clone());
        set_meta(&self.conn, META_LAST_MERGED_REMOTE, &merged_marker)?;
        // A zero-row merge proves only remote ⊆ local; local may still hold
        // rows the snapshot lacks (a peer published from a stale view, or
        // the snapshot outranks us by counter alone).
        let local_ahead = rows_merged == 0
            && local_rows_absent_from_remote(&self.conn, snapshot, self.tables)? > 0;

        if rows_merged == 0 && !local_ahead {
            // Content already equal: adopt the remote version id and
            // converge - republishing under a new id would ping-pong.
            // Both directions are checked (nothing merged in, nothing
            // local missing remotely), so every local row IS shipped: mark
            // the watermark accordingly or the unshipped-rows heal would
            // republish on the next pass.
            // `pool_baseline_data_version` is intentionally NOT refreshed
            // here: pool writes since construction are still unshipped and
            // must stay detectable below.
            set_meta(&self.conn, META_SYNC_VERSION, &remote_version)?;
            set_meta(
                &self.conn,
                META_SHIPPED_ROW_WATERMARK,
                &row_watermark(&self.conn, self.tables),
            )?;
            let seen = self.data_version()?;
            self.last_published_data_version = Some(seen);
            // Adoption alone must not strand local writes made while
            // the app was running (e.g. a conversation created since
            // the last publish): ship them via the (possibly unthrottled)
            // flush.
            let flushed = self.maybe_flush(manual)?;
            Ok(SyncOutcome {
                action: if flushed { "flushed" } else { "converged" }.into(),
                rows_merged: 0,
                republished: flushed,
            })
        } else {
            // Fresh local state (rows merged in, or local rows the remote
            // lacks): mint a version above both lineages and publish it, so
            // every peer sees a strictly newer artifact carrying the union.
            let local_counter = self
                .current_version()
                .split(':')
                .next()
                .and_then(|c| c.parse::<u64>().ok())
                .unwrap_or(0);
            let remote_counter = remote_version
                .split(':')
                .next()
                .and_then(|c| c.parse::<u64>().ok())
                .unwrap_or(0);
            let new_version = format!(
                "{}:{}",
                local_counter.max(remote_counter) + 1,
                self.device_id()
            );
            set_meta(&self.conn, META_SYNC_VERSION, &new_version)?;
            // The mint above IS the version bump; mark the current state
            // as published-so-far so publish() republishes under THIS id
            // instead of bumping a second time (audit F4: a fresh process
            // merged once and shipped +2 counters).
            let seen = self.data_version()?;
            self.last_published_data_version = Some(seen);
            self.publish()?;
            Ok(SyncOutcome {
                action: if rows_merged > 0 {
                    "merged"
                } else {
                    "republished-ahead"
                }
                .into(),
                rows_merged,
                republished: true,
            })
        }
    }
}

#[cfg(test)]
mod engine_tests {
    use super::*;

    const ENGINE_SCHEMA: &str = r#"
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE conversations (
    id TEXT PRIMARY KEY, title TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, deleted_at TEXT);
"#;
    const ENGINE_TABLES: &[TableSpec] = &[t("conversations")];

    fn seed(path: &Path, id: &str, title: &str) -> Connection {
        let conn = Connection::open(path).unwrap();
        conn.execute_batch(ENGINE_SCHEMA).unwrap();
        conn.execute(
            "INSERT INTO conversations(id, title, created_at, updated_at)
             VALUES(?1, ?2, '2026-08-21T10:00:00+00:00', '2026-08-21T10:00:00+00:00')",
            rusqlite::params![id, title],
        )
        .unwrap();
        conn
    }

    fn dir(_tag: &str) -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    /// Plaintext (debug-staging) engine: no content key, legacy `.zst`
    /// artifacts, staged under the test space's own cache dir.
    fn plain_engine(db: &Path, cloud: PathBuf, cache: PathBuf) -> SyncEngine {
        SyncEngine::new_with_tables(db, cloud, cache, None, ENGINE_TABLES).unwrap()
    }

    /// The counter-strand failure mode (real-device finding 2026-08-28): a
    /// device whose rows were outranked by a peer's higher lineage counter
    /// used to adopt the peer's id on the zero-row merge and report
    /// up-to-date forever, needing the manual `force_publish`. The
    /// superset check now heals it on the very next ordinary pass.
    #[test]
    fn outranked_rows_self_heal_without_force_publish() {
        let space = dir("force-publish");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        // A publishes; B pulls and converges.
        seed(&a_path, "a1", "from A");
        let mut a = plain_engine(&a_path, cloud.clone(), space.path().join("cache-a"));
        a.sync_now().unwrap();
        seed(&b_path, "a1", "from A");
        let mut b = plain_engine(&b_path, cloud.clone(), space.path().join("cache-b"));
        assert_eq!(b.sync_now().unwrap().action, "converged");

        // A ships a second row in v2:a...
        a.connection()
            .execute(
                "INSERT INTO conversations(id, title, created_at, updated_at)
                 VALUES('a2', 'stranded', '2026-08-28T10:00:00+00:00',
                        '2026-08-28T10:00:00+00:00')",
                [],
            )
            .unwrap();
        a.force_publish().unwrap();

        // ...but B, unaware under propagation lag, flushes twice and its
        // higher counters (v2:b, v3:b) swallow A's lineage file-level.
        b.force_publish().unwrap();
        b.force_publish().unwrap();

        // A's zero-row merge notices it holds a2 while the snapshot does
        // not, and republishes above B's counter instead of adopting it.
        let out_a = a.sync_now().unwrap();
        assert_eq!(out_a.action, "republished-ahead", "{out_a:?}");
        assert!(out_a.republished);

        // B merges the formerly stranded row on its next ordinary pass.
        let out = b.sync_now().unwrap();
        assert_eq!(out.action, "merged");
        assert_eq!(out.rows_merged, 1, "stranded row must land: {out:?}");
        let n: i64 = b
            .connection()
            .query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 2);

        // And the pair settles: no further churn once both hold the union.
        assert_eq!(a.sync_now().unwrap().action, "converged");
        assert_eq!(a.sync_now().unwrap().action, "up-to-date");
        assert_eq!(b.sync_now().unwrap().action, "up-to-date");
    }

    /// The lower-counter strand (review 2026-11-03): B publishes from a
    /// stale view of the cloud (propagation lag) and its artifact wins the
    /// provider's file-level conflict, landing a LOWER counter than A's.
    /// A used to dismiss it as a stale remote, so B's row never reached A
    /// and A's rows never reached B while both reported up-to-date.
    #[test]
    fn lower_counter_remote_is_merged_once() {
        let space = dir("lower-counter");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        // Two folders model the two devices' local views of one container;
        // copying an artifact between them is the provider delivering it.
        let cloud_a = space.path().join("cloud-a");
        let cloud_b = space.path().join("cloud-b");
        std::fs::create_dir_all(&cloud_a).unwrap();
        std::fs::create_dir_all(&cloud_b).unwrap();
        let artifact = |cloud: &Path| compressed_snapshot_name(&cloud.join(SNAPSHOT_FILE));
        let deliver = |from: &Path, to: &Path| {
            std::fs::copy(artifact(from), artifact(to)).unwrap();
        };
        let insert = |conn: &Connection, id: &str, stamp: &str| {
            conn.execute(
                "INSERT INTO conversations(id, title, created_at, updated_at)
                 VALUES(?1, ?1, ?2, ?2)",
                rusqlite::params![id, stamp],
            )
            .unwrap();
        };
        let ids = |conn: &Connection| -> Vec<String> {
            let mut stmt = conn
                .prepare("SELECT id FROM conversations ORDER BY id")
                .unwrap();
            stmt.query_map([], |r| r.get(0))
                .unwrap()
                .collect::<std::result::Result<_, _>>()
                .unwrap()
        };

        // Common base: A publishes, B converges on it.
        seed(&a_path, "base", "base");
        let mut a = plain_engine(&a_path, cloud_a.clone(), space.path().join("cache-a"));
        a.min_publish_interval = std::time::Duration::ZERO;
        assert_eq!(a.sync_now().unwrap().action, "published-initial");
        deliver(&cloud_a, &cloud_b);
        seed(&b_path, "base", "base");
        let mut b = plain_engine(&b_path, cloud_b.clone(), space.path().join("cache-b"));
        b.min_publish_interval = std::time::Duration::ZERO;
        assert_eq!(b.sync_now().unwrap().action, "converged");

        // A ships two versions that B never receives.
        insert(a.connection(), "a1", "2026-11-03T10:00:00+00:00");
        assert_eq!(a.sync_now().unwrap().action, "flushed");
        insert(a.connection(), "a2", "2026-11-03T10:01:00+00:00");
        assert_eq!(a.sync_now().unwrap().action, "flushed");

        // B writes from its stale view and publishes a lower counter,
        // whose file then wins the conflict in A's container.
        insert(b.connection(), "b1", "2026-11-03T10:02:00+00:00");
        assert_eq!(b.sync_now().unwrap().action, "flushed");
        let counter = |e: &SyncEngine| counter_of(&e.current_version());
        assert!(counter(&b) < counter(&a), "precondition: B is behind");
        deliver(&cloud_b, &cloud_a);

        // A merges the lower-counter artifact instead of dismissing it.
        let out_a = a.sync_now().unwrap();
        assert_eq!(out_a.action, "merged", "{out_a:?}");
        assert_eq!(out_a.rows_merged, 1);
        assert_eq!(ids(a.connection()), ["a1", "a2", "b1", "base"]);

        // The republished union reaches B.
        deliver(&cloud_a, &cloud_b);
        let out_b = b.sync_now().unwrap();
        assert_eq!(out_b.rows_merged, 2, "{out_b:?}");
        assert_eq!(ids(b.connection()), ["a1", "a2", "b1", "base"]);

        // An unchanged lower-counter artifact is merged only once: the
        // stale file reappearing must stay on the header-only path.
        set_meta(a.connection(), META_LAST_MERGED_REMOTE, "1:stale").unwrap();
        let stale = Connection::open_in_memory().unwrap();
        stale
            .execute_batch(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, \
                 updated_at TEXT NOT NULL); \
                 INSERT INTO meta VALUES ('sync_version', '1:stale', '');",
            )
            .unwrap();
        assert_eq!(
            plan_sync(a.connection(), &stale).unwrap(),
            SyncAction::UpToDate,
            "already-merged lower counter must not re-merge"
        );
        set_meta(a.connection(), META_LAST_MERGED_REMOTE, "0:other").unwrap();
        assert_eq!(
            plan_sync(a.connection(), &stale).unwrap(),
            SyncAction::Merge,
            "unseen lower counter must merge"
        );
    }

    /// Review 2026-11-03: the watermark summed julianday DAYS and printed
    /// three decimals (0.001 day = 86.4 s), so an edit within about a
    /// minute of the row's previous stamp left it unchanged. Written while
    /// no engine ran (crash after a mid-stream publish), such an edit never
    /// shipped on the next launch.
    #[test]
    fn sub_minute_edit_ships_across_restart() {
        let space = dir("sub-minute");
        let a_path = space.path().join("a.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        seed(&a_path, "c1", "partial reply");
        let mut a = plain_engine(&a_path, cloud.clone(), space.path().join("cache-a"));
        assert_eq!(a.sync_now().unwrap().action, "published-initial");
        let before = row_watermark(a.connection(), ENGINE_TABLES);
        drop(a);

        // 20 s later, with the engine gone, the row is finalized.
        let pool = Connection::open(&a_path).unwrap();
        pool.execute(
            "UPDATE conversations SET title = 'complete reply', \
             updated_at = '2026-08-21T10:00:20+00:00' WHERE id = 'c1'",
            [],
        )
        .unwrap();
        assert_ne!(
            row_watermark(&pool, ENGINE_TABLES),
            before,
            "a 20 s edit must move the watermark"
        );
        drop(pool);

        let mut a2 = plain_engine(&a_path, cloud.clone(), space.path().join("cache-a"));
        let out = a2.sync_now().unwrap();
        assert!(out.republished, "the finalized row must ship: {out:?}");

        let reader_db = space.path().join("reader.db");
        seed(&reader_db, "r1", "reader");
        let mut reader = plain_engine(&reader_db, cloud, space.path().join("cache-r"));
        reader.sync_now().unwrap();
        let title: String = reader
            .connection()
            .query_row("SELECT title FROM conversations WHERE id = 'c1'", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(title, "complete reply");
    }

    /// The superset check must not ping-pong over rows a merge refuses:
    /// a natural-key twin (same name, different id) on each side.
    #[test]
    fn natural_key_twins_do_not_ping_pong() {
        static TABLES: &[TableSpec] = &[tnk("tags", "name")];
        let space = dir("twins");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        let make = |name: &str, id: &str| -> PathBuf {
            let path = space.path().join(format!("{name}.db"));
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, \
                 updated_at TEXT NOT NULL);
                 CREATE TABLE tags (id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, \
                 updated_at TEXT NOT NULL, deleted_at TEXT);",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO tags VALUES (?1, 'work', '2026-11-03T10:00:00+00:00', NULL)",
                [id],
            )
            .unwrap();
            path
        };
        let a_path = make("a", "id-a");
        let b_path = make("b", "id-b");
        let engine = |p: &Path, tag: &str| {
            let mut e = SyncEngine::new_with_tables(
                p,
                cloud.clone(),
                space.path().join(format!("cache-{tag}")),
                None,
                TABLES,
            )
            .unwrap();
            e.min_publish_interval = std::time::Duration::ZERO;
            e
        };
        let mut a = engine(&a_path, "a");
        let mut b = engine(&b_path, "b");
        a.sync_now().unwrap();
        let out_b = b.sync_now().unwrap();
        assert_eq!(
            out_b.action, "converged",
            "twin counts as present: {out_b:?}"
        );
        for _ in 0..3 {
            assert!(!a.sync_now().unwrap().republished);
            assert!(!b.sync_now().unwrap().republished);
        }
    }

    /// A seeded setting stays on its device: a peer without the setting does
    /// not take it, a chosen value on a peer replaces it, and the withheld
    /// seed never reads as unshipped (no republish loop).
    #[test]
    fn seeded_settings_never_leave_their_device() {
        static TABLES: &[TableSpec] = &[TableSpec {
            exchange_filter: Some(settings_exchange_filter),
            ..tpk("settings", "key")
        }];
        let space = dir("seeded-settings");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        let make = |name: &str| -> PathBuf {
            let path = space.path().join(format!("{name}.db"));
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, \
                 updated_at TEXT NOT NULL);
                 CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL, \
                 updated_at TEXT NOT NULL);",
            )
            .unwrap();
            path
        };
        let a_path = make("a");
        let b_path = make("b");
        Connection::open(&a_path)
            .unwrap()
            .execute_batch(&format!(
                "INSERT INTO settings VALUES ('default_permission_mode', 'auto', '{SEEDED_AT}');
                 INSERT INTO settings VALUES ('theme', 'dark', '2026-11-12T10:00:00+00:00');"
            ))
            .unwrap();
        let engine = |p: &Path, tag: &str| {
            let mut e = SyncEngine::new_with_tables(
                p,
                cloud.clone(),
                space.path().join(format!("cache-{tag}")),
                None,
                TABLES,
            )
            .unwrap();
            e.min_publish_interval = std::time::Duration::ZERO;
            e
        };
        let mut a = engine(&a_path, "a");
        let mut b = engine(&b_path, "b");
        a.sync_now().unwrap();
        b.sync_now().unwrap();
        let value = |path: &Path, key: &str| -> Option<String> {
            Connection::open(path)
                .unwrap()
                .query_row("SELECT value FROM settings WHERE key = ?1", [key], |r| {
                    r.get(0)
                })
                .ok()
        };
        assert_eq!(value(&b_path, "theme").as_deref(), Some("dark"));
        assert_eq!(value(&b_path, "default_permission_mode"), None);
        for _ in 0..3 {
            assert!(!a.sync_now().unwrap().republished);
            assert!(!b.sync_now().unwrap().republished);
        }

        // A mode chosen on b replaces a's seed.
        Connection::open(&b_path)
            .unwrap()
            .execute(
                "INSERT INTO settings VALUES ('default_permission_mode', 'ask', \
                 '2026-11-13T10:00:00+00:00')",
                [],
            )
            .unwrap();
        b.sync_now().unwrap();
        a.sync_now().unwrap();
        assert_eq!(
            value(&a_path, "default_permission_mode").as_deref(),
            Some("ask")
        );
    }

    /// Skills from other agents' directories stay on the device that found
    /// them: neither the row nor its assistant link merges into a peer, and
    /// the withheld rows never read as "unshipped" (no republish loop).
    #[test]
    fn device_local_skills_never_leave_their_device() {
        static TABLES: &[TableSpec] = &[
            t("assistants"),
            TableSpec {
                exchange_filter: Some(skills_exchange_filter),
                ..tnk("skills", "name, source")
            },
            TableSpec {
                exchange_filter: Some(assistant_skills_exchange_filter),
                ..tnk("assistant_skills", "assistant_id, skill_id")
            },
        ];
        let space = dir("device-local-skills");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        let ts = "2026-11-12T10:00:00+00:00";
        let make = |name: &str| -> PathBuf {
            let path = space.path().join(format!("{name}.db"));
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, \
                 updated_at TEXT NOT NULL);
                 CREATE TABLE assistants (id TEXT PRIMARY KEY, name TEXT NOT NULL, \
                 updated_at TEXT NOT NULL, deleted_at TEXT);
                 CREATE TABLE skills (id TEXT PRIMARY KEY, name TEXT NOT NULL, \
                 source TEXT NOT NULL, updated_at TEXT NOT NULL, deleted_at TEXT, \
                 UNIQUE(name, source));
                 CREATE TABLE assistant_skills (id TEXT PRIMARY KEY, \
                 assistant_id TEXT NOT NULL REFERENCES assistants(id), \
                 skill_id TEXT NOT NULL REFERENCES skills(id), \
                 updated_at TEXT NOT NULL, deleted_at TEXT, \
                 UNIQUE(assistant_id, skill_id));",
            )
            .unwrap();
            path
        };
        let a_path = make("a");
        let b_path = make("b");
        {
            let a = Connection::open(&a_path).unwrap();
            a.execute(
                "INSERT INTO assistants VALUES ('as-1', 'Writer', ?1, NULL)",
                [ts],
            )
            .unwrap();
            for (id, name, source) in [
                ("sk-user", "notes", "user"),
                ("sk-builtin", "skill-installer", "builtin"),
                ("sk-claude", "pdf", "claude"),
                ("sk-agents", "review", "agents"),
            ] {
                a.execute(
                    "INSERT INTO skills VALUES (?1, ?2, ?3, ?4, NULL)",
                    rusqlite::params![id, name, source, ts],
                )
                .unwrap();
                a.execute(
                    "INSERT INTO assistant_skills VALUES (?1, 'as-1', ?2, ?3, NULL)",
                    rusqlite::params![format!("link-{id}"), id, ts],
                )
                .unwrap();
            }
        }
        let engine = |p: &Path, tag: &str| {
            let mut e = SyncEngine::new_with_tables(
                p,
                cloud.clone(),
                space.path().join(format!("cache-{tag}")),
                None,
                TABLES,
            )
            .unwrap();
            e.min_publish_interval = std::time::Duration::ZERO;
            e
        };
        let mut a = engine(&a_path, "a");
        let mut b = engine(&b_path, "b");
        a.sync_now().unwrap();
        b.sync_now().unwrap();

        let b_conn = Connection::open(&b_path).unwrap();
        let ids = |sql: &str| -> Vec<String> {
            let mut stmt = b_conn.prepare(sql).unwrap();
            stmt.query_map([], |r| r.get(0))
                .unwrap()
                .collect::<std::result::Result<_, _>>()
                .unwrap()
        };
        assert_eq!(
            ids("SELECT id FROM skills ORDER BY id"),
            vec!["sk-builtin", "sk-user"]
        );
        assert_eq!(
            ids("SELECT skill_id FROM assistant_skills ORDER BY skill_id"),
            vec!["sk-builtin", "sk-user"]
        );

        // B republishes without A's device-local rows; A must not read that
        // as unshipped local rows and republish forever.
        for _ in 0..3 {
            assert!(!a.sync_now().unwrap().republished);
            assert!(!b.sync_now().unwrap().republished);
        }
    }

    #[test]
    fn own_connection_writes_ship_on_next_pass() {
        // Real-device finding 2026-08-28 #6: commits from the engine's OWN
        // connection (and any commit the data_version baseline absorbed)
        // are invisible to the pool-dirty check — writes used to sit until
        // an unrelated publish. The watermark heal must catch them.
        let space = dir("watermark-heal");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        seed(&a_path, "a1", "from A");
        let mut a = plain_engine(&a_path, cloud.clone(), space.path().join("cache-a"));
        a.sync_now().unwrap(); // published-initial
        seed(&b_path, "a1", "from A");
        let mut b = plain_engine(&b_path, cloud.clone(), space.path().join("cache-b"));
        assert_eq!(b.sync_now().unwrap().action, "converged");

        // A writes through its own engine connection — data_version cannot
        // see this. The next tick (throttle window elapsed) must ship it,
        // no restart, no manual flag.
        a.min_publish_interval = std::time::Duration::ZERO;
        a.connection()
            .execute(
                "INSERT INTO conversations(id, title, created_at, updated_at)
                 VALUES('a2', 'own-conn write', '2026-08-28T12:00:00+00:00',
                        '2026-08-28T12:00:00+00:00')",
                [],
            )
            .unwrap();
        let out = a.sync_now().unwrap();
        assert_eq!(out.action, "flushed", "watermark heal must ship: {out:?}");
        assert!(out.republished);

        let out_b = b.sync_now().unwrap();
        assert_eq!(
            out_b.rows_merged, 1,
            "peer must pull the healed row: {out_b:?}"
        );
    }

    #[test]
    fn manual_pass_flushes_despite_throttle() {
        // Real-device finding 2026-08-28 #6: a user-triggered pass must
        // ship same-session writes immediately, not after the 5-minute
        // publish throttle.
        let space = dir("manual-flush");
        let a_path = space.path().join("a.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        seed(&a_path, "a1", "from A");
        let mut a = plain_engine(&a_path, cloud.clone(), space.path().join("cache-a"));
        a.sync_now().unwrap();

        // Write via a SEPARATE connection (pool-visible dirty) right after
        // the publish: the scheduled pass is throttled, the manual one is
        // not.
        {
            let writer = Connection::open(&a_path).unwrap();
            writer
                .execute(
                    "INSERT INTO conversations(id, title, created_at, updated_at)
                     VALUES('a2', 'pool write', '2026-08-28T12:30:00+00:00',
                            '2026-08-28T12:30:00+00:00')",
                    [],
                )
                .unwrap();
        }
        assert_eq!(
            a.sync_now().unwrap().action,
            "up-to-date",
            "tick stays throttled"
        );
        assert_eq!(
            a.sync_now_manual().unwrap().action,
            "flushed",
            "manual pass bypasses the throttle"
        );
    }

    #[test]
    fn stale_shipped_watermark_heals_on_next_pass() {
        // Real-device finding 2026-08-28 #4: bookkeeping that claims rows
        // shipped when they are not (the pre-fix watermark race recorded
        // the POST-snapshot watermark). Simulate the divergence — shipped
        // watermark behind the live rows, pool-dirty clean — and prove the
        // next pass re-ships.
        let space = dir("stale-watermark");
        let a_path = space.path().join("a.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        seed(&a_path, "a1", "from A");
        let mut a = plain_engine(&a_path, cloud.clone(), space.path().join("cache-a"));
        a.min_publish_interval = std::time::Duration::ZERO;
        a.sync_now().unwrap();

        // Bookkeeping claims nothing was ever shipped...
        set_meta(a.connection(), META_SHIPPED_ROW_WATERMARK, "").unwrap();
        // ...while the engine holds no pool-dirty signal (its own publish
        // refreshed the baseline). The heal must fire anyway.
        let out = a.sync_now().unwrap();
        assert_eq!(out.action, "flushed", "stale watermark must heal: {out:?}");

        // And after the healing publish, bookkeeping converges: the next
        // pass is a quiet up-to-date.
        assert_eq!(a.sync_now().unwrap().action, "up-to-date");
    }

    #[test]
    fn skewed_timestamp_write_still_ships() {
        // Audit 2026-08-28 M1: the watermark used to be the raw string
        // MAX(updated_at). A row stamped below the current lexicographic
        // max — cross-device clock skew, or a peer row carrying a future
        // stamp — moved nothing, stranding the write as "shipped" across
        // engine restarts and manual passes. The count+sum watermark must
        // detect it via the row count alone.
        let space = dir("skew");
        let a_path = space.path().join("a.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        // A peer-origin row with a far-future stamp dominates any string
        // comparison a local write could win.
        seed(&a_path, "future", "peer clock ahead");
        restamp(&a_path, "future", "2030-01-01T00:00:00+00:00");
        let mut a = plain_engine(&a_path, cloud.clone(), space.path().join("cache-a"));
        assert_eq!(a.sync_now().unwrap().action, "published-initial");

        // With NO engine alive, a local write lands whose stamp sorts far
        // BELOW the future row (skewed local clock).
        let pool = Connection::open(&a_path).unwrap();
        pool.execute(
            "INSERT INTO conversations(id, title, created_at, updated_at)
             VALUES('skewed', 'below the max', '2026-08-21T09:00:00+00:00',
                    '2026-08-21T09:00:00+00:00')",
            [],
        )
        .unwrap();
        drop(pool);

        // The next engine's first pass must ship it — the string max is
        // unchanged, so only the count/sum detector can see the row.
        let mut a2 = plain_engine(&a_path, cloud.clone(), space.path().join("cache-a"));
        let out = a2.sync_now().unwrap();
        assert!(out.republished, "skewed write must ship: {out:?}");

        let reader_db = space.path().join("reader.db");
        seed(&reader_db, "r1", "reader");
        let mut reader = plain_engine(&reader_db, cloud.clone(), space.path().join("cache-r"));
        reader.sync_now().unwrap();
        let n: i64 = reader
            .connection()
            .query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))
            .unwrap();
        assert!(n >= 3, "reader must see the skewed row: {n}");
    }

    /// Test helper: rewrite one row's `updated_at` (simulating a peer
    /// stamp shape the plain seeding helper cannot express).
    fn restamp(db: &Path, id: &str, stamp: &str) {
        let conn = Connection::open(db).unwrap();
        conn.execute(
            "UPDATE conversations SET updated_at = ?1 WHERE id = ?2",
            rusqlite::params![stamp, id],
        )
        .unwrap();
    }

    #[test]
    fn stale_staged_files_are_swept() {
        let space = dir("sweep");
        let cache = space.path().join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        std::fs::write(cache.join("chatshell-staged-1-2.db"), b"stale").unwrap();
        std::fs::write(cache.join("snapshot-plain-x.tmp"), b"stale").unwrap();
        std::fs::write(cache.join("unrelated.txt"), b"keep").unwrap();

        sweep_stale_staged(&cache, std::time::Duration::ZERO);

        assert!(!cache.join("chatshell-staged-1-2.db").exists());
        assert!(!cache.join("snapshot-plain-x.tmp").exists());
        assert!(
            cache.join("unrelated.txt").exists(),
            "non-staging files stay"
        );
    }

    #[test]
    fn two_engines_converge_via_cloud_snapshot() {
        let space = dir("engine");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        seed(&a_path, "a1", "from A");
        seed(&b_path, "b1", "from B");

        let mut a = plain_engine(&a_path, cloud.clone(), space.path().join("cache-a"));
        assert_eq!(a.sync_now().unwrap().action, "published-initial");

        let mut b = plain_engine(&b_path, cloud.clone(), space.path().join("cache-b"));
        let out_b = b.sync_now().unwrap();
        assert!(out_b.rows_merged > 0 && out_b.republished);

        let out_a2 = a.sync_now().unwrap();
        assert!(out_a2.rows_merged > 0);

        let out_b2 = b.sync_now().unwrap();
        assert_eq!(out_b2.action, "converged");
        assert!(!out_b2.republished);

        let va = get_meta(a.connection(), META_SYNC_VERSION)
            .unwrap()
            .unwrap();
        let vb = get_meta(b.connection(), META_SYNC_VERSION)
            .unwrap()
            .unwrap();
        assert_eq!(va, vb, "version ids converge");
        assert_eq!(a.sync_now().unwrap().action, "up-to-date");
        assert_eq!(b.sync_now().unwrap().action, "up-to-date");

        // Both hold both rows.
        for conn in [&a, &b] {
            let n: i64 = conn
                .connection()
                .query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))
                .unwrap();
            assert_eq!(n, 2);
        }
    }

    /// Audit F2: writes committed while no engine existed (previous process
    /// after its last publish, or a harness) must ship on the next engine's
    /// first pass — the shipped-data-version marker detects them across
    /// process boundaries.
    #[test]
    fn cross_process_writes_ship_on_next_engine() {
        let space = dir("f2");
        let db = space.path().join("a.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        seed(&db, "f1", "first");

        // Process 1: publish (records the shipped data_version), exit.
        {
            let mut e = plain_engine(&db, cloud.clone(), space.path().join("c1"));
            assert_eq!(e.sync_now().unwrap().action, "published-initial");
        }
        let v1 = get_meta(&Connection::open(&db).unwrap(), META_SYNC_VERSION)
            .unwrap()
            .unwrap();

        // Writes happen with NO engine alive (another connection commits).
        let pool = Connection::open(&db).unwrap();
        pool.execute(
            "INSERT INTO conversations(id, title, created_at, updated_at)
             VALUES('f2', 'second', '2026-08-27T12:00:00+00:00', '2026-08-27T12:00:00+00:00')",
            [],
        )
        .unwrap();
        drop(pool);

        // Process 2: the first pass must force-publish the stranded write.
        let mut e2 = plain_engine(&db, cloud.clone(), space.path().join("c2"));
        let out = e2.sync_now().unwrap();
        assert!(
            out.republished,
            "stranded cross-process write must ship: {out:?}"
        );
        let v2 = get_meta(e2.connection(), META_SYNC_VERSION)
            .unwrap()
            .unwrap();
        assert_ne!(v1, v2, "the forced flush must mint a new version");

        // The write is in the published artifact: a fresh reader merges it.
        let reader_db = space.path().join("reader.db");
        seed(&reader_db, "r1", "reader");
        let mut reader = plain_engine(&reader_db, cloud.clone(), space.path().join("c3"));
        let out_r = reader.sync_now().unwrap();
        assert!(out_r.rows_merged >= 1, "{out_r:?}");
        let n: i64 = reader
            .connection()
            .query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))
            .unwrap();
        assert!(n >= 3, "reader must see the stranded row: {n}");
    }

    /// Audit F4: a fresh process's first MERGED publish bumps the counter
    /// exactly once (the old behavior minted max+1 and then bumped again).
    #[test]
    fn merged_publish_bumps_counter_once() {
        let space = dir("f4");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        seed(&a_path, "a1", "from A");
        seed(&b_path, "b1", "from B");

        let mut a = plain_engine(&a_path, cloud.clone(), space.path().join("ca"));
        assert_eq!(a.sync_now().unwrap().action, "published-initial");
        let v_after_initial = counter_of(
            &get_meta(a.connection(), META_SYNC_VERSION)
                .unwrap()
                .unwrap(),
        );

        // B's first pass merges A's snapshot and republishes: exactly one
        // increment over the max it saw (was +2 before the fix).
        let mut b = plain_engine(&b_path, cloud.clone(), space.path().join("cb"));
        let out = b.sync_now().unwrap();
        assert!(out.rows_merged > 0 && out.republished);
        let v_b = counter_of(
            &get_meta(b.connection(), META_SYNC_VERSION)
                .unwrap()
                .unwrap(),
        );
        assert_eq!(
            v_b,
            v_after_initial + 1,
            "merged publish must bump the counter exactly once"
        );
    }

    #[test]
    fn cloud_artifact_is_compressed_and_peers_still_converge() {
        let space = dir("zst");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        seed(&a_path, "a1", "from A");
        seed(&b_path, "b1", "from B");

        let mut a = plain_engine(&a_path, cloud.clone(), space.path().join("cache-a"));
        assert_eq!(a.sync_now().unwrap().action, "published-initial");

        // The container carries only the compressed artifact.
        assert!(compressed_snapshot_name(&cloud.join(SNAPSHOT_FILE)).exists());
        assert!(!cloud.join(SNAPSHOT_FILE).exists());

        // A peer stages the .zst and merges it like any snapshot.
        let mut b = plain_engine(&b_path, cloud.clone(), space.path().join("cache-b"));
        let out = b.sync_now().unwrap();
        assert!(out.rows_merged > 0);
        let n: i64 = b
            .connection()
            .query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 2);
        // (No global "no staged leftovers" assertion here: staged copies are
        // UUID-named per pass, so a shared-temp-dir check races with parallel
        // engine tests.)
    }

    #[test]
    fn tick_flush_ships_pending_pool_writes_and_throttles() {
        let space = dir("flush");
        let db = space.path().join("a.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        seed(&db, "c1", "first");

        let mut engine = plain_engine(&db, cloud, space.path().join("cache"));
        engine.min_publish_interval = std::time::Duration::ZERO;
        assert_eq!(engine.sync_now().unwrap().action, "published-initial");

        // No pool writes since construction: the tick must stay a cheap
        // no-op (no republish, no version churn for peers to react to).
        let out = engine.sync_now().unwrap();
        assert_eq!(out.action, "up-to-date");
        assert!(!out.republished);

        // A pool commit since construction ships on the next tick under a
        // freshly minted version id.
        let version_before = get_meta(engine.connection(), META_SYNC_VERSION)
            .unwrap()
            .unwrap();
        {
            let pool = Connection::open(&db).unwrap();
            pool.execute(
                "INSERT INTO conversations(id, title, created_at, updated_at)
                 VALUES('c2', 'second', '2026-08-21T11:00:00+00:00', '2026-08-21T11:00:00+00:00')",
                [],
            )
            .unwrap();
        }
        let out = engine.sync_now().unwrap();
        assert_eq!(out.action, "flushed");
        let version_after = get_meta(engine.connection(), META_SYNC_VERSION)
            .unwrap()
            .unwrap();
        assert_ne!(version_before, version_after, "flush mints a new id");

        // Throttle: fresh pool writes inside the window are deferred - the
        // tick still reports up-to-date instead of publishing.
        engine.min_publish_interval = std::time::Duration::from_secs(3600);
        {
            let pool = Connection::open(&db).unwrap();
            pool.execute(
                "INSERT INTO conversations(id, title, created_at, updated_at)
                 VALUES('c3', 'third', '2026-08-21T12:00:00+00:00', '2026-08-21T12:00:00+00:00')",
                [],
            )
            .unwrap();
        }
        let out = engine.sync_now().unwrap();
        assert_eq!(out.action, "up-to-date");
    }

    #[test]
    fn converged_adoption_flushes_pending_pool_writes() {
        let space = dir("converged-flush");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        // A publishes one conversation.
        seed(&a_path, "c1", "shared");
        let mut a = plain_engine(&a_path, cloud.clone(), space.path().join("cache-a"));
        assert_eq!(a.sync_now().unwrap().action, "published-initial");

        // B already holds that same row, so its first pass converges with an
        // empty merge report - but it also has a pending local write made
        // after engine construction (the app was running).
        seed(&b_path, "c1", "shared");
        let mut b = plain_engine(&b_path, cloud.clone(), space.path().join("cache-b"));
        b.min_publish_interval = std::time::Duration::ZERO;
        {
            let pool = Connection::open(&b_path).unwrap();
            pool.execute(
                "INSERT INTO conversations(id, title, created_at, updated_at)
                 VALUES('c2', 'from B', '2026-08-21T11:00:00+00:00', '2026-08-21T11:00:00+00:00')",
                [],
            )
            .unwrap();
        }

        // The zero-row merge sees B holding a row the snapshot lacks and
        // republishes instead of adopting A's id.
        let out_b = b.sync_now().unwrap();
        assert_eq!(
            out_b.action, "republished-ahead",
            "adoption must not strand writes"
        );
        assert!(out_b.republished);

        // A pulls B's pending row on its next pass.
        let out_a = a.sync_now().unwrap();
        assert!(out_a.rows_merged > 0);
        let n: i64 = a
            .connection()
            .query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 2);
    }

    #[test]
    fn republish_without_writes_keeps_version() {
        let space = dir("stable");
        let db = space.path().join("a.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        seed(&db, "x", "t");
        let mut engine = plain_engine(&db, cloud, space.path().join("cache"));
        engine.publish().unwrap();
        let v1 = get_meta(engine.connection(), META_SYNC_VERSION)
            .unwrap()
            .unwrap();
        engine.publish().unwrap();
        let v2 = get_meta(engine.connection(), META_SYNC_VERSION)
            .unwrap()
            .unwrap();
        assert_eq!(v1, v2);
    }

    fn weak_crypto() -> sync_crypto::SyncCrypto {
        sync_crypto::SyncCrypto::bootstrap_with_params(
            "engine test passphrase",
            sync_crypto::ArgonParams::test(),
        )
        .unwrap()
    }

    fn encrypted_engine(
        db: &Path,
        cloud: PathBuf,
        cache: PathBuf,
        crypto: sync_crypto::SyncCrypto,
    ) -> SyncEngine {
        SyncEngine::new_with_tables(db, cloud, cache, Some(crypto), ENGINE_TABLES).unwrap()
    }

    fn add_conv(engine: &SyncEngine, id: &str, title: &str) {
        engine
            .connection()
            .execute(
                "INSERT INTO conversations (id, title, created_at, updated_at) \
                 VALUES (?1, ?2, strftime('%Y-%m-%dT%H:%M:%fZ'), \
                 strftime('%Y-%m-%dT%H:%M:%fZ'))",
                rusqlite::params![id, title],
            )
            .unwrap();
    }

    fn has_conv(engine: &SyncEngine, id: &str) -> bool {
        engine
            .connection()
            .query_row(
                "SELECT COUNT(*) FROM conversations WHERE id = ?1",
                [id],
                |r| r.get::<_, i64>(0),
            )
            .unwrap()
            > 0
    }

    #[test]
    fn collision_copy_names() {
        assert!(is_collision_copy_name("snapshot.db 2.enc"));
        assert!(is_collision_copy_name("snapshot.db 13.enc"));
        assert!(!is_collision_copy_name("snapshot.db.enc"));
        assert!(!is_collision_copy_name("snapshot.db .enc"));
        assert!(!is_collision_copy_name("snapshot.db 2a.enc"));
        assert!(!is_collision_copy_name("snapshot.db 2.enc.icloud"));
        assert!(!is_collision_copy_name("snapshot.db.tmp-01a18d70.enc"));
        assert!(!is_collision_copy_name("blobs 2.enc"));
    }

    /// Incident 2026-12-05: the Mac's iCloud account could not get a
    /// CloudKit token for a week, so its view of the container went stale.
    /// Its publish then collided by name with the iPhones' newer artifact
    /// and iCloud kept the Mac's snapshot as `snapshot.db N.enc`, which no
    /// engine read: every device reported up-to-date while the Mac's rows
    /// never arrived. A pass must absorb such copies and ship their rows
    /// under the real name.
    #[test]
    fn collision_copy_rows_are_absorbed_and_republished() {
        let space = dir("collision");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        seed(&a_path, "a1", "from A");
        seed(&b_path, "b1", "from B");
        let group = weak_crypto();
        let mut a = encrypted_engine(
            &a_path,
            cloud.clone(),
            space.path().join("ca"),
            group.clone(),
        );
        let mut b = encrypted_engine(
            &b_path,
            cloud.clone(),
            space.path().join("cb"),
            group.clone(),
        );
        a.min_publish_interval = std::time::Duration::ZERO;
        b.min_publish_interval = std::time::Duration::ZERO;
        let enc = encrypted_snapshot_name(&cloud.join(SNAPSHOT_FILE));

        a.sync_now().unwrap();
        b.sync_now().unwrap();
        a.sync_now().unwrap();
        b.sync_now().unwrap();
        let base = std::fs::read(&enc).unwrap();

        // A publishes from a stale view; the provider keeps B's file under
        // the real name and A's as a numbered copy.
        add_conv(&a, "a2", "stranded desktop write");
        a.sync_now_manual().unwrap();
        let copy = cloud.join("snapshot.db 2.enc");
        std::fs::rename(&enc, &copy).unwrap();
        std::fs::write(&enc, &base).unwrap();

        let out = b.sync_now().unwrap();
        assert!(out.rows_merged > 0, "{out:?}");
        assert!(out.republished, "{out:?}");
        assert!(has_conv(&b, "a2"));
        assert!(!copy.exists(), "an absorbed copy is removed");

        // The union now lives under the real name: A converges on it and
        // a fresh reader of the artifact sees the stranded row.
        a.sync_now().unwrap();
        assert!(has_conv(&a, "b1"));
        let c_path = space.path().join("c.db");
        seed(&c_path, "c1", "from C");
        let mut c = encrypted_engine(&c_path, cloud.clone(), space.path().join("cc"), group);
        c.sync_now().unwrap();
        assert!(has_conv(&c, "a2"));
    }

    #[test]
    fn unreadable_collision_copy_is_kept_and_does_not_fail_the_pass() {
        let space = dir("collision-bad");
        let db = space.path().join("a.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        seed(&db, "a1", "from A");
        let mut a = encrypted_engine(&db, cloud.clone(), space.path().join("ca"), weak_crypto());
        a.sync_now().unwrap();
        let copy = cloud.join("snapshot.db 3.enc");
        std::fs::write(&copy, b"not an artifact").unwrap();

        let out = a.sync_now().unwrap();
        assert_eq!(out.rows_merged, 0);
        assert!(copy.exists(), "an unreadable copy is left for a later pass");
        assert!(a.unabsorbable_copies.contains("snapshot.db 3.enc"));
    }

    /// Real-device finding 2026-11-13: desktop and iOS both published
    /// counter N+1 from base N. Desktop probed the iOS header, the provider
    /// swapped the file back to desktop's own artifact before the full
    /// read, and desktop recorded the iOS header as merged after merging
    /// its own content. Once desktop republished ahead, the iOS artifact
    /// read as an already-merged lower counter forever and its rows
    /// stranded. The marker must follow the bytes actually decrypted.
    #[test]
    fn artifact_swapped_between_probe_and_read_does_not_strand_peer_rows() {
        let space = dir("torn");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        seed(&a_path, "a1", "from A");
        seed(&b_path, "b1", "from B");
        let group = weak_crypto();
        let mut a = encrypted_engine(
            &a_path,
            cloud.clone(),
            space.path().join("ca"),
            group.clone(),
        );
        let mut b = encrypted_engine(&b_path, cloud.clone(), space.path().join("cb"), group);
        a.min_publish_interval = std::time::Duration::ZERO;
        b.min_publish_interval = std::time::Duration::ZERO;
        let enc = encrypted_snapshot_name(&cloud.join(SNAPSHOT_FILE));

        // Converge on one shared base.
        a.sync_now().unwrap();
        b.sync_now().unwrap();
        a.sync_now().unwrap();
        b.sync_now().unwrap();
        assert_eq!(a.sync_now().unwrap().action, "up-to-date");
        let base = std::fs::read(&enc).unwrap();

        // Both devices publish N+1 from the same base.
        add_conv(&a, "a2", "desktop write");
        a.sync_now_manual().unwrap();
        let from_a = std::fs::read(&enc).unwrap();
        std::fs::write(&enc, &base).unwrap();
        add_conv(&b, "b2", "ios write");
        b.sync_now_manual().unwrap();
        let from_b = std::fs::read(&enc).unwrap();

        // A probes B's header, then the provider swaps A's own artifact in
        // before the full read. A also holds an unshipped write, so the
        // pass republishes ahead of both N+1 artifacts.
        add_conv(&a, "a3", "unshipped desktop write");
        let swap_target = enc.clone();
        let own = from_a.clone();
        a.after_header_probe = Some(Box::new(move || {
            std::fs::write(&swap_target, &own).unwrap();
        }));
        a.sync_now_manual().unwrap();
        a.after_header_probe = None;
        assert!(!has_conv(&a, "b2"), "the swapped read carried A's content");

        // The provider settles on B's artifact. A must still merge it.
        std::fs::write(&enc, &from_b).unwrap();
        let out = a.sync_now().unwrap();
        assert!(out.rows_merged > 0, "peer artifact was skipped: {out:?}");
        assert!(has_conv(&a, "b2"));
    }

    /// A device that adopted a peer's version republishes the peer's
    /// content under the peer's id; the header must say so, or readers
    /// treat the unchanged artifact as divergent content.
    #[test]
    fn adopted_republish_header_matches_its_content() {
        let space = dir("adopted-header");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();
        seed(&a_path, "x", "shared");
        seed(&b_path, "x", "shared");
        let group = weak_crypto();
        let mut a = encrypted_engine(
            &a_path,
            cloud.clone(),
            space.path().join("ca"),
            group.clone(),
        );
        a.sync_now().unwrap();
        let a_version = get_meta(a.connection(), META_SYNC_VERSION)
            .unwrap()
            .unwrap();
        let mut b = encrypted_engine(&b_path, cloud.clone(), space.path().join("cb"), group);
        b.sync_now().unwrap();
        assert_eq!(
            get_meta(b.connection(), META_SYNC_VERSION)
                .unwrap()
                .unwrap(),
            a_version,
            "B adopted A's version"
        );
        b.publish().unwrap();
        let enc = encrypted_snapshot_name(&cloud.join(SNAPSHOT_FILE));
        let header = sync_crypto::read_artifact_header(&enc).unwrap();
        assert_eq!(header.sync_version, hash_version_id(&a_version));
        assert_eq!(a.sync_now().unwrap().action, "up-to-date");
    }

    #[test]
    fn encrypted_two_engines_converge() {
        let space = dir("enc");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        seed(&a_path, "a1", "from A");
        seed(&b_path, "b1", "from B");

        let group = weak_crypto();
        let mut a = encrypted_engine(
            &a_path,
            cloud.clone(),
            space.path().join("cache-a"),
            group.clone(),
        );
        assert_eq!(a.sync_now().unwrap().action, "published-initial");

        // Only the encrypted artifact exists in the container; the payload
        // is opaque ciphertext.
        let enc = encrypted_snapshot_name(&cloud.join(SNAPSHOT_FILE));
        assert!(enc.exists());
        assert!(!compressed_snapshot_name(&cloud.join(SNAPSHOT_FILE)).exists());
        assert!(!cloud.join(SNAPSHOT_FILE).exists());
        let raw = std::fs::read(&enc).unwrap();
        assert_eq!(&raw[..8], sync_crypto::ARTIFACT_MAGIC);
        assert!(
            !raw.windows(6).any(|w| w == b"from A"),
            "plaintext must not leak"
        );

        // A peer holding the same content key merges and republishes.
        let mut b = encrypted_engine(
            &b_path,
            cloud.clone(),
            space.path().join("cache-b"),
            group.clone(),
        );
        let out_b = b.sync_now().unwrap();
        assert!(out_b.rows_merged > 0 && out_b.republished);

        let out_a2 = a.sync_now().unwrap();
        assert!(out_a2.rows_merged > 0);
        let out_b2 = b.sync_now().unwrap();
        assert_eq!(out_b2.action, "converged");
        assert_eq!(a.sync_now().unwrap().action, "up-to-date");
        assert_eq!(b.sync_now().unwrap().action, "up-to-date");

        for conn in [&a, &b] {
            let n: i64 = conn
                .connection()
                .query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))
                .unwrap();
            assert_eq!(n, 2);
        }
        // No staged plaintext survives the pass in the cache dirs.
        for cache in ["cache-a", "cache-b"] {
            let leftovers: Vec<_> = std::fs::read_dir(space.path().join(cache))
                .unwrap()
                .filter_map(|e| e.ok())
                .filter(|e| e.file_name().to_string_lossy().contains("chatshell"))
                .collect();
            assert!(leftovers.is_empty(), "staged snapshots must be removed");
        }
    }

    #[test]
    fn encrypted_idle_tick_skips_staging_entirely() {
        // After convergence, an up-to-date tick plans from the header alone:
        // corrupting the payload must not affect it (decryption never runs).
        let space = dir("enc-idle");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        seed(&a_path, "a1", "from A");
        let group = weak_crypto();
        let mut a = encrypted_engine(
            &a_path,
            cloud.clone(),
            space.path().join("cache-a"),
            group.clone(),
        );
        a.sync_now().unwrap();

        seed(&b_path, "a1", "from A");
        let mut b = encrypted_engine(
            &b_path,
            cloud.clone(),
            space.path().join("cache-b"),
            group.clone(),
        );
        let out = b.sync_now().unwrap();
        assert_eq!(out.action, "converged");
        assert_eq!(b.sync_now().unwrap().action, "up-to-date");

        // Trash the payload bytes (keep the header region intact).
        let enc = encrypted_snapshot_name(&cloud.join(SNAPSHOT_FILE));
        let mut raw = std::fs::read(&enc).unwrap();
        let (_, offset) = sync_crypto::ArtifactHeader::parse(&raw).unwrap();
        for byte in &mut raw[offset..] {
            *byte ^= 0x5A;
        }
        std::fs::write(&enc, &raw).unwrap();

        // The idle tick still succeeds — it never touched the payload.
        assert_eq!(b.sync_now().unwrap().action, "up-to-date");
    }

    #[test]
    fn encrypted_wrong_key_is_an_error_never_plaintext() {
        let space = dir("enc-wrongkey");
        let a_path = space.path().join("a.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        seed(&a_path, "a1", "from A");
        let mut a = encrypted_engine(
            &a_path,
            cloud.clone(),
            space.path().join("cache-a"),
            weak_crypto(),
        );
        a.sync_now().unwrap();

        // A device holding a DIFFERENT content key plans from the header
        // (fine) but cannot decrypt the payload — deterministic error, no
        // silent fallback to treating the artifact as plaintext.
        let b_path = space.path().join("b.db");
        seed(&b_path, "b1", "from B");
        let mut b = encrypted_engine(
            &b_path,
            cloud.clone(),
            space.path().join("cache-b"),
            weak_crypto(), // same passphrase, independent mint → different CK
        );
        let err = b.sync_now().unwrap_err().to_string();
        assert!(
            err.contains("decryption failed"),
            "expected decrypt failure, got: {err}"
        );
    }

    #[test]
    fn foreign_magic_never_parses_as_plaintext() {
        let space = dir("enc-magic");
        let a_path = space.path().join("a.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        seed(&a_path, "a1", "from A");
        let mut a = encrypted_engine(
            &a_path,
            cloud.clone(),
            space.path().join("cache-a"),
            weak_crypto(),
        );
        a.sync_now().unwrap();

        // Overwrite with a plaintext-looking SQLite file under the
        // encrypted artifact name: the header parse must reject it.
        let enc = encrypted_snapshot_name(&cloud.join(SNAPSHOT_FILE));
        std::fs::write(&enc, b"SQLite format 3\0...junk...").unwrap();
        let err = a.sync_now().unwrap_err().to_string();
        assert!(
            err.contains("not an encrypted snapshot artifact"),
            "expected header failure, got: {err}"
        );
    }

    #[test]
    fn staged_meta_mismatch_degrades_to_lossless_merge() {
        // Simulate a torn write: the header's counter disagrees with the
        // staged DB's meta. The pass must still merge losslessly (rows from
        // both sides survive) instead of adopting skewed version math.
        let space = dir("enc-torn");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        seed(&a_path, "a1", "from A");
        let group = weak_crypto();
        let mut a = encrypted_engine(
            &a_path,
            cloud.clone(),
            space.path().join("cache-a"),
            group.clone(),
        );
        a.sync_now().unwrap();

        // Tamper ONLY the header's sync_version counter (same length).
        let enc = encrypted_snapshot_name(&cloud.join(SNAPSHOT_FILE));
        let raw = std::fs::read(&enc).unwrap();
        // The header carries the hashed form; rebuild it from A's meta.
        let version = hashed_sync_version(a.connection()).unwrap();
        let (counter, id) = version.split_once(':').unwrap();
        let bumped = format!("{}:{id}", counter.parse::<u64>().unwrap() + 8);
        let needle = version.as_bytes();
        let pos = raw
            .windows(needle.len())
            .position(|w| w == needle)
            .expect("sync_version bytes in header");
        let mut tampered = raw.clone();
        tampered[pos..pos + needle.len()].copy_from_slice(bumped.as_bytes());
        std::fs::write(&enc, &tampered).unwrap();

        seed(&b_path, "b1", "from B");
        let mut b = encrypted_engine(
            &b_path,
            cloud.clone(),
            space.path().join("cache-b"),
            group.clone(),
        );
        let out = b.sync_now().unwrap();
        assert!(out.rows_merged > 0, "mismatch must still merge losslessly");
        let n: i64 = b
            .connection()
            .query_row("SELECT COUNT(*) FROM conversations", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 2);
    }

    #[test]
    fn engine_adopts_slot_for_keychain_adopter() {
        // Device B holds ONLY the CK (Keychain path), no wrapped slot; its
        // pass parses the remote header, adopts the slot, converges — and
        // can afterwards publish a complete header itself (the 2026-08-27
        // liveness finding, at engine level).
        let space = dir("enc-adopt");
        let a_path = space.path().join("a.db");
        let b_path = space.path().join("b.db");
        let cloud = space.path().join("cloud");
        std::fs::create_dir_all(&cloud).unwrap();

        // A bootstraps the group and publishes the first artifact.
        let crypto_a = weak_crypto();
        // (cloned below for B — B adopts A's CK via the Keychain path)
        seed(&a_path, "a1", "from A");
        let mut a = encrypted_engine(
            &a_path,
            cloud.clone(),
            space.path().join("cache-a"),
            crypto_a.clone(),
        );
        a.publish().unwrap();

        // B adopts ONLY A's CK (Keychain path), zero slots, and converges.
        let crypto_b =
            sync_crypto::SyncCrypto::from_keys(*crypto_a.current_key(), None, true).unwrap();
        seed(&b_path, "a1", "from A");
        let mut b = encrypted_engine(
            &b_path,
            cloud.clone(),
            space.path().join("cache-b"),
            crypto_b,
        );
        assert_eq!(b.sync_now().unwrap().action, "converged");

        let enc = encrypted_snapshot_name(&cloud.join(SNAPSHOT_FILE));
        let header = sync_crypto::read_artifact_header(&enc).unwrap();
        assert_eq!(header.key_version, 1);
        assert_eq!(header.slots.len(), 1);
        // The adopter's engine picked up the slot during the pass and can
        // now publish a complete header (B's row ships under a bumped id).
        b.connection()
            .execute(
                "INSERT INTO conversations(id, title, created_at, updated_at)
                 VALUES('b1', 'from B', '2026-08-28T11:00:00+00:00',
                        '2026-08-28T11:00:00+00:00')",
                [],
            )
            .unwrap();
        b.force_publish().unwrap();
        let header_after = sync_crypto::read_artifact_header(&enc).unwrap();
        assert_eq!(header_after.slots.len(), 1, "adopter publishes the slot");
    }

    /// Rollback mechanics for a mid-merge bail. The orphan-row scenario
    /// that used to trigger this is now the skip path covered below; a
    /// remote schema looser than local (nullable `label`) aborts on the
    /// NOT NULL check instead — after owners already merged, so the
    /// rollback and DETACH paths stay covered.
    #[test]
    fn failed_merge_rolls_back_and_detaches() {
        let space = dir("lockleak");
        let local_path = space.path().join("local.db");
        let remote_path = space.path().join("remote.db");

        let local_schema = r#"
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE owners (id TEXT PRIMARY KEY, updated_at TEXT NOT NULL);
CREATE TABLE items (
    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES owners(id),
    label TEXT NOT NULL, updated_at TEXT NOT NULL);
"#;
        let remote_schema = r#"
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE owners (id TEXT PRIMARY KEY, updated_at TEXT NOT NULL);
CREATE TABLE items (
    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES owners(id),
    label TEXT, updated_at TEXT NOT NULL);
"#;
        const FK_TABLES: &[TableSpec] = &[t("owners"), t("items")];

        let local = Connection::open(&local_path).unwrap();
        local.pragma_update(None, "foreign_keys", "ON").unwrap();
        local.execute_batch(local_schema).unwrap();
        set_meta(&local, META_SYNC_VERSION, "1:a").unwrap();
        let remote = Connection::open(&remote_path).unwrap();
        remote.execute_batch(remote_schema).unwrap();
        remote
            .execute(
                "INSERT INTO owners(id, updated_at) VALUES('o1', '2026-08-21T10:00:00+00:00')",
                [],
            )
            .unwrap();
        remote
            .execute(
                "INSERT INTO items(id, owner_id, label, updated_at)
                 VALUES('i1', 'o1', NULL, '2026-08-21T10:00:00+00:00')",
                [],
            )
            .unwrap();
        drop(remote);

        let err = merge_remote(&local, &remote_path, FK_TABLES)
            .expect_err("remote NULL label must abort the pass");
        assert!(
            err.to_string().contains("NOT NULL constraint failed"),
            "unexpected error: {err:#}"
        );

        // No partial state survived (the write transaction rolled back)...
        let n: i64 = local
            .query_row("SELECT COUNT(*) FROM owners", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 0, "rollback must discard the parents-first inserts");
        // ...remote_db is gone (a second ATTACH would otherwise fail for the
        // process lifetime)...
        let attached: i64 = local
            .query_row(
                "SELECT COUNT(*) FROM pragma_database_list WHERE name = 'remote_db'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(attached, 0, "DETACH must succeed after the rollback");
        // ...and the connection's write lock is free again.
        local.execute_batch("BEGIN IMMEDIATE").unwrap();
        local.execute_batch("COMMIT").unwrap();
    }

    /// Real-device finding 2026-10-28: a snapshot carrying child rows whose
    /// parents were hard-deleted out-of-band on the publishing device used
    /// to abort the merge on the first orphan (SQLITE_CONSTRAINT_FOREIGNKEY
    /// 787), wedging the pulling client forever. The FK guard skips the
    /// orphans; every other row merges.
    #[test]
    fn orphaned_remote_rows_skip_instead_of_aborting() {
        let space = dir("orphan-skip");
        let local_path = space.path().join("local.db");
        let remote_path = space.path().join("remote.db");

        let schema = r#"
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE owners (id TEXT PRIMARY KEY, updated_at TEXT NOT NULL);
CREATE TABLE items (
    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES owners(id),
    label TEXT NOT NULL, updated_at TEXT NOT NULL);
"#;
        const FK_TABLES: &[TableSpec] = &[t("owners"), t("items")];

        let local = Connection::open(&local_path).unwrap();
        local.pragma_update(None, "foreign_keys", "ON").unwrap();
        local.execute_batch(schema).unwrap();
        set_meta(&local, META_SYNC_VERSION, "1:a").unwrap();
        let remote = Connection::open(&remote_path).unwrap();
        // Bundled SQLite compiles with SQLITE_DEFAULT_FOREIGN_KEYS=1; the
        // authoring side must not enforce the constraint the merge guards.
        remote.pragma_update(None, "foreign_keys", "OFF").unwrap();
        remote.execute_batch(schema).unwrap();
        remote
            .execute_batch(
                "INSERT INTO owners(id, updated_at) VALUES('o1', '2026-10-13T10:00:00+00:00');
                 INSERT INTO items(id, owner_id, label, updated_at) VALUES
                    ('i1', 'o1', 'valid', '2026-10-13T10:00:00+00:00'),
                    ('i2', 'missing', 'orphan', '2026-10-13T10:00:00+00:00');",
            )
            .unwrap();
        drop(remote);

        let report = merge_remote(&local, &remote_path, FK_TABLES)
            .expect("orphaned remote rows must not abort the pass");
        let items = &report
            .tables
            .iter()
            .find(|(name, _)| *name == "items")
            .unwrap()
            .1;
        assert_eq!(items.inserted, 1, "only the parented row lands: {report:?}");

        let (valid, orphan): (i64, i64) = local
            .query_row(
                "SELECT COUNT(*) FILTER (WHERE id = 'i1'),
                        COUNT(*) FILTER (WHERE id = 'i2')
                 FROM items",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(valid, 1, "parented row must merge");
        assert_eq!(orphan, 0, "orphan must be skipped this pass");
        let violations: i64 = local
            .query_row("SELECT count(*) FROM pragma_foreign_key_check", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(violations, 0, "merged state must satisfy all FKs");
    }

    /// A skipped orphan is not lost: it stays in the remote snapshot and
    /// merges on a later pass once its parent appears (e.g. the parent
    /// shipped in a subsequent version of the snapshot).
    #[test]
    fn skipped_orphan_merges_once_parent_appears() {
        let space = dir("orphan-retry");
        let local_path = space.path().join("local.db");
        let remote_path = space.path().join("remote.db");

        let schema = r#"
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE owners (id TEXT PRIMARY KEY, updated_at TEXT NOT NULL);
CREATE TABLE items (
    id TEXT PRIMARY KEY, owner_id TEXT NOT NULL REFERENCES owners(id),
    label TEXT NOT NULL, updated_at TEXT NOT NULL);
"#;
        const FK_TABLES: &[TableSpec] = &[t("owners"), t("items")];

        let local = Connection::open(&local_path).unwrap();
        local.pragma_update(None, "foreign_keys", "ON").unwrap();
        local.execute_batch(schema).unwrap();
        set_meta(&local, META_SYNC_VERSION, "1:a").unwrap();
        let remote = Connection::open(&remote_path).unwrap();
        remote.pragma_update(None, "foreign_keys", "OFF").unwrap();
        remote.execute_batch(schema).unwrap();
        remote
            .execute_batch(
                "INSERT INTO items(id, owner_id, label, updated_at)
                 VALUES('i2', 'missing', 'orphan', '2026-10-13T10:00:00+00:00');",
            )
            .unwrap();
        drop(remote);

        // Pass 1: the item references a parent nobody carries — skipped.
        merge_remote(&local, &remote_path, FK_TABLES).unwrap();
        let n: i64 = local
            .query_row("SELECT COUNT(*) FROM items", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 0);

        // Pass 2: the parent shows up in the snapshot; the item lands.
        let remote = Connection::open(&remote_path).unwrap();
        remote.pragma_update(None, "foreign_keys", "OFF").unwrap();
        remote
            .execute(
                "INSERT INTO owners(id, updated_at) VALUES('missing', '2026-10-13T11:00:00+00:00')",
                [],
            )
            .unwrap();
        drop(remote);
        let report = merge_remote(&local, &remote_path, FK_TABLES).unwrap();
        let items = &report
            .tables
            .iter()
            .find(|(name, _)| *name == "items")
            .unwrap()
            .1;
        assert_eq!(
            items.inserted, 1,
            "the earlier orphan must land: {report:?}"
        );
        let n: i64 = local
            .query_row("SELECT COUNT(*) FROM items", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1);
    }

    /// The immutable path (INSERT OR IGNORE, natural-UNIQUE junction rows)
    /// must skip orphans the same way — the guard is not upsert-specific.
    #[test]
    fn orphaned_immutable_rows_skip_too() {
        let space = dir("orphan-immutable");
        let local_path = space.path().join("local.db");
        let remote_path = space.path().join("remote.db");

        let local = Connection::open(&local_path).unwrap();
        local.pragma_update(None, "foreign_keys", "ON").unwrap();
        local.execute_batch(SCHEMA_SQL).unwrap();
        set_meta(&local, META_SYNC_VERSION, "1:a").unwrap();
        let remote = Connection::open(&remote_path).unwrap();
        remote.pragma_update(None, "foreign_keys", "OFF").unwrap();
        remote.execute_batch(SCHEMA_SQL).unwrap();
        remote
            .execute_batch(
                "INSERT INTO conversations(id, title, created_at, updated_at)
                 VALUES('c1', 't', '2026-10-13T10:00:00+00:00', '2026-10-13T10:00:00+00:00');
                 INSERT INTO files(id, file_name, created_at, updated_at)
                 VALUES('f1', 'a.txt', '2026-10-13T10:00:00+00:00', '2026-10-13T10:00:00+00:00');
                 INSERT INTO messages(id, conversation_id, sender_type, content, created_at, updated_at)
                 VALUES('m1', 'c1', 'user', 'hi', '2026-10-13T10:00:00+00:00', '2026-10-13T10:00:00+00:00');
                 INSERT INTO message_attachments(id, message_id, attachment_id, created_at) VALUES
                    ('a1', 'm1', 'f1', '2026-10-13T10:00:00+00:00'),
                    ('a2', 'm1', 'ghost-file', '2026-10-13T10:00:00+00:00');",
            )
            .unwrap();
        drop(remote);

        let report = merge_remote(&local, &remote_path, TEST_TABLES)
            .expect("immutable orphans must not abort the pass");
        let attachments = &report
            .tables
            .iter()
            .find(|(name, _)| *name == "message_attachments")
            .unwrap()
            .1;
        assert_eq!(
            attachments.inserted, 1,
            "only the parented row lands: {report:?}"
        );

        let (valid, orphan): (i64, i64) = local
            .query_row(
                "SELECT COUNT(*) FILTER (WHERE id = 'a1'),
                        COUNT(*) FILTER (WHERE id = 'a2')
                 FROM message_attachments",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(valid, 1);
        assert_eq!(orphan, 0, "attachment with a missing file must be skipped");
    }
}

#[cfg(test)]
mod column_intersection_tests {
    use super::*;

    fn init(conn: &Connection) {
        conn.pragma_update(None, "foreign_keys", "ON").unwrap();
        conn.execute_batch(SCHEMA_SQL).unwrap();
        set_meta(conn, META_SYNC_VERSION, "1:base").unwrap();
    }

    fn conv(c: &Connection, id: &str, title: &str, updated_at: &str) {
        c.execute(
            "INSERT INTO conversations(id, title, created_at, updated_at, deleted_at)
             VALUES(?1, ?2, ?3, ?3, NULL)
             ON CONFLICT(id) DO UPDATE SET title = excluded.title, updated_at = excluded.updated_at",
            [id, title, updated_at],
        )
        .unwrap();
    }

    fn scalar(c: &Connection, sql: &str) -> String {
        c.query_row(sql, [], |r| r.get::<_, String>(0)).unwrap()
    }

    const SCHEMA: &str = r#"
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE conversations (
    id TEXT PRIMARY KEY, title TEXT NOT NULL,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL, deleted_at TEXT
);
"#;

    #[test]
    fn merge_tolerates_column_skew() {
        // Local (desktop v15): has new_col. Remote (iOS, old schema): doesn't.
        let dir = tempfile::tempdir().unwrap();
        let local_path = dir.path().join("local.db");
        let remote_path = dir.path().join("remote.db");

        let local = Connection::open(&local_path).unwrap();
        init(&local);
        conv(&local, "c1", "local title", "2026-08-21T10:00:00+00:00");

        let remote = Connection::open(&remote_path).unwrap();
        remote.execute_batch(SCHEMA).unwrap();
        remote
            .execute(
                "INSERT INTO meta(key, value, updated_at) VALUES('sync_version', '1:ios', '2026-08-21T10:00:00+00:00')",
                [],
            )
            .unwrap();
        remote
            .execute(
                "INSERT INTO conversations(id, title, created_at, updated_at)
                 VALUES('c2', 'from ios', '2026-08-21T10:00:00+00:00', '2026-08-21T10:00:00+00:00')",
                [],
            )
            .unwrap();
        drop(remote);

        // Add new_col to LOCAL only — simulating desktop upgraded ahead of iOS.
        local
            .execute("ALTER TABLE conversations ADD COLUMN new_col TEXT", [])
            .unwrap();

        // Merge must NOT abort with "no such column" — the intersection skips it.
        let report = merge_remote(&local, &remote_path, TEST_TABLES).unwrap();
        assert_eq!(report.total_inserted(), 1, "B's row must arrive");

        // Verify data integrity on both common columns.
        let title: String = local
            .query_row("SELECT title FROM conversations WHERE id='c2'", [], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(title, "from ios");
    }

    #[test]
    fn reverse_direction_also_tolerates_skew() {
        // Remote has extra_col that local doesn't — SELECT must not fail.
        let dir = tempfile::tempdir().unwrap();
        let a_path = dir.path().join("a.db");
        let b_path = dir.path().join("b.db");
        let a = Connection::open(&a_path).unwrap();
        init(&a);
        conv(&a, "c1", "A", "2026-08-21T10:00:00+00:00");
        drop(a);

        let b = Connection::open(&b_path).unwrap();
        b.execute_batch(SCHEMA).unwrap();
        set_meta(&b, META_SYNC_VERSION, "1:b").unwrap();
        conv(&b, "c1", "B with extra col", "2026-08-21T11:00:00+00:00");
        b.execute("ALTER TABLE conversations ADD COLUMN extra_col TEXT", [])
            .unwrap();
        drop(b);

        let a2 = Connection::open(&a_path).unwrap();
        let report = merge_remote(&a2, &b_path, TEST_TABLES).unwrap();
        assert_eq!(report.total_updated(), 1, "LWW update applied");
        assert_eq!(
            scalar(&a2, "SELECT title FROM conversations WHERE id='c1'"),
            "B with extra col"
        );
    }

    #[test]
    fn lww_compares_instants_across_timestamp_formats() {
        let dir = tempfile::tempdir().unwrap();
        let local_path = dir.path().join("local.db");
        let remote_path = dir.path().join("remote.db");

        let local = Connection::open(&local_path).unwrap();
        init(&local);
        conv(
            &local,
            "c1",
            "lexically larger, temporally older",
            "2026-08-21T10:00:05+00:00",
        );

        let remote = Connection::open(&remote_path).unwrap();
        remote.execute_batch(SCHEMA).unwrap();
        set_meta(&remote, META_SYNC_VERSION, "1:b").unwrap();
        conv(
            &remote,
            "c1",
            "lexically smaller, temporally newer",
            "2026-08-21T10:00:05.100Z",
        );
        drop(remote);

        let report = merge_remote(&local, &remote_path, TEST_TABLES).unwrap();
        assert_eq!(report.total_updated(), 1, "the later instant must win");
        assert_eq!(
            scalar(&local, "SELECT title FROM conversations WHERE id='c1'"),
            "lexically smaller, temporally newer"
        );
    }
}
