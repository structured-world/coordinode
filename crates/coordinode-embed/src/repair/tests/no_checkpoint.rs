//! A store damaged on disk with no checkpoint to rebuild from, opened the
//! ordinary way: what its public reads answer. A record acknowledged before
//! the damage is answered as it was or the read is refused; it is never
//! answered as absent, and a scan never leaves it out in silence.

use std::collections::{BTreeMap, HashMap};

use coordinode_core::graph::types::Value;
use coordinode_query::executor::row::Row;
use coordinode_storage::error::StorageError;

use super::*;
use crate::{Database, DatabaseError};

/// The rows persisted to tables, over several data blocks.
const PERSISTED: i64 = 400;
const PER_STATEMENT: i64 = 20;
/// Makes the rows take several blocks.
const PAD: &str = "a value long enough that a block holds a few dozen of the rows \
                   and the tree has blocks the damage leaves alone";

/// The acknowledged rows, value by node id.
type Rows = BTreeMap<i64, String>;

/// What the damage takes from the `node` tree.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Damage {
    /// The last data block of its rows, and the manifest: the open salvages
    /// the rest, the tree's record of the journal entries it holds included.
    RowsAndManifest,
    /// The first data block of its newest table, where the record of the
    /// journal entries it holds is.
    CoverageRecord,
}

/// One answer to a public read.
#[derive(Debug, PartialEq)]
enum Answer {
    Exact,
    /// Refused for the damage.
    Refused(String),
    /// Answered with anything but what was acknowledged, or failed for a
    /// reason that says nothing of the damage.
    False(String),
}

impl Answer {
    fn failed(error: &DatabaseError) -> Self {
        if names_the_damage(error) {
            Self::Refused(error.to_string())
        } else {
            Self::False(format!("unrelated error: {error}"))
        }
    }
}

/// Whether `error` refuses for damaged data or for history that is gone.
fn names_the_damage(error: &DatabaseError) -> bool {
    error.storage_cause().is_some_and(|cause| {
        cause.is_data_damage()
            || matches!(
                cause,
                StorageError::CoverageUnprovable { .. } | StorageError::TreeUnrecoverable { .. }
            )
    })
}

/// What one ordinary open of the damaged store gave.
#[derive(Debug)]
enum Reopened {
    Refused,
    Served {
        scan: Answer,
        /// Reads by id: how many were refused, and each false answer.
        refused: usize,
        wrong: Vec<(i64, String)>,
    },
}

fn text(row: &Row, column: &str) -> String {
    match row.get(column) {
        Some(Value::String(text)) => text.clone(),
        other => format!("{other:?}"),
    }
}

fn node(row: &Row) -> i64 {
    match row.get("id") {
        Some(Value::Int(id)) => *id,
        other => unreachable!("id(n) is an integer: {other:?}"),
    }
}

/// Create the rows keyed `from..=to` in one statement.
fn create(db: &mut Database, from: i64, to: i64, rows: &mut Rows) {
    let created = db
        .execute_cypher(&format!(
            "UNWIND range({from}, {to}) AS i \
             CREATE (n:Item {{key: i, value: 'value-' + toString(i) + '-{PAD}'}}) \
             RETURN id(n) AS id, n.value AS value"
        ))
        .expect("create");
    rows.extend(created.iter().map(|row| (node(row), text(row, "value"))));
}

fn read_all(db: &mut Database, rows: &Rows) -> Answer {
    match db.execute_cypher("MATCH (n:Item) RETURN id(n) AS id, n.value AS value") {
        Err(e) => Answer::failed(&e),
        Ok(found) => {
            let returned = found.len();
            let found: Rows = found
                .iter()
                .map(|row| (node(row), text(row, "value")))
                .collect();
            // Counted before the map, which hides a row returned twice.
            if returned == rows.len() && found == *rows {
                Answer::Exact
            } else {
                Answer::False(format!(
                    "{returned} rows of {} ids, {} acknowledged",
                    found.len(),
                    rows.len()
                ))
            }
        }
    }
}

fn read_one(db: &mut Database, id: i64, value: &str) -> Answer {
    let found = db.execute_cypher_with_params(
        "MATCH (n:Item) WHERE id(n) = $id RETURN n.value AS value",
        HashMap::from([("id".to_owned(), Value::Int(id))]),
    );
    match found {
        Err(e) => Answer::failed(&e),
        Ok(found) => match found.as_slice() {
            [row] if text(row, "value") == value => Answer::Exact,
            [row] => Answer::False(text(row, "value")),
            rows => Answer::False(format!("{} rows", rows.len())),
        },
    }
}

/// Open the store at `dir` the ordinary way and read every row of `rows`.
/// What the open and the repair said goes to the test's output.
fn reopen(dir: &Path, rows: &Rows) -> Reopened {
    let mut db = match Database::open(dir) {
        Ok(db) => db,
        Err(e) => {
            println!("  open refused: {e}");
            assert!(names_the_damage(&e), "refused for another reason: {e}");
            return Reopened::Refused;
        }
    };
    for repair in db.engine().open_repairs() {
        println!("  repaired {}, lossy: {}", repair.tree, repair.is_lossy());
    }
    let owed = db.engine().pending_rebuilds().expect("intents");
    println!("  still owed a rebuild: {owed:?}");
    let scan = read_all(&mut db, rows);
    let (mut exact, mut refused) = (0, 0);
    let mut wrong = Vec::new();
    for (&id, value) in rows {
        match read_one(&mut db, id, value) {
            Answer::Exact => exact += 1,
            Answer::Refused(e) => {
                if refused == 0 {
                    println!("  read by id refused: {e}");
                }
                refused += 1;
            }
            Answer::False(read) => wrong.push((id, read)),
        }
    }
    println!(
        "  scan: {scan:?}; by id: {exact} exact, {refused} refused, {} false",
        wrong.len()
    );
    Reopened::Served {
        scan,
        refused,
        wrong,
    }
}

/// The tables of the tree at `tree`: number, path and size.
fn tables(tree: &Path) -> Vec<(u64, std::path::PathBuf, u64)> {
    std::fs::read_dir(tree.join("tables"))
        .expect("tables")
        .filter_map(|entry| {
            let entry = entry.expect("entry");
            let name = entry.file_name().to_string_lossy().into_owned();
            let len = entry.metadata().expect("metadata").len();
            match lsm_tree::file::TableDirEntry::classify(&name) {
                lsm_tree::file::TableDirEntry::Table(_) if len > 0 => {
                    Some((name.parse().expect("a numbered table"), entry.path(), len))
                }
                _ => None,
            }
        })
        .collect()
}

/// Do `damage` to the closed store at `dir`.
fn damage(dir: &Path, damage: Damage) {
    let tree = tree_dir(dir, Partition::Node);
    let tables = tables(&tree);
    let victim = match damage {
        Damage::RowsAndManifest => tables.iter().max_by_key(|(_, _, len)| *len),
        Damage::CoverageRecord => tables.iter().max_by_key(|(number, _, _)| *number),
    };
    let (_, path, _) = victim.expect("a table of the tree");
    let mut bytes = std::fs::read(path).expect("read table");
    let archive =
        lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes)).expect("layout");
    let data = archive.toc().section(b"data").expect("data section");
    let (start, len) = (data.pos(), data.len());
    let at = match damage {
        Damage::RowsAndManifest => start + len - 16,
        Damage::CoverageRecord => start,
    };
    bytes[usize::try_from(at).expect("offset")] ^= 0xFF;
    std::fs::write(path, &bytes).expect("damage the table");
    if damage == Damage::RowsAndManifest {
        lose_manifest(&tree);
    }
}

fn copy_files(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).expect("directory");
    for entry in std::fs::read_dir(from).expect("list") {
        let entry = entry.expect("entry");
        let target = to.join(entry.file_name());
        if entry.file_type().expect("kind").is_dir() {
            copy_files(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).expect("copy");
        }
    }
}

/// Open the store left by [`crashed`] twice, reading every row each time.
fn after(harm: Damage, purged: bool) -> [Reopened; 2] {
    let (dir, rows) = crashed(harm, purged);
    [reopen(dir.path(), &rows), reopen(dir.path(), &rows)]
}

/// Acknowledge rows, persist all but the last of them, stop as a crash does
/// and do `damage` to the disk. With `purged`, the journal's ordinary cleanup
/// ran after the persist.
fn crashed(harm: Damage, purged: bool) -> (TempDir, Rows) {
    let live = TempDir::new().expect("tempdir");
    let crashed = TempDir::new().expect("tempdir");
    let mut config = durable_cfg(&live);
    config.oplog_segment_max_entries = 2;
    config.oplog_retention_secs = 1;
    let mut db = Database::open_with_config(config).expect("open");
    let mut rows = Rows::new();
    for from in (1..=PERSISTED).step_by(PER_STATEMENT as usize) {
        create(&mut db, from, from + PER_STATEMENT - 1, &mut rows);
    }
    db.persist().expect("persist");
    if purged {
        let removed = db
            .engine()
            .oplog_purge_expired(4_000_000_000, u64::MAX)
            .expect("purge");
        assert!(removed > 0, "the cleanup removed nothing");
    }
    create(&mut db, PERSISTED + 1, PERSISTED + 1, &mut rows);
    let journal = db.engine().oplog_read_since(0).expect("journal");
    let first = journal.expect("a journal").first().map(|entry| entry.index);
    assert_eq!(first == Some(0), !purged, "the journal starts at {first:?}");
    assert_eq!(rows.len() as i64, PERSISTED + 1);
    assert_eq!(read_all(&mut db, &rows), Answer::Exact, "before the damage");

    // Every acknowledged commit is synced, so the files as they stand are
    // what a crash leaves: the last row is in the journal only.
    copy_files(live.path(), crashed.path());
    drop(db);
    damage(crashed.path(), harm);
    (crashed, rows)
}

/// No read answered anything but what was acknowledged.
fn assert_never_false(opened: &[Reopened; 2]) {
    for (nth, opened) in opened.iter().enumerate() {
        if let Reopened::Served { scan, wrong, .. } = opened {
            assert!(
                !matches!(scan, Answer::False(_)) && wrong.is_empty(),
                "open {nth}: {opened:#?}"
            );
        }
    }
}

/// Every read answered exactly, at both opens.
fn assert_restored(opened: &[Reopened; 2]) {
    for (nth, opened) in opened.iter().enumerate() {
        assert!(
            matches!(
                opened,
                Reopened::Served {
                    scan: Answer::Exact,
                    refused: 0,
                    wrong,
                    ..
                } if wrong.is_empty()
            ),
            "open {nth}: {opened:#?}"
        );
    }
}

/// The journal still holds every entry from the first, so it is enough to
/// bring back the rows of a block the tables lost.
#[test]
fn rows_lost_from_a_table_come_back_from_a_whole_journal() {
    assert_restored(&after(Damage::RowsAndManifest, false));
}

/// The entries of the lost rows are gone from the journal too: nothing can
/// bring them back. Every open says so of the node tree, and leaves what
/// could still be exported of it, and the journal, as it found them.
#[test]
fn rows_lost_behind_a_purged_journal_are_never_read_as_absent() {
    let (dir, _) = crashed(Damage::RowsAndManifest, true);
    // Read past the database's refusal, which a store engine does not make.
    let left = || {
        let engine = open(&dir);
        let node = engine.tree_id(Partition::Node);
        let owed = engine
            .open_repairs()
            .iter()
            .any(|repair| repair.tree == node && repair.is_lossy());
        assert!(owed, "the loss is no longer reported");
        let rows: BTreeMap<Vec<u8>, Vec<u8>> = engine
            .prefix_scan(Partition::Node, b"")
            .expect("scan")
            .map(|guard| {
                let (key, value) = guard.into_owned().expect("row");
                (key, value.to_vec())
            })
            .collect();
        let journal = format!("{:?}", engine.oplog_read_since(0).expect("journal"));
        (node.to_string(), rows, journal)
    };
    let (node, rows, journal) = left();
    assert!(
        !rows.is_empty() && rows.len() <= PERSISTED as usize,
        "{} rows survived",
        rows.len()
    );
    for nth in 0..2 {
        let (tree, reason) = refused_open(dir.path());
        assert_eq!(tree, node, "open {nth}");
        assert_eq!(reason, RebuildRefusal::BeginningLost, "open {nth}");
        let (_, after, journal_after) = left();
        assert!(after == rows, "open {nth}: the surviving rows changed");
        assert!(journal_after == journal, "open {nth}: the journal changed");
    }
}

/// The tree no longer says which entries it holds, and the last row is in the
/// journal only: with the journal whole, it is enough for every row.
#[test]
fn a_lost_coverage_record_loses_no_row_of_a_whole_journal() {
    assert_restored(&after(Damage::CoverageRecord, false));
}

/// As above with the journal's beginning purged: the last row is still in the
/// journal, so it is answered or refused, never left out.
#[test]
fn a_lost_coverage_record_behind_a_purged_journal_hides_no_row() {
    assert_never_false(&after(Damage::CoverageRecord, true));
}
