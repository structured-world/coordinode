//! A declared `STORAGE COLUMNAR` table whose tree is gone from the disk. Its
//! rows were acknowledged: an open either brings exactly them back from a
//! journal that still holds them, or, without one, refuses. It never serves an empty table,
//! or the rows of the one this one replaced. A table that is gone because it
//! was dropped, or that never took a row, opens.
//!
//! Every store here is the files as a process that ended leaves them, the
//! last journal segment unfinished.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::scope::{STORE_NAMESPACE, Scope};
use coordinode_storage::error::StorageError;
use coordinode_storage::oplog::convert::resolve_entry_ops;
use coordinode_storage::oplog::entry::OplogOp;

use super::backup_tables::{copy_files, run};

const CREATE: &str = "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR";
const ROW: &str = "CREATE (:Trade {id: 2, qty: 20})";

/// What happened to table `Trade`, holding row 1, before the process ended.
#[derive(Clone, Copy)]
enum Change {
    /// It took row 2 as well.
    AnotherRow,
    /// It was dropped.
    Dropped,
    /// It was dropped and made again in one transaction, without a row.
    ReplacedEmpty,
    /// It was dropped and made again with row 2 in one transaction.
    Replaced,
}

impl Change {
    fn name(self) -> &'static str {
        match self {
            Self::AnotherRow => "another-row",
            Self::Dropped => "dropped",
            Self::ReplacedEmpty => "replaced-empty",
            Self::Replaced => "replaced",
        }
    }

    fn named(name: &str) -> Option<Self> {
        [
            Self::AnotherRow,
            Self::Dropped,
            Self::ReplacedEmpty,
            Self::Replaced,
        ]
        .into_iter()
        .find(|change| change.name() == name)
    }

    fn statements(self) -> &'static [&'static str] {
        match self {
            Self::AnotherRow => &[ROW],
            Self::Dropped => &["DROP TABLE Trade"],
            Self::ReplacedEmpty => &["DROP TABLE Trade", CREATE],
            Self::Replaced => &["DROP TABLE Trade", CREATE, ROW],
        }
    }

    /// The rows acknowledged for the table in force; `None` when there is no
    /// table.
    fn rows(self) -> Option<&'static [(i64, i64)]> {
        match self {
            Self::AnotherRow => Some(&[(1, 10), (2, 20)]),
            Self::Dropped => None,
            Self::ReplacedEmpty => Some(&[]),
            Self::Replaced => Some(&[(2, 20)]),
        }
    }

    fn replaces(self) -> bool {
        matches!(self, Self::ReplacedEmpty | Self::Replaced)
    }
}

/// Where the tree of the first `Trade` is once the table is changed.
#[derive(Clone, Copy, PartialEq)]
enum OldTree {
    /// As the change left it.
    Untouched,
    /// Where it was, as a process that ended before the replacement removed
    /// it leaves it.
    Back,
    /// Under the bare name of the table, which names no declaration.
    UnderTheBareName,
}

/// The files of a store whose process ended.
struct Ended {
    /// Holds the store, and a copy of the first table's tree.
    root: tempfile::TempDir,
    /// The id of the first table's tree.
    first: String,
    /// The id of the tree of the table in force.
    tree: String,
}

impl Ended {
    fn dir(&self) -> PathBuf {
        self.root.path().join("store")
    }

    /// The directory of tree `id` in the store.
    fn tree_dir(&self, id: &str) -> PathBuf {
        trees(&self.dir()).join(id)
    }

    fn lose_the_tree(&self) {
        std::fs::remove_dir_all(self.tree_dir(&self.tree)).expect("lose the tree");
    }

    fn put_the_old_tree(&self, place: OldTree) {
        let old = match place {
            OldTree::Untouched => return,
            OldTree::Back => self.tree_dir(&self.first),
            OldTree::UnderTheBareName => self.tree_dir("Trade"),
        };
        assert!(!old.exists(), "nothing is there after the change");
        copy_files(&self.root.path().join("old"), &old);
    }
}

/// The directory the table trees of the store at `dir` lie in.
fn trees(dir: &Path) -> PathBuf {
    dir.join(Scope::Namespace(STORE_NAMESPACE).dir())
        .join("tables")
}

/// How many rows of tree `id` of the namespace `db` is bound to its journal,
/// which every namespace shares, holds.
fn journalled_rows(db: &Database, id: &str) -> usize {
    let entries = db
        .engine()
        .oplog_read_since(0)
        .expect("read the journal")
        .expect("the store keeps a journal");
    let own = db.engine().namespace().as_raw();
    let mut rows = 0;
    for entry in &entries {
        // A row belongs to the namespace whose marker precedes it.
        let mut namespace = None;
        for op in resolve_entry_ops(&entry.ops)
            .expect("decode an entry")
            .iter()
        {
            match op {
                OplogOp::Namespace { id } => namespace = Some(*id),
                OplogOp::ColumnarInsert { table_id, .. }
                    if namespace == Some(own) && table_id == id =>
                {
                    rows += 1;
                }
                _ => {}
            }
        }
    }
    rows
}

/// Set for the child half of [`ended_after`]: the store it changes.
const CHILD_DIR: &str = "COORDINODE_LOST_TABLES_CHILD_DIR";
/// Which [`Change`] the child makes, by [`Change::name`].
const CHILD_CHANGE: &str = "COORDINODE_LOST_TABLES_CHILD_CHANGE";
/// Set when the child purges the journal after the change.
const CHILD_PURGES: &str = "COORDINODE_LOST_TABLES_CHILD_PURGES";
/// Starts the line the child prints the id of the tree in force on.
const CHILD_TREE: &str = "tree-in-force ";

/// A store with table `Other` holding row 9 and table `Trade` holding row 1,
/// after `change` in a process that was then killed. With `purged` the journal
/// no longer holds any row of the table in force.
fn ended_after(change: Change, purged: bool) -> Ended {
    let root = tempfile::tempdir().expect("tempdir");
    let store = root.path().join("store");
    let db = Database::open(&store).expect("open");
    for statement in [
        "CREATE TABLE Other (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
        "CREATE (:Other {id: 9, qty: 90})",
        CREATE,
        "CREATE (:Trade {id: 1, qty: 10})",
    ] {
        run(&db, statement).expect(statement);
    }
    let first = tree_in_force(&db, "Trade");
    drop(db);
    copy_files(&trees(&store).join(&first), &root.path().join("old"));

    let mut child = std::process::Command::new(std::env::current_exe().expect("test binary"));
    child
        .args([
            "--exact",
            "integration::lost_tables::child_changes_a_table_then_aborts",
            "--nocapture",
        ])
        .env(CHILD_DIR, &store)
        .env(CHILD_CHANGE, change.name());
    if purged {
        child.env(CHILD_PURGES, "1");
    }
    let out = child.output().expect("run the child");
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        assert_eq!(
            out.status.signal(),
            Some(super::helpers::CHILD_KILL_SIGNAL),
            "the child must be killed after its change, got {:?}: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let tree = String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|line| line.split_once(CHILD_TREE))
        .map(|(_, tree)| tree.trim().to_owned())
        .expect("the child printed the tree in force");
    if change.replaces() {
        assert_ne!(tree, first, "the table made again has a tree of its own");
    }
    Ended { root, first, tree }
}

/// The id of the tree of `table` as the catalog declares it now.
fn tree_in_force(db: &Database, table: &str) -> String {
    db.engine().table_tree_id(table).expect("the tree's id")
}

/// Child half of [`ended_after`]: the change, checked in the journal, then
/// death without a destructor.
#[test]
fn child_changes_a_table_then_aborts() {
    let Some(store) = std::env::var_os(CHILD_DIR) else {
        return;
    };
    let change = std::env::var(CHILD_CHANGE).expect("the change to make");
    let change = Change::named(&change).expect("a known change");
    let purged = std::env::var_os(CHILD_PURGES).is_some();
    let open = || Database::open(Path::new(&store)).expect("open");

    let mut db = open();
    let txn = db.begin_transaction().expect("begin");
    for statement in change.statements() {
        db.execute_in_transaction(txn, statement, None)
            .expect(statement);
    }
    db.commit_transaction(txn).expect("commit");
    let tree = tree_in_force(&db, "Trade");
    let rows = change.rows().map_or(0, <[_]>::len);
    if rows > 0 {
        assert_eq!(journalled_rows(&db, &tree), rows, "journalled before");
    }
    if purged {
        // The close finishes the segment that holds the change.
        drop(db);
        db = open();
        db.engine()
            .oplog_purge_expired(4_000_000_000, u64::MAX)
            .expect("purge");
        assert_eq!(journalled_rows(&db, &tree), 0, "the purge took the rows");
    }
    println!("{CHILD_TREE}{tree}");
    super::helpers::die_killed();
}

/// The rows of `table`, by id; `None` when the catalog declares none.
fn rows_of(db: &mut Database, table: &str) -> Result<Option<Vec<(i64, i64)>>, String> {
    let declared = db
        .label_schemas()
        .map_err(|e| format!("read the catalog: {e}"))?
        .into_iter()
        .any(|schema| schema.name == table && schema.is_columnar());
    if !declared {
        return Ok(None);
    }
    let found = db
        .execute_cypher(&format!(
            "MATCH (t:{table}) RETURN t.id AS id, t.qty AS qty"
        ))
        .map_err(|e| format!("read {table}: {e}"))?;
    let mut rows = Vec::with_capacity(found.len());
    for row in &found {
        match (row.get("id"), row.get("qty")) {
            (Some(Value::Int(id)), Some(Value::Int(qty))) => rows.push((*id, *qty)),
            other => return Err(format!("{table} holds {other:?}")),
        }
    }
    rows.sort_unstable();
    Ok(Some(rows))
}

/// Whether the one instance `db` holds exactly `trade`, and the table nothing
/// was done to. `Err` says what it holds instead.
fn holds(db: &mut Database, trade: Option<&[(i64, i64)]>) -> Result<(), String> {
    let found = rows_of(db, "Trade")?;
    if found.as_deref() != trade {
        return Err(format!("Trade holds {found:?}, acknowledged {trade:?}"));
    }
    let other = rows_of(db, "Other")?;
    if other.as_deref() != Some(&[(9, 90)]) {
        return Err(format!("Other holds {other:?}"));
    }
    Ok(())
}

/// What a refused open must leave as it found it: the journals (a purge may
/// have left none) and the checkpoints byte for byte, and which trees the
/// tables have.
fn evidence(dir: &Path) -> (BTreeMap<PathBuf, Vec<u8>>, BTreeSet<PathBuf>) {
    let mut files = BTreeMap::new();
    let mut dirs = vec![
        dir.join("oplog"),
        dir.join("local-journal"),
        coordinode_storage::engine::rebuild::checkpoint_root(dir),
    ];
    while let Some(at) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&at) else {
            assert!(!at.exists(), "list {at:?}");
            continue;
        };
        for entry in entries {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                dirs.push(path);
            } else {
                let bytes = std::fs::read(&path).expect("read a journal file");
                files.insert(path, bytes);
            }
        }
    }
    let tables = std::fs::read_dir(trees(dir))
        .expect("list the trees")
        .map(|entry| entry.expect("entry").path())
        .collect();
    (files, tables)
}

/// Open `ended`, whose table in force lost its tree, twice. A journal that
/// holds the table's whole history (`provable`) gives exactly the acknowledged
/// rows, both times. Without it both opens are refused, naming the tree and
/// leaving what tells of the loss as it was, whatever tree lies under the bare
/// name. Returns what was wrong.
fn judge_a_loss(ended: &Ended, change: Change, provable: bool) -> Vec<String> {
    let dir = ended.dir();
    let bare = ended.tree_dir("Trade").exists();
    let mut wrong = Vec::new();
    for nth in 0..2 {
        let before = evidence(&dir);
        match Database::open(&dir) {
            Ok(mut db) => {
                if !provable {
                    wrong.push(format!("open {nth}: opened with nothing to restore from"));
                }
                if let Err(found) = holds(&mut db, change.rows()) {
                    wrong.push(format!("open {nth}: {found}"));
                }
            }
            Err(error) if provable => {
                wrong.push(format!(
                    "open {nth}: refused what the journal holds: {error}"
                ));
            }
            Err(error) => {
                let unprovable = match error.storage_cause() {
                    Some(StorageError::CoverageUnprovable { .. }) => !bare,
                    Some(StorageError::TableTreeUndeclared { .. }) => bare,
                    _ => false,
                };
                if !unprovable || !error.to_string().contains(&ended.tree) {
                    wrong.push(format!("open {nth}: refused for another reason: {error}"));
                }
                if evidence(&dir) != before {
                    wrong.push(format!("open {nth}: the refused store changed"));
                }
            }
        }
    }
    wrong
}

/// Lose the tree of the table in force after `change`, the replaced one's
/// being where `old` says, and judge both opens.
fn assert_no_row_is_lost_in_silence(change: Change, purged: bool, old: OldTree) {
    let ended = ended_after(change, purged);
    ended.lose_the_tree();
    ended.put_the_old_tree(old);
    let wrong = judge_a_loss(&ended, change, !purged);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Bug prevented: the open made an empty tree in place of the lost one and
/// served the table without the rows its journal still held.
#[test]
fn a_lost_tables_journalled_rows_are_not_read_as_absent() {
    assert_no_row_is_lost_in_silence(Change::AnotherRow, false, OldTree::Untouched);
}

/// Bug prevented: with the journal purged nothing tells the rows any more,
/// and the open served the table empty.
#[test]
fn a_lost_table_behind_a_purged_journal_refuses_the_open() {
    assert_no_row_is_lost_in_silence(Change::AnotherRow, true, OldTree::Untouched);
}

/// Bug prevented: as for a table never replaced, for one that replaced
/// another in the transaction that wrote its row.
#[test]
fn a_lost_replacements_journalled_row_is_not_read_as_absent() {
    assert_no_row_is_lost_in_silence(Change::Replaced, false, OldTree::Untouched);
}

/// Bug prevented: as above, with nothing left to restore the row from.
#[test]
fn a_lost_replacement_behind_a_purged_journal_refuses_the_open() {
    assert_no_row_is_lost_in_silence(Change::Replaced, true, OldTree::Untouched);
}

/// Bug prevented: with only the replaced table's tree left, the open served
/// the one in force empty, without the row its journal still held.
#[test]
fn a_replaced_tables_tree_does_not_answer_for_a_journalled_one() {
    assert_no_row_is_lost_in_silence(Change::Replaced, false, OldTree::Back);
}

/// Bug prevented: as above, with nothing left to restore the row from.
#[test]
fn a_replaced_tables_tree_does_not_answer_behind_a_purged_journal() {
    assert_no_row_is_lost_in_silence(Change::Replaced, true, OldTree::Back);
}

/// A tree under the bare name says nothing of whose rows it holds. Bug
/// prevented: it was taken for the lost tree of the table in force, whose own
/// row the journal still held.
#[test]
fn a_tree_under_the_bare_name_does_not_answer_for_a_journalled_table() {
    assert_no_row_is_lost_in_silence(Change::Replaced, false, OldTree::UnderTheBareName);
}

/// Bug prevented: as above, with nothing left to restore the row from.
#[test]
fn a_tree_under_the_bare_name_does_not_answer_behind_a_purged_journal() {
    assert_no_row_is_lost_in_silence(Change::Replaced, true, OldTree::UnderTheBareName);
}

/// Bug prevented: a replacement without a row leaves nothing but its
/// declaration in the journal, so the open took the replaced table's tree for
/// its own and served rows of a dropped table.
#[test]
fn an_empty_replacement_does_not_take_the_replaced_tables_rows() {
    assert_no_row_is_lost_in_silence(Change::ReplacedEmpty, false, OldTree::Back);
}

/// Bug prevented: with both trees gone the table got one under the replaced
/// table's id. It must have its own again, and be empty.
#[test]
fn an_empty_replacement_without_any_tree_gets_its_own_back() {
    let ended = ended_after(Change::ReplacedEmpty, false);
    ended.lose_the_tree();
    let wrong = judge_a_loss(&ended, Change::ReplacedEmpty, true);
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(ended.tree_dir(&ended.tree).is_dir());
    assert!(!ended.tree_dir(&ended.first).exists());
}

/// A table declared and given a row in a transaction that was rolled back, and
/// then again, with another row, in one that committed: only the second's row
/// is the table's, whether its tree is there or is made again from the
/// journal, on both opens, and whether or not a table was dropped for it. Bug
/// prevented: rows went to the tree and the journal as they were written, so
/// the rolled back row was served, or brought back, with the committed one.
#[test]
fn a_rolled_back_declaration_leaves_no_row_to_the_next_one() {
    let mut wrong = Vec::new();
    for replaces in [false, true] {
        for loses in [false, true] {
            let case = format!("replaces {replaces}, loses its tree {loses}");
            let root = tempfile::tempdir().expect("tempdir");
            let tree = {
                let db = Database::open(root.path()).expect("open");
                let mut declare = vec![CREATE];
                if replaces {
                    run(&db, CREATE).expect(CREATE);
                    run(&db, "CREATE (:Trade {id: 1, qty: 10})").expect("row 1");
                    declare.insert(0, "DROP TABLE Trade");
                }
                let attempt = |row: &str| {
                    let txn = db.begin_transaction().expect("begin");
                    for statement in declare.iter().copied().chain([row]) {
                        db.execute_in_transaction(txn, statement, None)
                            .expect(statement);
                    }
                    txn
                };
                let undone = attempt("CREATE (:Trade {id: 3, qty: 30})");
                db.rollback_transaction(undone).expect("roll back");
                db.commit_transaction(attempt(ROW)).expect("commit");
                let tree = tree_in_force(&db, "Trade");
                assert_eq!(journalled_rows(&db, &tree), 1, "{case}: journalled");
                tree
            };
            if loses {
                std::fs::remove_dir_all(trees(root.path()).join(&tree)).expect("lose the tree");
            }
            for nth in 0..2 {
                match Database::open(root.path()) {
                    Ok(mut db) => {
                        let found = rows_of(&mut db, "Trade");
                        if found != Ok(Some(vec![(2, 20)])) {
                            wrong.push(format!("{case}, open {nth}: Trade holds {found:?}"));
                        }
                    }
                    Err(error) => wrong.push(format!("{case}, open {nth}: refused: {error}")),
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The engine of the store at `dir` alone, without the repair that follows a
/// database's open: what a process killed between the two leaves behind.
pub(super) fn open_storage(dir: &Path) -> coordinode_storage::engine::core::StorageEngine {
    use coordinode_storage::engine::config::{
        Durability, EndpointConfig, Media, StorageConfig, Tier,
    };

    let endpoint = EndpointConfig::new("default", dir, Media::Hdd, Durability::Durable, Tier::Warm);
    coordinode_storage::engine::core::StorageEngine::open_embedded(
        &StorageConfig::with_endpoints(vec![endpoint]),
        std::sync::Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new()),
    )
    .expect("open the storage")
}

/// The rebuild a lost table is owed is on disk before anything is made in its
/// place: an open that ends before the rebuild leaves it owed, a caller that
/// does not repair is told so, and the next database open gives the rows back
/// and owes nothing.
#[test]
fn a_lost_table_stays_owed_until_it_is_rebuilt() {
    let change = Change::Replaced;
    let ended = ended_after(change, false);
    ended.lose_the_tree();
    ended.put_the_old_tree(OldTree::Back);
    let owed = vec![(STORE_NAMESPACE, ended.tree.clone())];
    for nth in 0..2 {
        let engine = open_storage(&ended.dir());
        assert_eq!(
            engine.pending_table_rebuilds().expect("intents"),
            owed,
            "open {nth}"
        );
        assert!(
            matches!(
                engine.deployment().refuse_owed_rebuild(),
                Err(StorageError::RebuildOwed { .. })
            ),
            "open {nth}"
        );
    }

    let mut db = Database::open(ended.dir()).expect("open");
    assert_eq!(holds(&mut db, change.rows()), Ok(()));
    let engine = db.engine();
    assert!(engine.pending_table_rebuilds().expect("intents").is_empty());
    engine
        .deployment()
        .refuse_owed_rebuild()
        .expect("nothing is owed");
}

/// A store with a checkpoint that holds row 1 of `Trade`, whose journal,
/// purged up to what the checkpoint needs, has `since` and row 2 after it, and
/// whose tree of `Trade` is gone, and the first entry that journal holds.
/// `before` runs ahead of the checkpoint.
fn lost_since_a_checkpoint(
    before: impl FnOnce(&Database),
    since: impl FnOnce(&Database),
) -> (tempfile::TempDir, u64) {
    lost_behind_a_purge(before, since, false)
}

/// [`lost_since_a_checkpoint`], the journal purged of what the checkpoint
/// needs as well when `of_all`: the entry is then the first it will hold.
fn lost_behind_a_purge(
    before: impl FnOnce(&Database),
    since: impl FnOnce(&Database),
    of_all: bool,
) -> (tempfile::TempDir, u64) {
    let root = tempfile::tempdir().expect("tempdir");
    let open = || Database::open(root.path()).expect("open");
    {
        let db = open();
        run(&db, CREATE).expect(CREATE);
        run(&db, "CREATE (:Trade {id: 1, qty: 10})").expect("row 1");
        before(&db);
    }
    // The close finished the segment that holds the declaration.
    let checkpoint = {
        let db = open();
        let checkpoint = db.checkpoint(1).expect("checkpoint");
        since(&db);
        run(&db, ROW).expect(ROW);
        checkpoint
    };
    let (tree, first) = {
        let db = open();
        let engine = db.engine();
        let entries = || {
            let read = engine.oplog_read_since(0).expect("read the journal");
            read.expect("a journal")
        };
        let end = entries().last().expect("an entry").index + 1;
        let from = if of_all {
            u64::MAX
        } else {
            engine.checkpoint_replay_floor(&checkpoint).expect("floor")
        };
        engine
            .oplog_purge_expired(4_000_000_000, from)
            .expect("purge");
        let tree = tree_in_force(&db, "Trade");
        assert_eq!(
            journalled_rows(&db, &tree),
            usize::from(!of_all),
            "at most the row since the checkpoint is left"
        );
        let first = entries().first().map_or(end, |entry| entry.index);
        assert!(first > 0, "the journal's beginning is purged");
        (tree, first)
    };
    std::fs::remove_dir_all(trees(root.path()).join(tree)).expect("lose the tree");
    (root, first)
}

/// Behind a purged journal the latest checkpoint is a source as well: with
/// the entries since, it gives every row of a lost table, on both opens.
#[test]
fn a_lost_table_behind_a_purged_journal_comes_back_from_the_checkpoint() {
    let (root, _) = lost_since_a_checkpoint(|_| (), |_| ());
    for nth in 0..2 {
        let mut db = Database::open(root.path()).expect("open");
        assert_eq!(
            rows_of(&mut db, "Trade"),
            Ok(Some(vec![(1, 10), (2, 20)])),
            "open {nth}"
        );
    }
}

/// The next checkpoint got no further than its directory before the process
/// ended: the one before it is still the source, on both opens. Bug
/// prevented: the unfinished one was taken for the latest, without a copy of
/// the table, and the store was refused.
#[test]
fn a_lost_table_comes_back_past_a_checkpoint_cut_short() {
    use coordinode_storage::engine::rebuild::{CHECKPOINT_PREFIX, checkpoint_root};

    let (root, _) = lost_since_a_checkpoint(|_| (), |_| ());
    let cut_short = format!("{CHECKPOINT_PREFIX}{:020}", 1);
    std::fs::create_dir(checkpoint_root(root.path()).join(cut_short)).expect("cut short");
    for nth in 0..2 {
        let mut db = Database::open(root.path())
            .unwrap_or_else(|error| unreachable!("open {nth}: refused: {error}"));
        assert_eq!(
            rows_of(&mut db, "Trade"),
            Ok(Some(vec![(1, 10), (2, 20)])),
            "open {nth}"
        );
    }
}

/// Bug prevented: a table of the same name dropped and made again in another
/// namespace since the checkpoint was taken for a change of the lost one, and
/// the store was refused. Both tables have exactly their rows, on both opens.
#[cfg(feature = "tenancy")]
#[test]
fn another_namespaces_table_of_the_name_does_not_refuse_the_checkpoint() {
    let (root, _) = lost_since_a_checkpoint(
        |db| {
            db.create_namespace("other").expect("create other");
            let other = db.session("other").expect("session of other");
            run(&other, CREATE).expect(CREATE);
            run(&other, "CREATE (:Trade {id: 5, qty: 50})").expect("row 5");
        },
        |db| {
            let other = db.session("other").expect("session of other");
            for statement in [
                "DROP TABLE Trade",
                CREATE,
                "CREATE (:Trade {id: 6, qty: 60})",
            ] {
                run(&other, statement).expect(statement);
            }
        },
    );
    let mut wrong = Vec::new();
    for nth in 0..2 {
        let mut db = match Database::open(root.path()) {
            Ok(db) => db,
            Err(error) => {
                wrong.push(format!("open {nth}: refused: {error}"));
                continue;
            }
        };
        let found = rows_of(&mut db, "Trade");
        if found != Ok(Some(vec![(1, 10), (2, 20)])) {
            wrong.push(format!("open {nth}: Trade holds {found:?}"));
        }
        let mut other = db.session("other").expect("session of other");
        let found = rows_of(&mut other, "Trade");
        if found != Ok(Some(vec![(6, 60)])) {
            wrong.push(format!("open {nth}: Trade of other holds {found:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The lost table was dropped and made again since the checkpoint, which holds
/// its predecessor's rows and shows by its catalog that the table came later.
/// The journal holds everything since, so both opens give exactly the row of
/// the table in force and none of its predecessor's. Bug prevented: the open
/// was refused for the beginning of a journal the table has no entry in.
#[test]
fn a_checkpoint_of_the_replaced_table_does_not_answer_for_a_lost_one() {
    let (root, _) = lost_since_a_checkpoint(|_| (), make_again);
    let mut wrong = Vec::new();
    for nth in 0..2 {
        match Database::open(root.path()) {
            Ok(mut db) => {
                let found = rows_of(&mut db, "Trade");
                if found != Ok(Some(vec![(2, 20)])) {
                    wrong.push(format!("open {nth}: Trade holds {found:?}"));
                }
            }
            Err(error) => wrong.push(format!("open {nth}: refused: {error}")),
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Drop table `Trade` and make it again, in two transactions.
fn make_again(db: &Database) {
    for statement in ["DROP TABLE Trade", CREATE] {
        run(db, statement).expect(statement);
    }
}

/// The latest checkpoint of the store at `dir`.
fn checkpoint_of(dir: &Path) -> PathBuf {
    use coordinode_storage::engine::rebuild::{checkpoint_root, latest_checkpoint};

    latest_checkpoint(&checkpoint_root(dir))
        .expect("list the checkpoints")
        .expect("a checkpoint")
}

/// What proves that the lost table came after the checkpoint is itself gone.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Unproven {
    /// The checkpoint's catalog has a damaged block.
    CatalogDamaged,
    /// There is no checkpoint.
    NoCheckpoint,
    /// The journal lost every entry since the checkpoint.
    JournalPurged,
    /// The table is the checkpoint's own, only changed since, and the
    /// checkpoint lost its tree of it.
    OnlyChanged,
}

/// The other direction: with any part of that proof gone, the row the journal
/// still tells of may not be all the table held. Both opens are refused for
/// what the journal no longer holds, naming the table's own tree, and leave the
/// journal, the trees and the checkpoint as they were.
#[test]
fn a_lost_table_not_proved_to_be_newer_than_the_checkpoint_refuses_the_open() {
    let mut wrong = Vec::new();
    for unproven in [
        Unproven::CatalogDamaged,
        Unproven::NoCheckpoint,
        Unproven::JournalPurged,
        Unproven::OnlyChanged,
    ] {
        let (root, first) = lost_behind_a_purge(
            |_| (),
            |db| {
                if unproven == Unproven::OnlyChanged {
                    let change = "ALTER LABEL Trade SET SCHEMA FLEXIBLE";
                    run(db, change).expect(change);
                } else {
                    make_again(db);
                }
            },
            unproven == Unproven::JournalPurged,
        );
        let checkpoint = checkpoint_of(root.path());
        match unproven {
            Unproven::CatalogDamaged => {
                let damaged = damage_tables(&checkpoint.join(catalog_files()), |_, _| true);
                assert!(damaged > 0, "a table of the checkpoint's catalog");
            }
            Unproven::NoCheckpoint => {
                std::fs::remove_dir_all(&checkpoint).expect("lose the checkpoint");
            }
            Unproven::JournalPurged => {}
            Unproven::OnlyChanged => {
                let mut lost = 0;
                for tree in std::fs::read_dir(trees(&checkpoint)).expect("list the trees") {
                    let tree = tree.expect("entry").path();
                    std::fs::remove_dir_all(tree).expect("lose the checkpoint's tree");
                    lost += 1;
                }
                assert_eq!(lost, 1, "the checkpoint's one table");
            }
        }
        for nth in 0..2 {
            let before = evidence(root.path());
            match Database::open(root.path()) {
                Ok(mut db) => {
                    let found = rows_of(&mut db, "Trade");
                    wrong.push(format!("{unproven:?}, open {nth}: Trade holds {found:?}"));
                }
                Err(error) => {
                    let named = matches!(
                        error.storage_cause(),
                        Some(StorageError::CoverageUnprovable { tree, from: 0, to, .. })
                            if tree.starts_with("Trade@") && *to == first
                    );
                    if !named {
                        wrong.push(format!("{unproven:?}, open {nth}: {error}"));
                    }
                }
            }
            if evidence(root.path()) != before {
                wrong.push(format!("{unproven:?}, open {nth} changed the store"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Where a store, and a checkpoint of it, has the files of its Schema tree.
fn catalog_files() -> PathBuf {
    coordinode_storage::engine::scope::store_tree(Partition::Schema)
        .dir()
        .join("tables")
}

/// Damage the first data block of every file of the Schema tree of the store at
/// `dir` its latest checkpoint does not hold; how many there were. The
/// checkpoint may share the others with the store.
fn damage_the_catalog_since_the_checkpoint(dir: &Path) -> usize {
    let held = checkpoint_of(dir).join(catalog_files());
    assert!(held.is_dir(), "the checkpoint holds the catalog's files");
    damage_tables(&dir.join(catalog_files()), |name, bytes| {
        std::fs::read(held.join(name)).map_or(true, |held| held != bytes)
    })
}

/// Damage the first data block of every table file in `dir` that `chosen`
/// takes, by its name and bytes; how many there were.
fn damage_tables(dir: &Path, chosen: impl Fn(&std::ffi::OsStr, &[u8]) -> bool) -> usize {
    use lsm_tree::file::TableDirEntry;

    let mut damaged = 0;
    for entry in std::fs::read_dir(dir).expect("list the catalog's files") {
        let entry = entry.expect("entry");
        let name = entry.file_name();
        let is_table = matches!(
            TableDirEntry::classify(&name.to_string_lossy()),
            TableDirEntry::Table(_)
        );
        let mut bytes = std::fs::read(entry.path()).expect("read a table");
        // Files made ahead for later tables are empty.
        if !is_table || bytes.is_empty() || !chosen(&name, &bytes) {
            continue;
        }
        let layout = lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes))
            .expect("the table's layout");
        let data = layout.toc().section(b"data").expect("data section").pos();
        bytes[usize::try_from(data).expect("position")] ^= 0xFF;
        // A file of its own, whoever else had a link to the old one.
        std::fs::remove_file(entry.path()).expect("remove the table");
        std::fs::write(entry.path(), &bytes).expect("write the damaged table");
        damaged += 1;
    }
    damaged
}

/// The rows of table `Trade` in force, `None` when it is dropped.
type Trades = Option<Vec<(i64, i64)>>;

/// Run `before`, take a checkpoint, run `since`, damage what the catalog took
/// since the checkpoint and lose the tree of `Trade`, if it is in force. Opens
/// the store twice and returns where it held anything but `trades` and the row
/// of table `Later`.
fn beside_a_damaged_catalog(before: &[&str], since: &[&str], trades: &Trades) -> Vec<String> {
    let root = tempfile::tempdir().expect("tempdir");
    let store = root.path().join("store");
    let tree = {
        let db = Database::open(&store).expect("open");
        for statement in before {
            run(&db, statement).expect(statement);
        }
        // Flushed, so the files written after the checkpoint hold only what
        // came after it.
        db.persist().expect("flush what the checkpoint holds");
        db.checkpoint(1).expect("checkpoint");
        for statement in since {
            run(&db, statement).expect(statement);
        }
        db.persist().expect("flush what came since");
        let tree = tree_in_force(&db, "Trade");
        if let Some(rows) = trades {
            assert_eq!(journalled_rows(&db, &tree), rows.len(), "journalled");
        }
        tree
    };
    assert!(
        damage_the_catalog_since_the_checkpoint(&store) > 0,
        "a table of the catalog written since the checkpoint"
    );
    if trades.is_some() {
        std::fs::remove_dir_all(trees(&store).join(tree)).expect("lose the tree");
    }
    // On a copy, for the store's own first open to be the one judged: the
    // catalog does need a repair.
    {
        let copy = root.path().join("copy");
        copy_files(&store, &copy);
        let engine = open_storage(&copy);
        let catalog = coordinode_storage::engine::scope::store_tree(Partition::Schema);
        // The damaged block holds the tree's coverage record too, and a tree
        // without one it can read is owed a rebuild.
        let owed = engine.pending_rebuilds().expect("intents");
        assert_eq!(owed, [catalog], "the catalog is owed a repair");
    }

    let mut wrong = Vec::new();
    for nth in 0..2 {
        let mut db = match Database::open(&store) {
            Ok(db) => db,
            Err(error) => {
                wrong.push(format!("open {nth}: refused: {error}"));
                continue;
            }
        };
        let later = Some(vec![(5, 50)]);
        for (table, rows) in [("Trade", trades), ("Later", &later)] {
            let found = rows_of(&mut db, table);
            if found.as_ref() != Ok(rows) {
                wrong.push(format!("open {nth}: {table} holds {found:?}"));
            }
        }
    }
    wrong
}

const LATER: [&str; 2] = [
    "CREATE TABLE Later (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
    "CREATE (:Later {id: 5, qty: 50})",
];

/// Bug prevented: while the catalog itself awaits its repair, a table without
/// its tree is not judged, the open served it empty, and only the next one
/// found the loss. The journal here holds everything and there is a checkpoint
/// as well, so the first open already gives exactly the acknowledged rows, and
/// so does the second. The lost table is declared once in what the damage
/// spared and once in what it took.
#[test]
fn a_lost_table_beside_a_damaged_catalog_is_whole_at_the_first_open() {
    let lost = [CREATE, "CREATE (:Trade {id: 1, qty: 10})"];
    let trades = Some(vec![(1, 10), (2, 20)]);
    let before = beside_a_damaged_catalog(&lost, &[&LATER[..], &[ROW]].concat(), &trades);
    let since = beside_a_damaged_catalog(&LATER, &[&lost[..], &[ROW]].concat(), &trades);
    assert!(
        before.is_empty() && since.is_empty(),
        "declared before the checkpoint: {before:#?}, since: {since:#?}"
    );
}

/// The other direction: the change of the table is in what the damage took, and
/// the checkpoint holds the first table. One dropped since does not come back,
/// and one made again since has its own row and none of the first one's.
#[test]
fn a_table_changed_in_a_damaged_catalog_is_judged_by_the_repaired_one() {
    let first = [&LATER[..], &[CREATE, "CREATE (:Trade {id: 1, qty: 10})"]].concat();
    let dropped = beside_a_damaged_catalog(&first, &["DROP TABLE Trade"], &None);
    let again = ["DROP TABLE Trade", CREATE, ROW];
    let again = beside_a_damaged_catalog(&first, &again, &Some(vec![(2, 20)]));
    assert!(
        dropped.is_empty() && again.is_empty(),
        "dropped: {dropped:#?}, made again: {again:#?}"
    );
}

/// The other direction: what a store looks like after a table went, or was
/// made again, as it should. Each opens, twice, with exactly the tables and
/// the rows in force; a dropped table is not declared, an empty one is.
#[test]
fn a_dropped_or_empty_table_does_not_refuse_the_open() {
    let mut wrong = Vec::new();
    for purged in [false, true] {
        for (name, change, old) in [
            ("dropped", Change::Dropped, OldTree::Untouched),
            (
                "made again, empty",
                Change::ReplacedEmpty,
                OldTree::Untouched,
            ),
            (
                "made again, empty, the old tree left",
                Change::ReplacedEmpty,
                OldTree::Back,
            ),
            (
                "made again, the old tree left",
                Change::Replaced,
                OldTree::Back,
            ),
            (
                "dropped, a tree under the bare name",
                Change::Dropped,
                OldTree::UnderTheBareName,
            ),
            (
                "made again, a tree under the bare name",
                Change::Replaced,
                OldTree::UnderTheBareName,
            ),
        ] {
            let ended = ended_after(change, purged);
            ended.put_the_old_tree(old);
            for nth in 0..2 {
                let found = match Database::open(ended.dir()) {
                    Ok(mut db) => holds(&mut db, change.rows()),
                    Err(error) => Err(format!("refused: {error}")),
                };
                if let Err(found) = found {
                    wrong.push(format!("{name}, purged {purged}, open {nth}: {found}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
