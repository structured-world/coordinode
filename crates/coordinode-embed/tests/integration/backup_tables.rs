//! What a physical backup holds of `STORAGE COLUMNAR` tables changed while
//! it is taken: a table's rows, its creation and its drop each land in steps
//! no single commit gathers, and a backup holds each whole or not at all,
//! or is refused when the store itself was left half changed.
//!
//! The races run on a store without a journal of its own (a group member's
//! storage is one): with a journal, the backup's copy of it replays what
//! the trees taken lack, and a step left out of the trees comes back.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::Path;
use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_embed::Database;
use coordinode_storage::engine::config::{
    Durability, EndpointConfig, FlushPolicy, Media, StorageConfig, Tier,
};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::local_pipeline::OwnedLocalProposalPipeline;
use coordinode_storage::error::StorageError;

/// How long a paused step waits for the backup it races to finish: the
/// backup taken in the window finishes well inside it; one that waits for
/// the step lets it go on once it passes.
const PAUSE: Duration = Duration::from_secs(1);

/// A database at `dir` over a store with no journal of its own. Its commits
/// are not synced one by one: without a journal each would flush and sync
/// every tree, which on a loaded host held a paused step's tail for half a
/// minute, past the bound a backup waits for it. What these races check is
/// held by the set of trees until the step commits, synced or not, and a
/// backup takes the memtables with the tables.
fn journal_less(dir: &Path) -> Arc<Database> {
    let oracle = Arc::new(TimestampOracle::new());
    let mut config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    config.flush_policy = FlushPolicy::Manual;
    let engine = Arc::new(
        StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).expect("open the store"),
    );
    assert!(!engine.has_journal(), "a store with no journal of its own");
    let pipeline: Arc<dyn coordinode_core::txn::proposal::ProposalPipeline> =
        Arc::new(OwnedLocalProposalPipeline::new(&engine));
    Arc::new(Database::from_engine(dir, engine, oracle, pipeline).expect("open"))
}

/// Run `query` on `db` from any thread.
pub(super) fn run(db: &Database, query: &str) -> Result<(), coordinode_embed::DatabaseError> {
    db.execute_cypher_shared(query, None, None, None, None)
        .map(drop)
}

/// The ids of the trees tables of the name `table`, any declaration of it,
/// have on the disk of the store at `dir`.
pub(super) fn trees_of(dir: &Path, table: &str) -> Vec<String> {
    use coordinode_storage::engine::scope::{STORE_NAMESPACE, Scope};

    let trees = dir
        .join(Scope::Namespace(STORE_NAMESPACE).dir())
        .join("tables");
    let entries = match std::fs::read_dir(&trees) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(e) => panic!("list {trees:?}: {e}"),
    };
    let mut ids: Vec<String> = entries
        .map(|entry| entry.expect("entry").file_name())
        .map(|name| name.into_string().expect("a tree's id"))
        .filter(|id| coordinode_storage::columnar::table_of_tree(id) == table)
        .collect();
    ids.sort_unstable();
    ids
}

/// How many rows the tree of `table`, as the catalog declares it now, holds.
fn rows_in_tree(db: &Database, table: &str) -> usize {
    let id = db.engine().table_tree_id(table).expect("the tree's id");
    assert!(
        db.engine().columnar_table_tree(&id).is_some(),
        "{table} has its tree {id}"
    );
    db.engine()
        .columnar_scan(&id, u64::MAX)
        .expect("scan")
        .len()
}

/// The tables the catalog of the database at `dir` declares and the table
/// trees it holds agree: no table without its tree, no tree without its
/// table. Returns how many rows `table` has, none when it is not there.
fn open_consistent(dir: &Path, table: &str) -> usize {
    rows_held(dir, table).len()
}

/// The ids of the rows of `table`, with the check of [`open_consistent`].
pub(super) fn rows_held(dir: &Path, table: &str) -> Vec<i64> {
    let mut db = Database::open(dir).expect("the store opens");
    let declared = db
        .label_schemas()
        .expect("catalog")
        .into_iter()
        .any(|schema| schema.name == table && schema.is_columnar());
    let id = db.engine().table_tree_id(table).expect("the tree's id");
    let tree = db.engine().columnar_table_tree(&id).is_some();
    assert_eq!(
        declared, tree,
        "the store holds {table} declared {declared}, its tree {tree}"
    );
    if !declared {
        return Vec::new();
    }
    ids(&db
        .execute_cypher(&format!("MATCH (t:{table}) RETURN t.id AS id"))
        .expect("read the table"))
}

/// Take a backup of `db` into `target` on its own thread once `started`
/// tells a step is paused, and tell `finished` when it is done.
fn backup_racing(
    db: &Arc<Database>,
    target: std::path::PathBuf,
    started: mpsc::Receiver<()>,
    finished: mpsc::Sender<()>,
) -> std::thread::JoinHandle<Result<std::path::PathBuf, coordinode_embed::DatabaseError>> {
    let db = Arc::clone(db);
    std::thread::spawn(move || {
        started
            .recv_timeout(Duration::from_secs(10))
            .expect("the step paused");
        let taken = db.physical_backup(&target).map(|_| target);
        // The paused step may have gone on already.
        let _told = finished.send(()).is_ok();
        taken
    })
}

/// A backup taken while a drop has committed and removed the table's tree,
/// the drop's hold on the trees not yet given back, waits for it: it holds the
/// table with its rows or not at all, never declared without a tree.
#[test]
fn a_backup_waits_for_a_drop_between_its_tree_and_its_catalog() {
    let dir = tempfile::tempdir().expect("tempdir");
    let backups = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    run(
        &db,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
    )
    .expect("create");
    run(&db, "CREATE (:Trade {id: 1, qty: 10})").expect("row");

    let (paused, started) = mpsc::channel();
    let (finished, backup_done) = mpsc::channel::<()>();
    let resumed = Arc::new(std::sync::Mutex::new(None));
    db.engine().set_table_dropped_hook(Some(Box::new({
        let resumed = Arc::clone(&resumed);
        move || {
            let _told = paused.send(()).is_ok();
            let _done = backup_done.recv_timeout(PAUSE).is_ok();
            *resumed.lock().unwrap() = Some(std::time::Instant::now());
        }
    })));
    let backup = backup_racing(&db, backups.path().join("b"), started, finished);
    run(&db, "DROP TABLE Trade").expect("dropped");
    // How long the drop held the set of trees after its pause.
    let tail = resumed.lock().unwrap().map(|at| at.elapsed());
    let target = match backup.join().expect("backup") {
        Ok(target) => target,
        Err(e) => panic!("taken: {e:?}; the drop went on for {tail:?} after its pause"),
    };
    db.engine().set_table_dropped_hook(None);

    open_consistent(&target, "Trade");
}

/// A backup taken while the commit of a statement writing several rows of a
/// table is applying them waits for it: it holds all of its rows or none.
/// Bug prevented: it held the rows written so far.
#[test]
fn a_backup_holds_a_statement_writing_rows_whole() {
    let dir = tempfile::tempdir().expect("tempdir");
    let backups = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    run(
        &db,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
    )
    .expect("create");

    let (paused, started) = mpsc::channel();
    let (finished, backup_done) = mpsc::channel::<()>();
    let mut first = true;
    db.engine().set_columnar_row_hook(Some(Box::new(move || {
        if !std::mem::replace(&mut first, false) {
            return;
        }
        let _told = paused.send(()).is_ok();
        let _done = backup_done.recv_timeout(PAUSE).is_ok();
    })));
    let backup = backup_racing(&db, backups.path().join("b"), started, finished);
    run(
        &db,
        "UNWIND [1, 2, 3] AS i CREATE (:Trade {id: i, qty: i * 10})",
    )
    .expect("written");
    let target = backup.join().expect("backup").expect("taken");
    db.engine().set_columnar_row_hook(None);

    let rows = open_consistent(&target, "Trade");
    assert!(
        rows == 0 || rows == 3,
        "the statement is in the backup whole or not at all: {rows} rows"
    );
}

/// A statement that commits rows of a table after a backup pinned its trees
/// is not in the backup, though its entry reached the journal before the
/// backup copied the journal: the journal copy ends where the trees were
/// taken. Every row the backup holds also answers by its key. Bug prevented:
/// the copy of the journal ran on past the pins and replayed some of the
/// statement's rows.
#[test]
fn a_backup_journal_ends_at_its_pins() {
    let dir = tempfile::tempdir().expect("tempdir");
    let backups = tempfile::tempdir().expect("tempdir");
    let db = Arc::new(Database::open(dir.path()).expect("open"));
    assert!(db.engine().has_journal(), "a store with its own journal");
    run(
        &db,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
    )
    .expect("create");

    let (pinned, trees_pinned) = mpsc::channel();
    let (landed, first_landed) = mpsc::channel();
    let (finished, backup_done) = mpsc::channel::<()>();
    db.engine().set_trees_pinned_hook(Some(Box::new(move || {
        let _told = pinned.send(()).is_ok();
        // The statement's rows land before the backup goes on.
        let _landed = first_landed.recv_timeout(PAUSE).is_ok();
    })));
    let mut first = true;
    db.engine().set_columnar_row_hook(Some(Box::new(move || {
        if !std::mem::replace(&mut first, false) {
            return;
        }
        let _told = landed.send(()).is_ok();
        let _done = backup_done.recv_timeout(PAUSE).is_ok();
    })));
    let statement = {
        let db = Arc::clone(&db);
        std::thread::spawn(move || {
            trees_pinned
                .recv_timeout(Duration::from_secs(10))
                .expect("the backup pinned its trees");
            run(
                &db,
                "UNWIND [1, 2, 3] AS i CREATE (:Trade {id: i, qty: i * 10})",
            )
        })
    };
    let target = backups.path().join("b");
    db.physical_backup(&target).expect("taken");
    let _told = finished.send(()).is_ok();
    statement.join().expect("statement").expect("written");
    db.engine().set_trees_pinned_hook(None);
    db.engine().set_columnar_row_hook(None);

    let rows = open_consistent(&target, "Trade");
    assert_eq!(rows, 0, "the statement started after the pins");
    let mut copy = Database::open(&target).expect("the backup opens");
    for id in 1..=3 {
        let by_key = copy
            .execute_cypher(&format!("MATCH (t:Trade {{id: {id}}}) RETURN t.id AS id"))
            .expect("read by key")
            .len();
        assert_eq!(by_key, 0, "row {id} is not in the backup by its key");
    }
}

/// A drop whose transaction rolls back leaves the table as it was: its row,
/// its tree and a backup of both, and it takes new rows.
/// Bug prevented: the drop removed the tree at once, and the rollback left
/// the table declared with every row gone.
#[test]
fn a_rolled_back_drop_keeps_the_table_and_its_rows() {
    let dir = tempfile::tempdir().expect("tempdir");
    let backups = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    run(
        &db,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
    )
    .expect("create");
    run(&db, "CREATE (:Trade {id: 1, qty: 10})").expect("row");

    let txn = db.begin_transaction().expect("begin");
    db.execute_in_transaction(txn, "DROP TABLE Trade", None)
        .expect("drop in the transaction");
    db.rollback_transaction(txn).expect("rollback");

    let target = backups.path().join("b");
    db.physical_backup(&target).expect("backup");
    assert_eq!(open_consistent(&target, "Trade"), 1, "the backup");
    run(&db, "CREATE (:Trade {id: 2, qty: 20})").expect("a row after the rollback");
    drop(db);
    let db = journal_less(dir.path());
    assert_eq!(rows_in_tree(&db, "Trade"), 2, "both rows after a reopen");
}

/// A store whose catalog declares a table that has no tree is not backed up:
/// the backup is refused, naming the table, and leaves nothing; a row
/// written to the table is refused too rather than written to a new tree
/// under its name.
#[test]
fn a_backup_of_a_table_without_its_tree_is_refused() {
    let dir = tempfile::tempdir().expect("tempdir");
    let backups = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    run(
        &db,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
    )
    .expect("create");
    let tree = db.engine().table_tree_id("Trade").expect("the tree's id");
    db.engine()
        .drop_columnar_table(&tree)
        .expect("lose the tree");

    let refused = db
        .physical_backup(&backups.path().join("b"))
        .expect_err("a store whose catalog and trees disagree is not backed up");
    assert!(
        matches!(
            refused.storage_cause(),
            Some(StorageError::CatalogMismatch { namespace, declared_only, trees_only })
                if *namespace == db.engine().namespace()
                    && declared_only.as_slice() == std::slice::from_ref(&tree)
                    && trees_only.is_empty()
        ),
        "refused naming the namespace and its table declared without a tree: {refused:?}"
    );
    assert!(
        !backups.path().join("b").exists(),
        "the refused backup left nothing"
    );
    let row = run(&db, "CREATE (:Trade {id: 2, qty: 20})")
        .expect_err("no new tree stands in for the lost one");
    assert!(
        matches!(
            row.storage_cause(),
            Some(StorageError::TableTreeMissing { table }) if table == "Trade"
        ),
        "{row:?}"
    );
}

/// A table created in a transaction that rolls back leaves no tree: the store
/// is backed up, and the name is free for a table with none of its rows. One
/// created and dropped in the same transaction leaves none either.
#[test]
fn a_rolled_back_creation_leaves_no_tree() {
    const CREATE: &str = "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR";
    let dir = tempfile::tempdir().expect("tempdir");
    let backups = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());

    let txn = db.begin_transaction().expect("begin");
    for statement in [CREATE, "CREATE (:Trade {id: 1, qty: 10})"] {
        db.execute_in_transaction(txn, statement, None)
            .expect(statement);
    }
    assert_eq!(trees_of(dir.path(), "Trade").len(), 1, "made for it");
    db.rollback_transaction(txn).expect("rollback");
    assert!(trees_of(dir.path(), "Trade").is_empty());

    let txn = db.begin_transaction().expect("begin");
    for statement in [CREATE, "DROP TABLE Trade"] {
        db.execute_in_transaction(txn, statement, None)
            .expect(statement);
    }
    assert!(trees_of(dir.path(), "Trade").is_empty());
    db.commit_transaction(txn).expect("commit");

    let target = backups.path().join("b");
    db.physical_backup(&target).expect("backup");
    assert_eq!(open_consistent(&target, "Trade"), 0);
    run(&db, CREATE).expect("the name is free");
    assert_eq!(
        rows_in_tree(&db, "Trade"),
        0,
        "no row of the table rolled back"
    );
}

/// While one transaction creates a table, another creating one of the name
/// neither gets its tree nor, by failing, removes it.
#[test]
fn a_table_being_created_is_no_one_elses() {
    const CREATE: &str = "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR";
    let dir = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    let first = db.begin_transaction().expect("begin");
    let second = db.begin_transaction().expect("begin");
    for statement in [CREATE, "CREATE (:Trade {id: 1, qty: 10})"] {
        db.execute_in_transaction(first, statement, None)
            .expect(statement);
    }
    let refused = db
        .execute_in_transaction(second, CREATE, None)
        .expect_err("the name is taken for as long as the first is undecided");
    assert!(
        matches!(
            refused,
            coordinode_embed::DatabaseError::TransactionConflict { .. }
        ),
        "{refused:?}"
    );
    // The statement's failure ended the transaction; nothing to roll back.
    let _ended = db.rollback_transaction(second).is_ok();
    db.commit_transaction(first).expect("commit");
    assert_eq!(rows_in_tree(&db, "Trade"), 1, "the first keeps its row");
}

/// The ids `rows` name, sorted.
fn ids(rows: &[coordinode_query::executor::row::Row]) -> Vec<i64> {
    let mut ids: Vec<i64> = rows
        .iter()
        .map(|row| match row.get("id") {
            Some(coordinode_core::graph::types::Value::Int(id)) => *id,
            other => panic!("an id: {other:?}"),
        })
        .collect();
    ids.sort_unstable();
    ids
}

/// While a transaction has a table replaced, another writes to the one it
/// replaces. Each reads its own rows alone, and a rollback leaves the old
/// table with every row written to it.
/// Bug prevented: the rows a transaction reads back from a table it made
/// bring in those another wrote under the same name.
#[test]
fn a_replaced_table_and_the_one_in_force_keep_their_rows_apart() {
    const CREATE: &str = "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR";
    const READ: &str = "MATCH (t:Trade) RETURN t.id AS id";
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    run(&db, CREATE).expect("create");
    run(&db, "CREATE (:Trade {id: 1, qty: 10})").expect("row");

    let txn = db.begin_transaction().expect("begin");
    for statement in [
        "DROP TABLE Trade",
        CREATE,
        "CREATE (:Trade {id: 3, qty: 30})",
    ] {
        db.execute_in_transaction(txn, statement, None)
            .expect(statement);
    }
    run(&db, "CREATE (:Trade {id: 9, qty: 90})").expect("another's row");
    let own = db
        .execute_in_transaction(txn, READ, None)
        .expect("own read");
    let others = || {
        db.execute_cypher_shared(READ, None, None, None, None)
            .expect("read")
            .rows
    };
    assert_eq!(ids(&own), [3], "the transaction's own table");
    assert_eq!(ids(&others()), [1, 9], "the table in force");
    db.rollback_transaction(txn).expect("rollback");
    assert_eq!(ids(&others()), [1, 9], "after the rollback");
}

/// A transaction drops a table and creates another of the name, twice over,
/// and writes a row to the last. It reads its own row alone; everyone else
/// reads the old table until it commits. Rolled back, the old table is there
/// with its row, committed, the new one with its own, on a store with a
/// journal and one without, before and after a reopen, and either way a
/// backup taken holds that row.
/// Bug prevented: the old tree went with the drop and a rollback found the
/// table empty, or the new table opened the old one's tree.
#[test]
fn a_table_is_dropped_and_created_again_in_one_transaction() {
    const CREATE: &str = "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR";
    const READ: &str = "MATCH (t:Trade) RETURN t.id AS id";
    for journalled in [false, true] {
        for commits in [false, true] {
            let case = format!("journalled {journalled}, commits {commits}");
            let dir = tempfile::tempdir().expect("tempdir");
            let backups = tempfile::tempdir().expect("tempdir");
            let open = || {
                if journalled {
                    Arc::new(Database::open(dir.path()).expect("open"))
                } else {
                    journal_less(dir.path())
                }
            };
            let read = |db: &Database| {
                ids(&db
                    .execute_cypher_shared(READ, None, None, None, None)
                    .expect("read")
                    .rows)
            };
            let db = open();
            run(&db, CREATE).expect("create");
            run(&db, "CREATE (:Trade {id: 1, qty: 10})").expect("row");

            let txn = db.begin_transaction().expect("begin");
            for statement in [
                "DROP TABLE Trade",
                CREATE,
                "CREATE (:Trade {id: 2, qty: 20})",
                "DROP TABLE Trade",
                CREATE,
                "CREATE (:Trade {id: 3, qty: 30})",
            ] {
                db.execute_in_transaction(txn, statement, None)
                    .expect(statement);
            }
            let own = db
                .execute_in_transaction(txn, READ, None)
                .expect("own read");
            assert_eq!(ids(&own), [3], "{case}: the transaction's own table");
            assert_eq!(read(&db), [1], "{case}: everyone else's");
            let left = if commits {
                db.commit_transaction(txn).expect("commit");
                [3]
            } else {
                db.rollback_transaction(txn).expect("rollback");
                [1]
            };
            assert_eq!(read(&db), left, "{case}");
            let target = backups.path().join("b");
            db.physical_backup(&target).expect("backup");
            assert_eq!(rows_held(&target, "Trade"), left, "{case}: the backup");
            drop(db);

            let db = open();
            assert_eq!(read(&db), left, "{case}: reopened");
            run(&db, "CREATE (:Trade {id: 4, qty: 40})").expect("a later row");
            assert_eq!(read(&db), [left[0], 4], "{case}: a later row");
            run(&db, "DROP TABLE Trade").expect("drop");
            // A tree of any id left without its table refuses the backup.
            let dropped = backups.path().join("dropped");
            db.physical_backup(&dropped).expect("no tree is left");
            assert_eq!(open_consistent(&dropped, "Trade"), 0, "{case}");
            run(&db, CREATE).expect("create once more");
            assert!(read(&db).is_empty(), "{case}: a table of its own");
        }
    }
}

/// A process that ends in the middle of replacing a table, before the commit,
/// opens again with the old table whole: the journalled rows of the
/// replacement reach neither it nor a backup.
#[test]
fn a_replacement_cut_short_leaves_the_old_table() {
    const CREATE: &str = "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR";
    let dir = tempfile::tempdir().expect("tempdir");
    let copies = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    run(&db, CREATE).expect("create");
    run(&db, "CREATE (:Trade {id: 1, qty: 10})").expect("row");
    let txn = db.begin_transaction().expect("begin");
    for statement in [
        "DROP TABLE Trade",
        CREATE,
        "CREATE (:Trade {id: 2, qty: 20})",
    ] {
        db.execute_in_transaction(txn, statement, None)
            .expect(statement);
    }
    // The files as a process ending here leaves them.
    let ended = copies.path().join("ended");
    copy_files(dir.path(), &ended);
    db.rollback_transaction(txn).expect("rollback");
    drop(db);

    let mut db = Database::open(&ended).expect("open after the end");
    let rows = db
        .execute_cypher("MATCH (t:Trade) RETURN t.id AS id")
        .expect("read");
    assert_eq!(ids(&rows), [1]);
    let target = copies.path().join("backup");
    db.physical_backup(&target)
        .expect("nothing of the replacement is left");
    assert_eq!(open_consistent(&target, "Trade"), 1);
}

/// A process that ends between the commit of a drop, or of a replacement, and
/// the removal of the old table's tree leaves that tree. The next open removes
/// it, on a store with a journal and one without, so a backup is taken and
/// holds the replacement's row alone.
/// Bug prevented: nothing told the tree from a table's, and every backup was
/// refused until a table of the name was created and dropped again.
#[test]
fn a_tree_left_after_a_committed_drop_is_removed_at_the_next_open() {
    use coordinode_storage::engine::scope::{STORE_NAMESPACE, Scope};

    const CREATE: &str = "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR";
    let replaced: &[&str] = &[
        "DROP TABLE Trade",
        CREATE,
        "CREATE (:Trade {id: 2, qty: 20})",
    ];
    // Nothing of the name is declared; a columnar table is; a ROW one is.
    let row_table = &[
        "DROP TABLE Trade",
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY)",
    ];
    // The rows of the table, whatever tree they come from: the old one's row
    // has another id and quantity than the replacement's.
    let rows_of = |db: &Database| {
        let rows = db
            .execute_cypher_shared(
                "MATCH (t:Trade) RETURN t.id AS id, t.qty AS qty",
                None,
                None,
                None,
                None,
            )
            .expect("read the table")
            .rows;
        let int = |row: &coordinode_query::executor::row::Row, name| match row.get(name) {
            Some(coordinode_core::graph::types::Value::Int(value)) => *value,
            other => panic!("{name}: {other:?}"),
        };
        rows.iter()
            .map(|row| (int(row, "id"), int(row, "qty")))
            .collect::<Vec<_>>()
    };
    let columnar = |db: &Database| {
        let schemas = db.label_schemas().expect("catalog");
        schemas
            .iter()
            .any(|schema| schema.name == "Trade" && schema.is_columnar())
    };
    for (statements, rows) in [
        (&replaced[..1], &[][..]),
        (replaced, &[(2, 20)][..]),
        (&row_table[..], &[][..]),
    ] {
        for journalled in [false, true] {
            let case = format!("{} statements, journalled {journalled}", statements.len());
            let dir = tempfile::tempdir().expect("tempdir");
            let copies = tempfile::tempdir().expect("tempdir");
            let open = || {
                if journalled {
                    Arc::new(Database::open(dir.path()).expect("open"))
                } else {
                    journal_less(dir.path())
                }
            };
            let kept = copies.path().join("Trade");

            let db = open();
            run(&db, CREATE).expect("create");
            run(&db, "CREATE (:Trade {id: 1, qty: 10})").expect("row");
            let tree = dir
                .path()
                .join(Scope::Namespace(STORE_NAMESPACE).dir())
                .join("tables")
                .join(db.engine().table_tree_id("Trade").expect("the tree's id"));
            drop(db);
            copy_files(&tree, &kept);
            let db = open();
            let txn = db.begin_transaction().expect("begin");
            for statement in statements {
                db.execute_in_transaction(txn, statement, None)
                    .expect(statement);
            }
            db.commit_transaction(txn).expect("commit");
            drop(db);
            assert!(!tree.exists(), "{case}: the commit removed the old tree");
            // As the process ending before that removal leaves it.
            copy_files(&kept, &tree);

            let db = open();
            // The commit is there after the reopen: what is left is only the
            // tree.
            assert_eq!(columnar(&db), !rows.is_empty(), "{case}: the catalog");
            assert_eq!(rows_of(&db), rows, "{case}: reopened");
            assert!(!tree.exists(), "{case}: the open removed it");
            let target = copies.path().join("backup");
            db.physical_backup(&target).expect(&case);
            drop(db);
            assert_eq!(open_consistent(&target, "Trade"), rows.len(), "{case}");
            let copy = Database::open(&target).expect("the backup opens");
            assert_eq!(rows_of(&copy), rows, "{case}: the backup");
        }
    }
}

/// The tree a replacement cut short left beside a table goes with the next
/// drop of the table that commits, without an open in between: a store that
/// removes nothing when it opens has no other way to be rid of it. A drop
/// rolled back removes neither tree, and another table's stays throughout.
#[test]
fn a_committed_drop_takes_what_an_earlier_replacement_left() {
    // The ids of replacements, under identities no label here has.
    const LEFT: &str = "Trade@4000000000";
    const OTHERS: &str = "Trades@4000000000";
    let dir = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    let held = |id: &str| db.engine().columnar_table_tree(id).is_some();
    let tree_of = |table| db.engine().table_tree_id(table).expect("the tree's id");
    let create =
        |name| format!("CREATE TABLE {name} (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR");
    run(&db, &create("Trade")).expect("create");
    run(&db, &create("Trades")).expect("create");
    for id in [LEFT, OTHERS] {
        db.engine().create_columnar_table(id).expect("tree");
    }
    let (trade, trades) = (tree_of("Trade"), tree_of("Trades"));
    let (trade, trades) = (trade.as_str(), trades.as_str());

    let txn = db.begin_transaction().expect("begin");
    db.execute_in_transaction(txn, "DROP TABLE Trade", None)
        .expect("drop");
    db.rollback_transaction(txn).expect("rollback");
    assert_eq!([trade, LEFT, OTHERS].map(held), [true; 3], "rolled back");

    run(&db, "DROP TABLE Trade").expect("drop");
    assert_eq!([trade, LEFT].map(held), [false; 2], "committed");
    assert_eq!([trades, OTHERS].map(held), [true; 2], "another table");
}

/// Copy the files under `from` to `to`.
pub(super) fn copy_files(from: &Path, to: &Path) {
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

/// A transaction that read a table before it was dropped and created again
/// under its name cannot write the old table's row into the new one: the
/// row is refused before it is written, and the new table and a backup of
/// it hold only the new table's rows. Before, the row landed in the new
/// table's tree, and stayed there when the transaction's commit failed.
#[test]
fn a_transaction_never_writes_into_a_table_created_after_it_read() {
    let dir = tempfile::tempdir().expect("tempdir");
    let backups = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    run(
        &db,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
    )
    .expect("create");

    let old = db.begin_transaction().expect("begin");
    db.execute_in_transaction(old, "MATCH (t:Trade) RETURN t.id AS id", None)
        .expect("the old transaction reads the table");
    run(&db, "DROP TABLE Trade").expect("drop");
    run(
        &db,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
    )
    .expect("create again");
    run(&db, "CREATE (:Trade {id: 7, qty: 70})").expect("row of the new table");

    let stale = db
        .execute_in_transaction(old, "CREATE (:Trade {id: 1, qty: 10})", None)
        .expect_err("the old transaction's row is refused");
    // Its row is of the table it read, whose tree went with the drop.
    assert!(
        matches!(
            stale.storage_cause(),
            Some(StorageError::TableTreeMissing { table }) if table == "Trade"
        ),
        "{stale:?}"
    );
    // The statement's failure ended the transaction; nothing to roll back.
    let _ended = db.rollback_transaction(old).is_ok();

    assert_eq!(
        rows_in_tree(&db, "Trade"),
        1,
        "the new table holds its own row only"
    );
    let target = backups.path().join("b");
    db.physical_backup(&target).expect("backup");
    drop(db);
    assert_eq!(open_consistent(&target, "Trade"), 1);
}

/// A transaction writes rows into a table it created itself, though the
/// table's tree is newer than its snapshot, and commits: the table and its
/// row are there after a reopen and in a backup. Before, the commit was
/// refused as a write conflict on the label the table's declaration bound.
#[test]
fn a_transaction_writes_into_a_table_it_created() {
    let dir = tempfile::tempdir().expect("tempdir");
    let backups = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    let txn = db.begin_transaction().expect("begin");
    db.execute_in_transaction(
        txn,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
        None,
    )
    .expect("create in the transaction");
    db.execute_in_transaction(txn, "CREATE (:Trade {id: 1, qty: 10})", None)
        .expect("a row of the table it created");
    db.commit_transaction(txn).expect("commit");

    let target = backups.path().join("b");
    db.physical_backup(&target).expect("backup");
    drop(db);
    assert_eq!(open_consistent(&target, "Trade"), 1, "the backup");
    let db = journal_less(dir.path());
    assert_eq!(
        db.execute_cypher_shared("MATCH (t:Trade) RETURN t.id AS id", None, None, None, None)
            .expect("read the table after a reopen")
            .rows
            .len(),
        1,
        "the table after a reopen"
    );
}

/// A transaction keeps the tree its own creation of a table got: when the
/// table's tree is dropped and made again between that creation and the
/// transaction recording it, a row the transaction writes is refused before
/// it is written, and the new tree holds none of it. Before, the creation's
/// stamp was looked up again by name, found the new tree's, and let the row
/// into it.
#[test]
fn a_transaction_writes_only_into_the_tree_its_creation_got() {
    use coordinode_storage::error::StorageError;

    let dir = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    let (paused_tx, paused) = mpsc::channel::<()>();
    let (go, go_rx) = mpsc::channel::<()>();
    let go_rx = std::sync::Mutex::new(go_rx);
    db.engine().set_table_created_hook(Some(Box::new(move || {
        let _ = paused_tx.send(());
        let _ = go_rx
            .lock()
            .expect("hook lock")
            .recv_timeout(Duration::from_secs(30));
    })));

    let txn = db.begin_transaction().expect("begin");
    let creator = {
        let db = Arc::clone(&db);
        std::thread::spawn(move || {
            db.execute_in_transaction(
                txn,
                "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
                None,
            )
            .map(drop)
        })
    };
    paused
        .recv_timeout(Duration::from_secs(30))
        .expect("the creation got its tree");
    let trees = trees_of(dir.path(), "Trade");
    let [tree] = trees.as_slice() else {
        panic!("one tree: {trees:?}");
    };
    db.engine()
        .drop_columnar_table(tree)
        .expect("drop the tree");
    db.engine()
        .create_columnar_table(tree)
        .expect("make the tree again");
    go.send(()).expect("resume the creation");
    creator
        .join()
        .expect("creator thread")
        .expect("create in the transaction");

    let refused = db
        .execute_in_transaction(txn, "CREATE (:Trade {id: 1, qty: 10})", None)
        .expect_err("the row is refused: the tree is not the one this creation got");
    assert!(
        matches!(
            refused.storage_cause(),
            Some(StorageError::TableCreatedSinceRead { table }) if table == "Trade"
        ),
        "{refused:?}"
    );
    assert!(
        db.engine()
            .columnar_scan(tree, u64::MAX)
            .expect("scan")
            .is_empty(),
        "the new tree holds none of the transaction's rows"
    );
    let _ended = db.rollback_transaction(txn);
}

/// A declaration that builds on a label another transaction declared after
/// this one's snapshot is still refused at commit: only an implicit binding,
/// which declares nothing, is built on past the snapshot.
#[test]
fn a_declaration_over_a_definition_made_since_the_snapshot_conflicts() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    let txn = db.begin_transaction().expect("begin");
    db.execute_in_transaction(txn, "MATCH (n:Note) RETURN n.body AS body", None)
        .expect("read at the snapshot");
    run(&db, "CREATE NODE TYPE Note WITH (body: STRING)").expect("declared since the snapshot");
    db.execute_in_transaction(txn, "ALTER LABEL Note SET SCHEMA FLEXIBLE", None)
        .expect("the statement is staged");
    let refused = db
        .commit_transaction(txn)
        .expect_err("the declaration made since the snapshot is not built on");
    assert!(
        matches!(
            refused,
            coordinode_embed::DatabaseError::TransactionConflict { .. }
        ),
        "{refused:?}"
    );
}

/// A transaction that creates a table keeps its snapshot for everything
/// else: a record it read before another transaction changed it reads as
/// it was, and its own write of that record is refused at commit.
#[test]
fn creating_a_table_moves_no_other_read_past_the_snapshot() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    run(&db, "CREATE (:Account {id: 1, balance: 100})").expect("account");
    let balance = |txn| {
        db.execute_in_transaction(txn, "MATCH (a:Account) RETURN a.balance AS b", None)
            .expect("read the account")[0]
            .get("b")
            .and_then(|v| v.as_int())
    };
    let txn = db.begin_transaction().expect("begin");
    assert_eq!(balance(txn), Some(100));
    run(&db, "MATCH (a:Account) SET a.balance = 250").expect("changed since the snapshot");
    db.execute_in_transaction(
        txn,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
        None,
    )
    .expect("create in the transaction");
    assert_eq!(balance(txn), Some(100), "the snapshot did not move");
    db.execute_in_transaction(txn, "MATCH (a:Account) SET a.balance = 500", None)
        .expect("the write is staged");
    let refused = db
        .commit_transaction(txn)
        .expect_err("the account changed since the snapshot");
    assert!(
        matches!(
            refused,
            coordinode_embed::DatabaseError::TransactionConflict { .. }
        ),
        "{refused:?}"
    );
    assert_eq!(
        db.execute_cypher_shared(
            "MATCH (a:Account) RETURN a.balance AS b",
            None,
            None,
            None,
            None
        )
        .expect("read")
        .rows[0]
            .get("b")
            .and_then(|v| v.as_int()),
        Some(250),
        "the refused transaction applied nothing"
    );
}

/// A table dropped and created again under its name between two backups is
/// in the second one as the table created last, with its own rows only.
#[test]
fn a_backup_holds_a_table_created_again_as_the_new_one() {
    let dir = tempfile::tempdir().expect("tempdir");
    let backups = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    run(
        &db,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
    )
    .expect("create");
    run(&db, "CREATE (:Trade {id: 1, qty: 10})").expect("row");
    let first = backups.path().join("first");
    db.physical_backup(&first).expect("first backup");
    run(&db, "DROP TABLE Trade").expect("drop");
    run(
        &db,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
    )
    .expect("create again");
    run(&db, "CREATE (:Trade {id: 7, qty: 70})").expect("row of the new table");
    run(&db, "CREATE (:Trade {id: 8, qty: 80})").expect("row of the new table");
    let second = backups.path().join("second");
    db.physical_backup(&second).expect("second backup");
    drop(db);

    assert_eq!(open_consistent(&first, "Trade"), 1);
    assert_eq!(open_consistent(&second, "Trade"), 2, "the new table's rows");
}

/// A statement writing many rows of a table holds the set of trees once, not
/// once a row, and a read holds it never.
#[test]
fn a_table_statement_holds_the_set_of_trees_once() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = journal_less(dir.path());
    run(
        &db,
        "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR",
    )
    .expect("create");
    let before = db.engine().tree_set_holds_granted();
    run(
        &db,
        "UNWIND range(1, 200) AS i CREATE (:Trade {id: i, qty: i})",
    )
    .expect("rows");
    assert_eq!(
        db.engine().tree_set_holds_granted() - before,
        1,
        "one hold for the statement's 200 rows"
    );
    let before = db.engine().tree_set_holds_granted();
    let read = db
        .execute_cypher_shared("MATCH (t:Trade) RETURN t.id AS id", None, None, None, None)
        .expect("read");
    assert_eq!(read.rows.len(), 200);
    assert_eq!(
        db.engine().tree_set_holds_granted(),
        before,
        "a read holds nothing"
    );
}
