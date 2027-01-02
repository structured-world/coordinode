//! The rows a transaction stages into `STORAGE COLUMNAR` tables, up to what
//! its commit or its end makes of them.

use super::*;
use crate::engine::config::StorageConfig;
use crate::engine::partition::Partition;
use crate::engine::transaction::{CommitContext, CommitError, Transaction, TransactionState};
use coordinode_core::budget::{BudgetStop, DEFAULT_QUERY_MEMORY_LIMIT, QueryBudget};
use coordinode_core::schema::definition::{
    LabelSchema, PlacementPolicy, StorageLayout, encode_label_current_revision_key,
    encode_label_schema_key,
};
use coordinode_core::schema::label_id::{BindingState, LabelBinding};
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_core::txn::write_concern::WriteConcern;
use std::sync::Arc;
use tempfile::TempDir;

type Rows = Vec<(Vec<u8>, Vec<u8>)>;

fn store() -> (StorageEngine, Arc<TimestampOracle>, TempDir) {
    let dir = TempDir::new().expect("dir");
    let oracle = Arc::new(TimestampOracle::new());
    let config = StorageConfig::single_directory(dir.path());
    let engine = StorageEngine::open_with_oracle(&config, oracle.clone()).expect("open");
    (engine, oracle, dir)
}

/// A transaction reading what is committed now.
fn begin<'a>(engine: &'a StorageEngine, oracle: &'a TimestampOracle) -> Transaction<'a> {
    let view = engine.snapshot();
    Transaction::new(engine, Some(oracle), Timestamp::from_raw(view), Some(view))
}

fn commit(mut txn: Transaction<'_>) -> Result<(), CommitError> {
    let write_concern = WriteConcern::default();
    let ctx = CommitContext {
        write_concern: &write_concern,
        pipeline: None,
        id_gen: None,
    };
    txn.commit(&ctx).map(|_| ())
}

fn label(id: u32) -> LabelId {
    LabelId::new(id).expect("a label id")
}

fn bind(txn: &mut Transaction<'_>, id: u32, state: BindingState) {
    bind_named(txn, "Trade", id, state);
}

fn bind_named(txn: &mut Transaction<'_>, table: &str, id: u32, state: BindingState) {
    let binding = LabelBinding {
        id: label(id),
        revision: 1,
        state,
    };
    let key = encode_label_current_revision_key(table);
    txn.put(Partition::Schema, &key, &binding.encode())
        .expect("bind");
}

/// Declare `Trade` as `id` in `txn`, its tree with it.
fn create(txn: &mut Transaction<'_>, id: u32) {
    create_named(txn, "Trade", id);
}

fn create_named(txn: &mut Transaction<'_>, table: &str, id: u32) {
    let mut schema = LabelSchema::new(table, PlacementPolicy::NodeId);
    schema.set_storage_layout(StorageLayout::Columnar);
    let body = schema.to_msgpack().expect("encode");
    txn.put(
        Partition::Schema,
        &encode_label_schema_key(label(id), 1),
        &body,
    )
    .expect("define");
    bind_named(txn, table, id, BindingState::Declared);
    txn.create_table_tree(table).expect("create");
}

fn stage(txn: &mut Transaction<'_>, id: u32, key: &[u8], value: &[u8]) -> StorageResult<()> {
    txn.put_table_row(("Trade", label(id)), key.to_vec(), value.to_vec())
}

/// `Trade`, declared as `id`, as `txn` reads it now.
fn read(txn: &Transaction<'_>, engine: &StorageEngine, id: u32) -> StorageResult<Rows> {
    let budget = QueryBudget::new(DEFAULT_QUERY_MEMORY_LIMIT);
    let view = Timestamp::from_raw(engine.snapshot());
    let mut rows = Vec::new();
    txn.table_for_each(("Trade", label(id)), view, &budget, |key, value| {
        rows.push((key.to_vec(), value.to_vec()));
        Ok::<(), StorageError>(())
    })?;
    Ok(rows)
}

fn rows(of: &[(&[u8], &[u8])]) -> Rows {
    of.iter().map(|(k, v)| (k.to_vec(), v.to_vec())).collect()
}

/// `Trade` declared as 1, holding `b` and `d`.
fn with_table(engine: &StorageEngine, oracle: &TimestampOracle) {
    let mut txn = begin(engine, oracle);
    create(&mut txn, 1);
    stage(&mut txn, 1, b"d", b"stored").expect("stage");
    stage(&mut txn, 1, b"b", b"stored").expect("stage");
    commit(txn).expect("commit");
}

/// A transaction reads its own rows among the stored ones in key order, each
/// key once and its own value for it; nobody else reads them before the
/// commit, nor ever when it ends without one.
#[test]
fn staged_rows_are_the_transactions_own_until_it_commits() {
    let (engine, oracle, _dir) = store();
    with_table(&engine, &oracle);
    let stored = rows(&[(b"b", b"stored"), (b"d", b"stored")]);
    let merged = rows(&[
        (b"a", b"own"),
        (b"b", b"last"),
        (b"d", b"stored"),
        (b"e", b"own"),
    ]);
    for commits in [false, true] {
        let mut txn = begin(&engine, &oracle);
        for (key, value) in [
            (b"e", b"own".as_slice()),
            (b"b", b"own"),
            (b"a", b"own"),
            (b"b", b"last"),
        ] {
            stage(&mut txn, 1, key, value).expect("stage");
        }
        assert_eq!(read(&txn, &engine, 1).expect("own"), merged);
        let other = begin(&engine, &oracle);
        assert_eq!(read(&other, &engine, 1).expect("other"), stored);
        if commits {
            commit(txn).expect("commit");
        } else {
            drop(txn);
        }
        let after = begin(&engine, &oracle);
        let held = if commits { &merged } else { &stored };
        assert_eq!(&read(&after, &engine, 1).expect("after"), held);
    }
}

/// A row for a table without its tree is refused by name, at the statement
/// or, when the tree goes in between, at the commit, and then nothing of the
/// transaction lands. Bug prevented: a tree made in its place, which hid that
/// the table's rows were gone.
#[test]
fn a_row_is_refused_without_the_tree_of_its_table() {
    let (engine, oracle, _dir) = store();
    with_table(&engine, &oracle);
    let missing = |refused: &StorageError| matches!(refused, StorageError::TableTreeMissing { table } if table == "Trade");

    let mut txn = begin(&engine, &oracle);
    let refused = stage(&mut txn, 2, b"k", b"v").expect_err("no such tree");
    assert!(missing(&refused), "{refused:?}");
    stage(&mut txn, 1, b"k", b"v").expect("stage");
    txn.put(Partition::Node, b"beside", b"v").expect("put");
    engine
        .drop_columnar_table(&tree_id("Trade", label(1)))
        .expect("lose the tree");
    let refused = commit(txn).expect_err("the tree is gone");
    assert!(
        matches!(&refused, CommitError::Storage(e) if missing(e)),
        "{refused:?}"
    );
    assert_eq!(engine.get(Partition::Node, b"beside").expect("read"), None);
    let id = tree_id("Trade", label(1));
    assert!(engine.columnar_table_tree(&id).is_none(), "none is made");
}

/// A table another transaction made after this one's view takes no row of it;
/// one it made itself does.
#[test]
fn a_table_made_since_the_view_takes_no_row_of_it() {
    let (engine, oracle, _dir) = store();
    let mut early = begin(&engine, &oracle);
    with_table(&engine, &oracle);
    let refused = stage(&mut early, 1, b"k", b"v").expect_err("not in its view");
    assert!(
        matches!(&refused, StorageError::TableCreatedSinceRead { table } if table == "Trade"),
        "{refused:?}"
    );
    drop(early);
    let late = begin(&engine, &oracle);
    let stored = rows(&[(b"b", b"stored"), (b"d", b"stored")]);
    assert_eq!(read(&late, &engine, 1).expect("read"), stored);
}

/// A drop takes the rows the transaction staged before it, and a table it
/// declares after takes only those staged since. Ended without a commit, it
/// leaves the first table as it was and no tree of the second.
#[test]
fn a_drop_takes_the_rows_staged_before_it() {
    let (engine, oracle, _dir) = store();
    with_table(&engine, &oracle);
    let (first, second) = (tree_id("Trade", label(1)), tree_id("Trade", label(2)));
    for commits in [false, true] {
        let mut txn = begin(&engine, &oracle);
        stage(&mut txn, 1, b"k", b"before").expect("stage");
        bind(&mut txn, 1, BindingState::Retired);
        txn.drop_table_tree("Trade").expect("drop");
        create(&mut txn, 2);
        stage(&mut txn, 2, b"k", b"after").expect("stage");
        if commits {
            commit(txn).expect("commit");
            let reader = begin(&engine, &oracle);
            let held = read(&reader, &engine, 2).expect("read");
            assert_eq!(held, rows(&[(b"k", b"after")]));
            assert!(engine.columnar_table_tree(&first).is_none());
        } else {
            drop(txn);
            let reader = begin(&engine, &oracle);
            let held = read(&reader, &engine, 1).expect("read");
            assert_eq!(held, rows(&[(b"b", b"stored"), (b"d", b"stored")]));
            assert!(engine.columnar_table_tree(&second).is_none());
        }
    }
}

/// Staged rows count in the size of the transaction holding them, each key
/// once with the value it holds now, until their table is dropped; the size
/// is parked with them. The rows of another table stay counted. A size kept
/// as the rows change and one counted from them are the same.
#[test]
fn staged_rows_count_until_their_table_is_dropped() {
    let (engine, oracle, _dir) = store();
    with_table(&engine, &oracle);
    let mut declare = begin(&engine, &oracle);
    create_named(&mut declare, "Quote", 3);
    commit(declare).expect("commit");

    assert_rows_counted(&engine, &oracle, begin(&engine, &oracle).into_state());
    let mut keeping = begin(&engine, &oracle).into_state();
    keeping.keep_buffered_size();
    assert_rows_counted(&engine, &oracle, keeping);
}

fn assert_rows_counted(
    engine: &StorageEngine,
    oracle: &TimestampOracle,
    mut state: TransactionState,
) {
    for (key, value, size) in [
        (b"k", b"value".as_slice(), 6),
        (b"l", b"", 7),
        (b"k", b"longer value", 14),
        (b"k", b"v", 3),
    ] {
        let mut txn = Transaction::resume(engine, Some(oracle), state);
        stage(&mut txn, 1, key, value).expect("stage");
        state = txn.into_state();
        assert_eq!(state.buffered_bytes(), size);
    }

    let mut txn = Transaction::resume(engine, Some(oracle), state);
    let refused = stage(&mut txn, 2, b"k", b"v").expect_err("no such tree");
    assert!(matches!(refused, StorageError::TableTreeMissing { .. }));
    txn.put_table_row(("Quote", label(3)), b"key".to_vec(), b"kept".to_vec())
        .expect("stage");
    let state = txn.into_state();
    assert_eq!(
        state.buffered_bytes(),
        3 + 7,
        "a refused row is not counted"
    );

    let retire = |state: TransactionState| {
        let mut txn = Transaction::resume(engine, Some(oracle), state);
        bind(&mut txn, 1, BindingState::Retired);
        txn.drop_table_tree("Trade").expect("drop");
        txn.into_state()
    };
    // The same drop in a transaction holding no rows leaves its own writes.
    let own = retire(begin(engine, oracle).into_state()).buffered_bytes();
    assert_eq!(retire(state).buffered_bytes(), own + 7);
}

/// A transaction without a clock writes its rows when it commits, durable
/// with it, and none when it ends otherwise.
#[test]
fn rows_of_a_transaction_without_a_clock_land_at_its_commit() {
    let (engine, _oracle, _dir) = store();
    let mut declare = Transaction::new(&engine, None, Timestamp::from_raw(0), None);
    create(&mut declare, 1);
    commit(declare).expect("commit");
    for commits in [false, true] {
        let now = Timestamp::from_raw(engine.snapshot());
        let mut txn = Transaction::new(&engine, None, now, None);
        stage(&mut txn, 1, b"k", b"v").expect("stage");
        let tree = tree_id("Trade", label(1));
        let stored = || engine.columnar_scan(&tree, u64::MAX).expect("scan");
        assert!(stored().is_empty(), "nothing before the commit");
        if commits {
            commit(txn).expect("commit");
            assert_eq!(stored(), rows(&[(b"k", b"v")]));
        } else {
            drop(txn);
            assert!(stored().is_empty(), "nothing without one");
        }
    }
}

/// A staged row pays for its key and value, and one that adds an entry for
/// what the map of rows allocates for it too. A row staged again adds none,
/// also where one more entry would need another node.
#[test]
fn a_staged_row_pays_for_its_bytes_and_the_nodes_it_adds() {
    const BYTES: u64 = 2;
    let (engine, oracle, _dir) = store();
    with_table(&engine, &oracle);
    let mut txn = begin(&engine, &oracle);
    let budget = Arc::new(QueryBudget::new(DEFAULT_QUERY_MEMORY_LIMIT));
    txn.charge_writes_to(Some(Arc::clone(&budget)));
    let paid = |txn: &mut Transaction<'_>, key: u8| {
        let before = budget.memory_used();
        stage(txn, 1, &[key], b"v").expect("fits");
        budget.memory_used() - before
    };
    // Rows that found room in the nodes there were, and rows that did not.
    let (mut in_place, mut grown) = (0, 0);
    for key in 0..64 {
        match paid(&mut txn, key) {
            BYTES => in_place += 1,
            more => {
                assert!(more > BYTES, "row {key} paid {more}");
                grown += 1;
            }
        }
        assert_eq!(paid(&mut txn, 0), BYTES, "beside {key} rows more");
    }
    assert!(
        in_place > 0 && grown > 1,
        "{in_place} in place, {grown} grown"
    );
}

/// Staged rows count against the statement's memory: past the limit a row is
/// refused, and so is every later one, however small. Bug prevented: rows of
/// a load held in memory without bound.
#[test]
fn staged_rows_are_held_to_the_memory_limit() {
    let (engine, oracle, _dir) = store();
    with_table(&engine, &oracle);
    let mut txn = begin(&engine, &oracle);
    txn.charge_writes_to(Some(Arc::new(QueryBudget::new(4096))));
    stage(&mut txn, 1, b"small", b"v").expect("fits");
    for (key, value) in [(b"large".as_slice(), vec![0u8; 8192]), (b"s", vec![0])] {
        let refused = stage(&mut txn, 1, key, &value).expect_err("past the limit");
        assert!(
            matches!(
                refused,
                StorageError::Budget(BudgetStop::Memory { limit: 4096, .. })
            ),
            "{refused:?}"
        );
    }
}
