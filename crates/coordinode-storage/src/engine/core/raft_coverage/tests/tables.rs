//! `STORAGE COLUMNAR` tables on a member of a group: whose tree a table's rows
//! are in as declarations and drops of its name apply, and what each tree
//! records of the log.

use super::*;
use crate::columnar::{ColumnarTableRegistry, tree_id};
use crate::engine::core::{RebuildTarget, write_rebuild_intent};
use coordinode_core::schema::definition::{
    LabelSchema, PlacementPolicy, StorageLayout, encode_label_current_revision_key,
    encode_label_schema_key,
};
use coordinode_core::schema::label_id::{BindingState, LabelBinding, LabelId};

fn label(id: u32) -> LabelId {
    LabelId::new(id).expect("a label id")
}

/// The id of the tree of `Trade` declared as `id`.
fn trade(id: u32) -> String {
    tree_id("Trade", label(id))
}

fn put(key: Vec<u8>, value: Vec<u8>) -> Mutation {
    Mutation::Put {
        partition: PartitionId::Schema,
        key,
        value,
    }
}

fn binding(id: u32, revision: u64, state: BindingState) -> Mutation {
    let binding = LabelBinding {
        id: label(id),
        revision,
        state,
    };
    put(
        encode_label_current_revision_key("Trade"),
        binding.encode().to_vec(),
    )
}

/// The writes declaring `Trade` as `id` at `revision`.
fn declaration(id: u32, revision: u64, layout: StorageLayout) -> [Mutation; 2] {
    let mut schema = LabelSchema::new("Trade", PlacementPolicy::NodeId);
    schema.set_storage_layout(layout);
    [
        put(
            encode_label_schema_key(label(id), revision),
            schema.to_msgpack().expect("encode"),
        ),
        binding(id, revision, BindingState::Declared),
    ]
}

fn create(id: u32) -> Vec<Mutation> {
    crate::engine::scope::store_unit(declaration(id, 1, StorageLayout::Columnar))
}

fn drop_of(id: u32) -> Vec<Mutation> {
    crate::engine::scope::store_unit([binding(id, 1, BindingState::Retired)])
}

fn row_of(id: u32, key: &[u8], value: &[u8]) -> Mutation {
    Mutation::TableRow {
        tree: trade(id),
        label: label(id),
        key: key.to_vec(),
        value: value.to_vec(),
    }
}

fn row(id: u32, key: &[u8], value: &[u8]) -> Vec<Mutation> {
    crate::engine::scope::store_unit([row_of(id, key, value)])
}

fn apply(engine: &StorageEngine, oracle: &TimestampOracle, index: u64, unit: &[Mutation]) {
    engine
        .apply_raft_proposal(unit, oracle.next().as_raw(), index, 0, |_| false)
        .expect("apply");
}

/// The rows a reader finds in `Trade` declared as `id`.
fn rows(engine: &StorageEngine, id: u32) -> Vec<(Vec<u8>, Vec<u8>)> {
    engine.columnar_scan(&trade(id), u64::MAX).expect("scan")
}

fn pair(key: &[u8], value: &[u8]) -> (Vec<u8>, Vec<u8>) {
    (key.to_vec(), value.to_vec())
}

fn registry(engine: &StorageEngine) -> Arc<ColumnarTableRegistry> {
    Arc::clone(engine.columnar().expect("registry"))
}

/// A member whose trees hold the entries below 5.
fn member(dir: &TempDir) -> (StorageEngine, Arc<TimestampOracle>) {
    let (engine, oracle) = open(dir);
    engine
        .reset_raft_coverage(5, b"id-of-4")
        .expect("establish");
    (engine, oracle)
}

fn table(engine: &StorageEngine, id: u32) -> UnitTree<'static> {
    UnitTree::Table {
        namespace: engine.namespace(),
        id: Box::leak(trade(id).into_boxed_str()),
    }
}

/// A member that made none of the trees itself follows a table through its
/// drop and another declaration of the name, each in an entry of its own: the
/// new table is there with no row, and takes its first one. Bug prevented: the
/// new table read the rows of the dropped one, whose tree had its name.
#[test]
fn a_table_declared_again_has_no_row_of_the_dropped_one() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create(1));
    apply(&engine, &oracle, 6, &row(1, b"k", b"qty=10"));
    assert_eq!(rows(&engine, 1), [pair(b"k", b"qty=10")]);

    apply(&engine, &oracle, 7, &drop_of(1));
    apply(&engine, &oracle, 8, &create(2));
    assert!(
        engine.columnar_table_tree(&trade(2)).is_some(),
        "an empty table has its tree"
    );
    assert!(rows(&engine, 2).is_empty(), "{:?}", rows(&engine, 2));

    apply(&engine, &oracle, 9, &row(2, b"k", b"qty=20"));
    assert_eq!(rows(&engine, 2), [pair(b"k", b"qty=20")]);
    // A row of the dropped table, applied late, reaches nobody.
    apply(&engine, &oracle, 10, &row(1, b"late", b"x"));
    assert_eq!(rows(&engine, 2), [pair(b"k", b"qty=20")]);
}

/// One entry may drop a table, declare the next of its name and write to it.
#[test]
fn a_table_replaced_in_one_entry_takes_the_entrys_rows() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create(1));
    apply(&engine, &oracle, 6, &row(1, b"old", b"1"));
    let [body, bound] = declaration(2, 1, StorageLayout::Columnar);
    let unit = crate::engine::scope::store_unit([body, bound, row_of(2, b"new", b"2")]);
    apply(&engine, &oracle, 7, &unit);
    assert_eq!(rows(&engine, 2), [pair(b"new", b"2")]);
}

/// Only the declaration of a columnar table makes a tree: a row table and an
/// attribute change of a table that is there make none.
#[test]
fn no_other_declaration_makes_a_tree() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    let unit = crate::engine::scope::store_unit;
    apply(
        &engine,
        &oracle,
        5,
        &unit(declaration(1, 1, StorageLayout::Row)),
    );
    assert!(registry(&engine).table_ids().is_empty());

    apply(&engine, &oracle, 6, &create(2));
    apply(&engine, &oracle, 7, &row(2, b"k", b"v"));
    let stamp = registry(&engine).stamp(&trade(2));
    apply(
        &engine,
        &oracle,
        8,
        &unit(declaration(2, 2, StorageLayout::Columnar)),
    );
    assert_eq!(registry(&engine).table_ids(), [trade(2)]);
    assert_eq!(registry(&engine).stamp(&trade(2)), stamp, "the same tree");
    assert_eq!(rows(&engine, 2), [pair(b"k", b"v")]);
}

/// The log applied again from before a drop, over a store where the next
/// table of the name already has its row on disk, and so is not given it
/// again: the row stays. Bug prevented: the repeated drop removed the tree by
/// the name both tables had, and the row recorded as held was gone.
#[test]
fn a_log_applied_again_from_before_a_drop_keeps_the_next_tables_rows() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    let entries = [
        (5, create(1)),
        (6, row(1, b"k", b"qty=10")),
        (7, drop_of(1)),
        (8, create(2)),
        (9, row(2, b"k", b"qty=20")),
    ];
    for (index, unit) in &entries {
        apply(&engine, &oracle, *index, unit);
    }
    let coverage = engine.raft_coverage().expect("read");
    assert!(coverage.holds(table(&engine, 2), 9, 0));

    // Only the tables kept what they took: the catalog is applied again.
    for (index, unit) in &entries {
        engine
            .apply_raft_proposal(unit, oracle.next().as_raw(), *index, 0, |tree| {
                tree.partition().is_none() && coverage.holds(tree, *index, 0)
            })
            .expect("apply again");
        engine.raft_durable_floor().expect("floor");
    }
    assert_eq!(rows(&engine, 2), [pair(b"k", b"qty=20")]);
}

/// The tree of a dropped table stays until the drop is on disk and the log
/// is about to let its entries go; the table declared since is not touched.
#[test]
fn a_dropped_tables_tree_goes_with_the_logs_entries() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create(1));
    apply(&engine, &oracle, 6, &row(1, b"k", b"v"));
    apply(&engine, &oracle, 7, &drop_of(1));
    apply(&engine, &oracle, 8, &create(2));
    assert!(engine.columnar_table_tree(&trade(1)).is_some());

    // Its row is past where the trees were last bound: a restart may still be
    // on its way there.
    engine.raft_durable_floor().expect("floor");
    assert!(engine.columnar_table_tree(&trade(1)).is_some());

    engine.fold_raft_coverage(5, 9, b"id-of-8", |_| false);
    engine.raft_durable_floor().expect("floor");
    assert_eq!(registry(&engine).table_ids(), [trade(2)]);
    assert!(rows(&engine, 2).is_empty());
}

/// A declaration whose transaction made the tree here, and has not learned
/// its outcome, finds that tree and settles it.
#[test]
fn a_declaration_takes_the_tree_its_transaction_made() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    let stamp = engine
        .create_undecided_table(&trade(1), None)
        .expect("create");
    let refused = engine.create_undecided_table(&trade(2), None);
    assert!(
        matches!(refused, Err(StorageError::Conflict)),
        "another creation of the name waits its turn: {refused:?}"
    );
    engine.fold_raft_coverage(5, 6, b"id-of-5", |_| false);
    engine.raft_durable_floor().expect("floor");
    assert_eq!(registry(&engine).stamp(&trade(1)), Some(stamp), "not left");

    apply(&engine, &oracle, 6, &create(1));
    assert_eq!(registry(&engine).decided("Trade"), [(trade(1), stamp)]);
    let refused = engine.create_undecided_table(&trade(2), None);
    assert!(
        matches!(refused, Err(StorageError::Conflict)),
        "the name is taken: {refused:?}"
    );
}

/// A snapshot has the tables the catalog had at its cut: the empty one, not
/// the dropped one whose tree is still there, nor one declared after it.
#[test]
fn a_snapshot_has_the_tables_of_its_cut() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    let cut = |engine: &StorageEngine, at| {
        let tables = engine.columnar_tables_at(at).expect("tables");
        tables
            .into_iter()
            .map(|(id, rows)| (id, rows.len()))
            .collect::<Vec<_>>()
    };
    apply(&engine, &oracle, 5, &create(1));
    apply(&engine, &oracle, 6, &row(1, b"k", b"v"));
    let with_the_first = oracle.next().as_raw();
    apply(&engine, &oracle, 7, &drop_of(1));
    let with_none = oracle.next().as_raw();
    apply(&engine, &oracle, 8, &create(2));

    assert_eq!(cut(&engine, u64::MAX), [(trade(2), 0)]);
    assert_eq!(cut(&engine, with_none), []);
    assert_eq!(cut(&engine, with_the_first), [(trade(1), 1)]);
}

/// Where the member stops while a snapshot's tables are installed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stopped {
    Nowhere,
    /// The snapshot's partitions and tables are in place, each with its own
    /// position; the rest of the member's trees stand where they did.
    BeforeTheBinding,
    AfterTheBinding,
}

/// A table an installed snapshot brought answers at the group's closed bound,
/// which stays below the install by this member's clock while nobody writes:
/// refused until the applies stand where the snapshot does, whole from then
/// on, wherever the member stopped in between.
/// Bugs prevented: the rows were written above that bound, and a member that
/// joined by a snapshot read the table as empty; a member stopped before the
/// log was bound took the table to stand where the log does, and served the
/// snapshot's rows as of a bound they are ahead of.
#[test]
fn an_installed_table_serves_the_closed_bound_below_its_install() {
    for stopped in [
        Stopped::Nowhere,
        Stopped::BeforeTheBinding,
        Stopped::AfterTheBinding,
    ] {
        let dir = TempDir::new().expect("dir");
        let (engine, oracle) = open(&dir);
        engine.reset_raft_coverage(0, &[]).expect("establish");
        engine.register_raft_fence(Arc::new(OpenFence));
        apply(&engine, &oracle, 1, &create(1));
        let ts = oracle.next().as_raw();
        let bound = ts + 1;
        apply_put(&engine, 2, ts, b"n", bound);
        assert_eq!(engine.settled_view(), Some(bound), "closed and served");
        engine.fold_raft_coverage(0, 3, b"id-of-2", |_| false);
        engine.persist().expect("persist");
        // The clock moves only as it is asked for the next time.
        while oracle.next().as_raw() <= bound {}

        // The snapshot stands at 5, and its partitions come first.
        let held = vec![pair(b"a", b"1"), pair(b"b", b"2")];
        let install = |engine: &StorageEngine| {
            let position = (5, b"id-of-4".as_slice());
            engine
                .install_raft_image(
                    &[Partition::Node],
                    RowsCopy::of_rows(&snapshot_rows()),
                    position.0,
                    position.1,
                    &[],
                    None,
                )
                .expect("install a partition");
            let tables = vec![(trade(1), held.clone()), (trade(2), Vec::new())];
            engine
                .replace_columnar_tables(tables, |_| Some(position))
                .expect("install the tables");
        };
        let bind = |engine: &StorageEngine| {
            engine
                .bind_raft_log_tree(5, b"id-of-4")
                .expect("bind the tables");
        };
        let refuses = |engine: &StorageEngine, view, id| {
            matches!(
                engine.columnar_scan(&trade(id), view),
                Err(StorageError::SnapshotOutsideRetention { .. })
            )
        };
        let serves_nothing = |engine: &StorageEngine, when: &str| {
            for id in [1, 2] {
                assert!(refuses(engine, bound, id), "{stopped:?}, {when}: {id}");
            }
            assert_eq!(engine.settled_view(), None, "{stopped:?}, {when}");
        };
        install(&engine);
        serves_nothing(&engine, "before the binding");
        assert_eq!(rows(&engine, 1), held, "{stopped:?}: whole at once");
        if stopped != Stopped::BeforeTheBinding {
            bind(&engine);
            serves_nothing(&engine, "after the binding");
        }

        let engine = if stopped == Stopped::Nowhere {
            engine
        } else {
            // Whatever was still in memory got to disk before the stop.
            engine.persist().expect("persist");
            drop(engine);
            let (engine, _) = open(&dir);
            engine.register_raft_fence(Arc::new(OpenFence));
            // As the state machine opens: it goes on from the trees that are
            // furthest behind, below the snapshot.
            let coverage = engine.raft_coverage().expect("read");
            assert_eq!(
                coverage.resume_point(),
                Some((3, b"id-of-2".as_slice())),
                "{stopped:?}"
            );
            for id in [1, 2] {
                let tree = table(&engine, id);
                assert!(coverage.holds(tree, 4, 0), "{stopped:?}: {id} is at 5");
                assert!(!coverage.holds(tree, 5, 0), "{stopped:?}: {id} is at 5");
            }
            engine.bind_unfolded_trees(&coverage).expect("bind");
            engine.reload_closure_frontier().expect("reload");
            engine.serve_reopened_trees(3).expect("serve");
            serves_nothing(&engine, "reopened behind the snapshot");
            if stopped == Stopped::BeforeTheBinding {
                // The snapshot is taken again.
                install(&engine);
                bind(&engine);
            }
            engine
        };
        assert!(engine.has_trees_to_serve(5), "{stopped:?}");
        engine.serve_replaced_trees(5).expect("serve");
        assert_eq!(engine.settled_view(), Some(bound), "{stopped:?}");
        let at = |view, id| engine.columnar_scan(&trade(id), view).expect("scan");
        assert_eq!(at(bound, 1), held, "{stopped:?}");
        assert_eq!(at(bound, 2), [], "{stopped:?}");
        assert!(
            refuses(&engine, ts - 1, 1),
            "{stopped:?}: a view older than the served one"
        );
    }
}

/// An install that fails leaves a table that is there with what it held, and
/// one it was to make unknown: neither an empty table nor a part of its rows
/// is there to read. The next install gives both.
#[test]
fn a_failed_install_shows_no_unfilled_table() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create(1));
    apply(&engine, &oracle, 6, &row(1, b"k", b"v"));

    // Rows out of their order: no table can be written from them.
    let unwritable = vec![pair(b"b", b"2"), pair(b"a", b"1")];
    for id in [1, 2] {
        let mut tables = vec![(trade(id), unwritable.clone())];
        if id == 2 {
            tables.push((trade(1), vec![pair(b"new", b"1")]));
        }
        let failed = engine.replace_columnar_tables(tables, |_| None);
        assert!(
            matches!(failed, Err(StorageError::Engine(_))),
            "{id}: {failed:?}"
        );
        assert_eq!(rows(&engine, 1), [pair(b"k", b"v")], "{id}");
        assert_eq!(registry(&engine).table_ids(), [trade(1)], "{id}");
    }

    let whole = vec![pair(b"a", b"1"), pair(b"b", b"2")];
    let tables = vec![(trade(1), whole.clone()), (trade(2), whole.clone())];
    engine
        .replace_columnar_tables(tables, |_| None)
        .expect("install");
    assert_eq!(rows(&engine, 1), whole);
    assert_eq!(rows(&engine, 2), whole);
}

/// A table that came further along than its snapshot keeps that position when
/// the log is bound to the snapshot's, and is not served before the applies
/// get there. One made while the snapshot was installed is brought to it.
#[test]
fn a_table_installed_ahead_of_its_snapshot_waits_for_the_applies() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = open(&dir);
    engine.reset_raft_coverage(0, &[]).expect("establish");
    engine.register_raft_fence(Arc::new(OpenFence));
    let ts = oracle.next().as_raw();
    let bound = ts + 1;
    apply_put(&engine, 1, ts, b"n", bound);
    while oracle.next().as_raw() <= bound {}

    let held = vec![pair(b"a", b"1")];
    engine
        .replace_columnar_tables(vec![(trade(1), held.clone())], |id| {
            assert_eq!(id, trade(1));
            Some((9, b"id-of-8".as_slice()))
        })
        .expect("install");
    engine
        .create_undecided_table(&trade(2), None)
        .expect("create");
    engine.bind_raft_log_tree(5, b"id-of-4").expect("bind");
    let base = |id| {
        let tree = engine.columnar_table_tree(&trade(id)).expect("tree");
        let held = TreeCoverage::read(&tree, Domain::Raft).expect("read");
        held.base().map(|(next, payload)| (next, payload.to_vec()))
    };
    assert_eq!(base(1), Some((9, b"id-of-8".to_vec())));
    assert_eq!(base(2), Some((5, b"id-of-4".to_vec())));

    engine.serve_replaced_trees(5).expect("serve");
    assert_eq!(engine.settled_view(), None, "the table is at 9");
    assert!(matches!(
        engine.columnar_scan(&trade(1), bound),
        Err(StorageError::SnapshotOutsideRetention { .. })
    ));
    assert!(!engine.has_trees_to_serve(8));
    assert!(engine.has_trees_to_serve(9));
    engine.serve_replaced_trees(9).expect("serve");
    assert_eq!(engine.settled_view(), Some(bound));
    assert_eq!(engine.columnar_scan(&trade(1), bound).expect("scan"), held);
}

/// A table's tree records the entries it takes as a partition's does: from
/// the bound it was made at, each by its own marker, until a fold; and the
/// log is applied again from the furthest behind of them all.
#[test]
fn a_tables_tree_records_the_logs_entries() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create(1));
    apply(&engine, &oracle, 6, &row(1, b"a", b"1"));
    let coverage = engine.raft_coverage().expect("read");
    let tree = table(&engine, 1);
    assert!(coverage.holds(tree, 4, 0), "below its bound");
    assert!(coverage.holds(tree, 6, 0), "its row's entry");
    assert!(
        !coverage.holds(tree, 5, 0),
        "an entry with none of its rows"
    );
    assert!(!coverage.holds(tree, 6, 1), "another proposal of the entry");
    assert!(!coverage.holds(table(&engine, 9), 4, 0), "no such table");

    // One further along keeps its base.
    let held = engine.columnar_table_tree(&trade(1)).expect("tree");
    coverage::write_table_fold(&held, Domain::Raft, 9, b"id-of-8", [], engine.next_seqno());
    engine.fold_raft_coverage(5, 7, b"id-of-6", |_| false);
    let base = |tree: &lsm_tree::AnyTree| {
        let held = TreeCoverage::read(tree, Domain::Raft).expect("read");
        held.base().map(|(next, _)| next)
    };
    assert_eq!(base(&held), Some(9));

    // One behind holds the log for all.
    coverage::write_table_fold(&held, Domain::Raft, 6, b"id-of-5", [], engine.next_seqno());
    let coverage = engine.raft_coverage().expect("read");
    assert_eq!(coverage.resume_point(), Some((6, b"id-of-5".as_slice())));
    assert_eq!(engine.raft_durable_floor().expect("floor"), 6);
    engine.fold_raft_coverage(5, 8, b"id-of-7", |_| false);
    assert_eq!(base(&held), Some(8));
}

/// A fold keeps the markers of entries it does not reach.
#[test]
fn a_fold_of_a_table_keeps_the_later_markers() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create(1));
    apply(&engine, &oracle, 6, &row(1, b"a", b"1"));
    apply(&engine, &oracle, 9, &row(1, b"b", b"2"));
    engine.fold_raft_coverage(5, 8, b"id-of-7", |_| false);
    let coverage = engine.raft_coverage().expect("read");
    let tree = table(&engine, 1);
    assert!(coverage.holds(tree, 7, 0), "below the base");
    assert!(!coverage.holds(tree, 8, 0));
    assert!(coverage.holds(tree, 9, 0), "its marker stays");
}

/// A partition replaced by a peer's rows moves alone: a table beside it keeps
/// its rows and its place in the log, so the log is still applied to it from
/// there. Bug prevented: a table recorded as holding entries only the
/// replaced partition had.
#[test]
fn a_partition_rebuilt_beside_a_table_leaves_it_where_it_stands() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create(1));
    apply(&engine, &oracle, 6, &row(1, b"k", b"v"));

    let repair = engine
        .begin_partition_rebuild(Partition::Node, &snapshot_rows())
        .expect("replace");
    engine
        .finish_raft_rebuild(repair, 9, b"id-of-8")
        .expect("finish");
    let coverage = engine.raft_coverage().expect("read");
    assert!(coverage.holds(engine.tree_id(Partition::Node), 8, 0));
    let tree = table(&engine, 1);
    assert!(coverage.holds(tree, 6, 0), "its row's entry");
    assert!(!coverage.holds(tree, 8, 0), "an entry of the partition's");
    assert_eq!(rows(&engine, 1), [pair(b"k", b"v")]);

    apply(&engine, &oracle, 8, &row(1, b"later", b"v"));
    assert_eq!(rows(&engine, 1), [pair(b"k", b"v"), pair(b"later", b"v")]);
}

/// A table without a record of the log stands where the others do, and is
/// bound there when the state machine opens.
#[test]
fn a_table_without_a_record_is_bound_with_the_others() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = member(&dir);
    apply(&engine, &oracle, 5, &create(1));
    let held = engine.columnar_table_tree(&trade(1)).expect("tree");
    held.remove(Domain::Raft.base_key(), engine.next_seqno());

    let coverage = engine.raft_coverage().expect("read");
    assert_eq!(coverage.resume_point(), Some((5, b"id-of-4".as_slice())));
    assert!(coverage.holds(table(&engine, 1), 4, 0));
    engine.bind_unfolded_trees(&coverage).expect("bind");
    let bound = TreeCoverage::read(&held, Domain::Raft).expect("read");
    assert_eq!(bound.base(), Some((5, b"id-of-4".as_slice())));
}

/// The files of the tree of `Trade` declared as 1 that hold anything.
fn files(dir: &TempDir) -> std::collections::BTreeSet<std::path::PathBuf> {
    let store = crate::engine::scope::store_tree(Partition::Node).scope;
    let tables = store.dir().join(crate::engine::scope::TABLES_DIR);
    std::fs::read_dir(dir.path().join(tables).join(trade(1)).join("tables"))
        .expect("the table's files")
        .map(|entry| entry.expect("entry"))
        // An empty file is made ahead for one to come.
        .filter(|entry| entry.metadata().expect("metadata").len() > 0)
        .map(|entry| entry.path())
        .collect()
}

/// Flip a byte in the middle of the data of each of `files`.
fn damage<'p>(files: impl IntoIterator<Item = &'p std::path::PathBuf>) {
    let mut damaged = 0;
    for path in files {
        let mut bytes = std::fs::read(path).expect("read");
        let archive =
            lsm_tree::sfa::Reader::from_reader(&mut std::io::Cursor::new(&bytes)).expect("layout");
        let data = archive.toc().section(b"data").expect("data section");
        let at = usize::try_from(data.pos() + data.len() / 2).expect("offset");
        bytes[at] ^= 0xFF;
        std::fs::write(path, &bytes).expect("write");
        damaged += 1;
    }
    assert!(damaged > 0, "nothing was damaged");
}

/// Open the store of `dir` with no compaction behind it: what a test writes
/// into a file of its own stays apart from the others.
fn open_uncompacted(dir: &TempDir) -> StorageResult<(StorageEngine, Arc<TimestampOracle>)> {
    let mut config = config(dir);
    config.compaction_workers = 0;
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(&config, Arc::clone(&oracle))?;
    Ok((engine, oracle))
}

/// A member whose trees and table, on disk, hold the entries below 8, with a
/// closed bound. Returns the namespace of the table.
fn member_on_disk(dir: &TempDir) -> (StorageEngine, NamespaceId) {
    let (engine, oracle) = open_uncompacted(dir).expect("open");
    engine
        .reset_raft_coverage(5, b"id-of-4")
        .expect("establish");
    apply(&engine, &oracle, 5, &create(1));
    apply(&engine, &oracle, 6, &row(1, b"k", b"v"));
    let ts = oracle.next().as_raw();
    apply_put(&engine, 7, ts, b"n", ts + 1);
    engine.fold_raft_coverage(5, 8, b"id-of-7", |_| false);
    assert_eq!(engine.raft_durable_floor().expect("floor"), 8);
    let namespace = engine.namespace();
    (engine, namespace)
}

fn assert_damage<T: core::fmt::Debug>(refused: StorageResult<T>) {
    assert!(
        matches!(&refused, Err(e) if e.is_data_damage()),
        "{refused:?}"
    );
}

/// A table whose records are damaged refuses the member's start, unless a
/// rebuild of it is owed. Then it starts, and the table is given no bound of the
/// trees beside it, which say nothing of the rows it lacks; installed whole,
/// it has its rows and its own position. Bug prevented: a table owed a
/// rebuild kept the store from opening, or was taken to hold every entry its
/// neighbours do.
#[test]
fn a_damaged_table_owed_a_rebuild_takes_no_bound_of_its_neighbours() {
    let dir = TempDir::new().expect("dir");
    let (engine, namespace) = member_on_disk(&dir);
    let healthy = engine.raft_coverage().expect("read");
    assert!(engine.stands_whole_behind(&healthy, 7).expect("judge"));
    drop(engine);
    damage(&files(&dir));
    // The table was never replaced, so its open reads nothing of it; what a
    // member takes its position from does.
    let (engine, _) = open_uncompacted(&dir).expect("open");
    assert_damage(engine.raft_coverage().map(drop));
    drop(engine);

    let id = trade(1);
    write_rebuild_intent(dir.path(), RebuildTarget::Table(namespace, &id)).expect("owe");
    let (engine, _) = open_uncompacted(&dir).expect("open");
    let coverage = engine.raft_coverage().expect("read");
    assert_eq!(coverage.resume_point(), Some((8, b"id-of-7".as_slice())));
    assert!(!coverage.holds(table(&engine, 1), 6, 0), "not proved");
    assert!(coverage.placed_tables.is_empty(), "no bound of others");
    assert!(
        !engine.stands_whole_behind(&coverage, 7).expect("judge"),
        "the table may stand below"
    );
    engine.bind_unfolded_trees(&coverage).expect("bind");
    engine.reload_closure_frontier().expect("closed bound");
    assert_ne!(engine.closure_frontier(), 0);
    engine.serve_reopened_trees(8).expect("serve the others");
    let tree = engine.columnar_table_tree(&id).expect("tree");
    let read = TreeCoverage::read(&tree, Domain::Raft);
    assert!(
        matches!(&read, Err(e) if e.is_data_damage()),
        "nothing was written over the damage: {read:?}"
    );
    assert_eq!(
        engine.pending_table_rebuilds().expect("intents"),
        [(namespace, id.clone())]
    );

    let whole = vec![pair(b"k", b"v")];
    engine
        .replace_columnar_tables(vec![(id, whole.clone())], |_| {
            Some((8, b"id-of-7".as_slice()))
        })
        .expect("install");
    assert_eq!(rows(&engine, 1), whole);
    let held = TreeCoverage::read(&tree, Domain::Raft).expect("read");
    assert_eq!(held.base(), Some((8, b"id-of-7".as_slice())));
}

/// The record of a replacement can be damaged where the base and the markers
/// of the same tree read well: that alone refuses the store, unless a rebuild
/// of the table is owed. Bug prevented: the damage passed unnoticed, for
/// nothing reads that record again before the table is served.
#[test]
fn a_damaged_replacement_record_is_not_passed_over() {
    let dir = TempDir::new().expect("dir");
    let (engine, namespace) = member_on_disk(&dir);
    let before = files(&dir);
    let tree = engine.columnar_table_tree(&trade(1)).expect("tree");
    // In a file of its own.
    coverage::write_replaced(&tree, engine.next_seqno());
    engine.flush_memtables_in_order(&tree).expect("flush");
    drop(tree);
    drop(engine);
    let after = files(&dir);
    assert!(before.is_subset(&after), "{before:?} are gone: {after:?}");
    damage(after.difference(&before));
    assert_damage(open_uncompacted(&dir).map(drop));

    let id = trade(1);
    write_rebuild_intent(dir.path(), RebuildTarget::Table(namespace, &id)).expect("owe");
    let (engine, _) = open_uncompacted(&dir).expect("open");
    let tree = engine.columnar_table_tree(&id).expect("tree");
    let held = TreeCoverage::read(&tree, Domain::Raft).expect("the base reads well");
    assert_eq!(held.base(), Some((8, b"id-of-7".as_slice())));
    let record = coverage::replaced_floor(&tree);
    assert!(
        matches!(&record, Err(e) if e.is_data_damage()),
        "{record:?}"
    );
    engine.reload_closure_frontier().expect("closed bound");
    engine.serve_reopened_trees(8).expect("serve the others");
    assert_eq!(
        engine.pending_table_rebuilds().expect("intents"),
        [(namespace, id)]
    );
}

/// The rows a table took and the record of them are on disk once the log may
/// let their entries go, with the tree dropped and declared trees alike.
#[test]
fn a_tables_rows_are_on_disk_before_the_log_lets_them_go() {
    let dir = TempDir::new().expect("dir");
    {
        let (engine, oracle) = member(&dir);
        apply(&engine, &oracle, 5, &create(1));
        apply(&engine, &oracle, 6, &row(1, b"k", b"v"));
        let tree = engine.columnar_table_tree(&trade(1)).expect("tree");
        assert!(
            lsm_tree::AbstractTree::active_memtable(&tree).size() > 0,
            "a row is not flushed as it applies"
        );
        engine.fold_raft_coverage(5, 7, b"id-of-6", |_| false);
        assert_eq!(engine.raft_durable_floor().expect("floor"), 7);
        assert_eq!(lsm_tree::AbstractTree::active_memtable(&tree).size(), 0);
    }
    let (engine, _) = open(&dir);
    assert_eq!(rows(&engine, 1), [pair(b"k", b"v")]);
    assert_eq!(
        engine.raft_coverage().expect("read").resume_point(),
        Some((7, b"id-of-6".as_slice()))
    );
}
