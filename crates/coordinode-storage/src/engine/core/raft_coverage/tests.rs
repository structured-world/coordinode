use crate::engine::pending::ViewScope;
use std::sync::Arc;

use coordinode_core::txn::proposal::{Mutation, PartitionId};
use coordinode_core::txn::timestamp::TimestampOracle;
use tempfile::TempDir;

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};

mod openings;
#[cfg(feature = "columnar")]
mod tables;

fn config(dir: &TempDir) -> StorageConfig {
    StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )])
}

fn open(dir: &TempDir) -> (StorageEngine, Arc<TimestampOracle>) {
    let oracle = Arc::new(TimestampOracle::new());
    let engine = StorageEngine::open_with_oracle(&config(dir), Arc::clone(&oracle)).expect("open");
    (engine, oracle)
}

/// A unit of the store's namespace writing the node and adjacency trees.
fn node_and_adj() -> Vec<Mutation> {
    crate::engine::scope::store_unit([
        Mutation::Put {
            partition: PartitionId::Node,
            key: b"node:00:0001".to_vec(),
            value: b"n".to_vec(),
        },
        Mutation::Merge {
            partition: PartitionId::Adj,
            key: b"adj:R:out:1".to_vec(),
            operand: crate::engine::merge::encode_add(2),
        },
    ])
}

#[test]
fn a_store_without_raft_applies_has_no_record() {
    let dir = TempDir::new().expect("dir");
    let (engine, _) = open(&dir);
    let coverage = engine.raft_coverage().expect("read");
    assert!(!coverage.has_record());
    assert_eq!(coverage.resume_point(), None);
    assert_eq!(coverage.skip_until(), 0);
}

/// A build without columnar support cannot read what the `STORAGE COLUMNAR`
/// tables a store keeps lack of the group's log, so it lets none of the log
/// go; without such a table the partitions alone tell. Bug prevented: rows
/// not yet in their table's files were purged with the log, and the next
/// build with the support found them nowhere.
#[cfg(not(feature = "columnar"))]
#[test]
fn tables_this_build_does_not_open_hold_the_log() {
    let dir = TempDir::new().expect("dir");
    let (engine, _) = open(&dir);
    engine
        .reset_raft_coverage(5, b"id-of-4")
        .expect("establish");
    let floors = || {
        let durable = engine.raft_durable_floor().expect("floor");
        (durable, engine.raft_log_needed_from().expect("needed"))
    };
    assert_eq!(floors(), (5, 5));

    // The directory of a namespace's tables is not yet a table.
    let tables = dir
        .path()
        .join(Scope::Namespace(engine.namespace()).dir())
        .join(crate::engine::scope::TABLES_DIR);
    std::fs::create_dir_all(&tables).expect("the tables' directory");
    assert_eq!(floors(), (5, 5));
    std::fs::create_dir(tables.join("Trade@1")).expect("a table");
    assert_eq!(floors(), (0, 0));
}

#[test]
fn an_apply_marks_exactly_the_partitions_it_touched() {
    // The marker rides in each touched partition's batch and nowhere else,
    // so recovery can tell, tree by tree, whether the proposal landed.
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = open(&dir);
    engine.reset_raft_coverage(0, &[]).expect("establish");
    let applied = engine
        .apply_raft_proposal(&node_and_adj(), oracle.next().as_raw(), 7, 1, |_| false)
        .expect("apply");
    assert_eq!(applied, 2);

    let coverage = engine.raft_coverage().expect("read");
    let tree = |part| engine.tree_id(part);
    assert!(coverage.holds(tree(Partition::Node), 7, 1));
    assert!(coverage.holds(tree(Partition::Adj), 7, 1));
    assert!(
        !coverage.holds(tree(Partition::Counter), 7, 1),
        "untouched tree"
    );
    assert!(
        !coverage.holds(tree(Partition::Node), 7, 0),
        "another proposal of the entry"
    );
    assert_eq!(coverage.skip_until(), 8);
    assert_eq!(coverage.resume_point(), Some((0, &[][..])));
}

#[test]
fn a_skipped_partition_gets_neither_the_effect_nor_the_marker() {
    // Replaying an entry one tree already holds must leave that tree alone:
    // a second merge operand would double the edge.
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = open(&dir);
    engine.reset_raft_coverage(0, &[]).expect("establish");
    let ts = oracle.next().as_raw();
    engine
        .apply_raft_proposal(&node_and_adj(), ts, 3, 0, |_| false)
        .expect("first apply");
    let before = engine.get(Partition::Adj, b"adj:R:out:1").expect("get");

    let adj = engine.tree_id(Partition::Adj);
    let applied = engine
        .apply_raft_proposal(&node_and_adj(), ts, 3, 0, |tree| tree == adj)
        .expect("replay");
    assert_eq!(applied, 1, "only the Node put is re-applied");
    assert_eq!(
        engine.get(Partition::Adj, b"adj:R:out:1").expect("get"),
        before,
        "the skipped merge must not be applied twice"
    );
}

/// A replay skips a tree, not a partition: an entry writing the same
/// partition of two namespaces, replayed where one namespace's tree already
/// holds it, lands in the other namespace's tree and records it there only.
#[test]
fn a_skip_holds_one_namespaces_tree_only() {
    let dir = TempDir::new().expect("dir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(TimestampOracle::new());
    let deployment = Deployment::open_with_oracle(&config, Arc::clone(&oracle)).expect("open");
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    deployment.reset_raft_coverage(0, &[]).expect("establish");
    let put = |value: &[u8]| Mutation::Put {
        partition: PartitionId::Node,
        key: b"k".to_vec(),
        value: value.to_vec(),
    };
    let mut unit = coordinode_core::txn::proposal::in_namespace(a.namespace(), [put(b"of-a")]);
    unit.extend(coordinode_core::txn::proposal::in_namespace(
        b.namespace(),
        [put(b"of-b")],
    ));
    let a_node = a.tree_id(Partition::Node);
    let applied = deployment
        .apply_raft_proposal(&unit, oracle.next().as_raw(), 5, 0, |tree| tree == a_node)
        .expect("apply");

    assert_eq!(applied, 1, "only b's write lands");
    assert_eq!(a.get(Partition::Node, b"k").expect("read a"), None);
    assert_eq!(
        b.get(Partition::Node, b"k").expect("read b").as_deref(),
        Some(&b"of-b"[..])
    );
    let coverage = deployment.raft_coverage().expect("read");
    assert!(coverage.holds(b.tree_id(Partition::Node), 5, 0));
    assert!(
        !coverage.holds(a_node, 5, 0),
        "the skipped tree is not marked"
    );
}

/// The applies' floor is a tree's: raising one namespace's tree leaves the
/// same partition of another namespace behind it.
#[test]
fn a_floor_is_one_trees() {
    let a = TreeId::namespace(NamespaceId::from_raw(1), Partition::Node);
    let b = TreeId::namespace(NamespaceId::from_raw(2), Partition::Node);
    let mut applies = RaftApplyState::new(3);
    applies.raise_floor(a, 10);
    assert!(applies.skips(a, 9));
    assert!(!applies.skips(a, 10));
    assert!(
        !applies.skips(b, 9),
        "another namespace's tree skips nothing"
    );
    applies.raise_floor(a, 7);
    assert_eq!(applies.floor(a), 10, "a floor never goes back");
    applies.reset(12);
    assert_eq!(applies.floor(a), 0);
}

/// The floors a restart or an install left are kept while any tree is ahead
/// of the applies and dropped by the entry that reaches the furthest, so the
/// applies after it look nothing up; a later install is told apart anew.
/// Bug prevented: every applied mutation went on searching the floors of
/// trees passed long ago.
#[test]
fn the_floors_go_once_the_applies_reach_the_furthest_tree() {
    let tree = |ns| TreeId::namespace(NamespaceId::from_raw(ns), Partition::Node);
    let mut applies = RaftApplyState::new(3);
    for ns in 1..=100 {
        applies.raise_floor(tree(ns), 4 + ns % 7);
    }
    // The furthest floor is 10: entries 3 to 8 leave a tree ahead.
    for index in 3..9 {
        applies.applied(index);
        assert!(applies.skips(tree(6), index + 1), "entry {}", index + 1);
        assert_eq!(applies.floor(tree(6)), 10, "after entry {index}");
    }
    applies.applied(9);
    assert!(applies.ahead.is_empty(), "no tree is ahead of the applies");
    assert_eq!(applies.next(), 10);

    applies.raise_floor(tree(1), 12);
    applies.applied(10);
    assert!(applies.skips(tree(1), 11), "an install after the catch-up");
    applies.applied(11);
    assert!(applies.ahead.is_empty());
}

/// A table's floor is that of one tree of one namespace, never goes back, and
/// goes with the others once the applies reach the furthest of all: a table
/// alone keeps it, and so does a partition further along than the table.
/// Bug prevented: a table installed further along than the applies was given
/// the entries it holds a second time.
#[test]
fn a_tables_floor_is_kept_until_the_applies_reach_the_furthest_tree() {
    let table = |ns, id| UnitTree::Table {
        namespace: NamespaceId::from_raw(ns),
        id,
    };
    let node = TreeId::namespace(NamespaceId::from_raw(1), Partition::Node);
    let mut applies = RaftApplyState::new(3);
    applies.raise_table_floor(NamespaceId::from_raw(1), "T@1".into(), 6);
    applies.raise_table_floor(NamespaceId::from_raw(1), "T@1".into(), 4);
    assert!(applies.skips(table(1, "T@1"), 5));
    assert!(!applies.skips(table(1, "T@1"), 6));
    assert!(!applies.skips(table(1, "T@2"), 5), "another table");
    assert!(!applies.skips(table(2, "T@1"), 5), "another namespace");
    assert!(!applies.skips(node, 5), "no partition is ahead");
    applies.applied(4);
    assert!(applies.skips(table(1, "T@1"), 5), "entry 5 is held");
    applies.applied(5);
    assert!(applies.tables.is_empty(), "nothing is ahead");
    assert_eq!(applies.next(), 6);

    applies.raise_table_floor(NamespaceId::from_raw(1), "T@1".into(), 8);
    applies.raise_floor(node, 9);
    applies.applied(7);
    assert!(applies.skips(node, 8));
    assert!(!applies.skips(table(1, "T@1"), 8), "the table is passed");
    applies.applied(8);
    assert!(applies.tables.is_empty() && applies.ahead.is_empty());
    applies.raise_table_floor(NamespaceId::from_raw(1), "T@1".into(), 12);
    applies.reset(9);
    assert!(
        !applies.skips(table(1, "T@1"), 11),
        "an install starts anew"
    );
}

#[test]
fn a_fold_replaces_the_markers_below_it_with_a_base() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = open(&dir);
    engine.reset_raft_coverage(0, &[]).expect("establish");
    for index in 0..3 {
        engine
            .apply_raft_proposal(&node_and_adj(), oracle.next().as_raw(), index, 0, |_| false)
            .expect("apply");
    }
    engine.fold_raft_coverage(0, 2, b"id-of-1", |_| false);

    let coverage = engine.raft_coverage().expect("read");
    assert_eq!(coverage.resume_point(), Some((2, b"id-of-1".as_slice())));
    let tree = |part| engine.tree_id(part);
    assert!(
        coverage.holds(tree(Partition::Node), 0, 0),
        "below the base"
    );
    assert!(
        coverage.holds(tree(Partition::Node), 2, 0),
        "its marker survives"
    );
    assert!(
        coverage.holds(tree(Partition::Counter), 1, 0),
        "a base covers every tree, touched or not"
    );
    assert_eq!(coverage.skip_until(), 3);
}

#[test]
fn a_reset_does_not_hide_markers_written_after_it_below_its_seqno() {
    // A follower's clock can run ahead of its leader's: the reset after a
    // snapshot install then carries a seqno above the commit_ts of the next
    // entries it applies. A range tombstone suppresses every covered key
    // with a lower seqno, so a reset whose tombstone reached past the
    // snapshot would hide those entries' markers, and a crash would re-apply
    // their merges.
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = open(&dir);
    // The follower already holds flushed tables from before the snapshot.
    engine.reset_raft_coverage(0, &[]).expect("establish");
    engine
        .apply_raft_proposal(&node_and_adj(), oracle.next().as_raw(), 3, 0, |_| false)
        .expect("pre-snapshot apply");
    engine.persist().expect("persist");
    // The leader's next commit_ts, from before the reset drew its seqno.
    let behind = oracle.next().as_raw();
    engine.reset_raft_coverage(10, b"id-of-9").expect("reset");
    engine
        .apply_raft_proposal(&node_and_adj(), behind, 10, 0, |_| false)
        .expect("apply the next entry");

    let check = |stage: &str| {
        let coverage = engine.raft_coverage().expect("read");
        assert!(
            coverage.holds(engine.tree_id(Partition::Node), 10, 0),
            "{stage}: the entry after the snapshot is recorded"
        );
        assert!(
            coverage.holds(engine.tree_id(Partition::Adj), 10, 0),
            "{stage}"
        );
    };
    check("in the memtable");
    // Compaction brings the marker's table and the tombstone's together,
    // which is where a tombstone reaching past the snapshot would bite.
    engine.persist().expect("persist");
    engine
        .force_compaction(Partition::Node)
        .expect("compact node");
    engine
        .force_compaction(Partition::Adj)
        .expect("compact adj");
    check("after compaction");
}

#[test]
fn a_reset_is_durable_and_leaves_no_marker() {
    // What a snapshot install leaves behind: every tree holds the entries
    // below the snapshot, recorded by the base alone. A snapshot is only
    // installed past what the member applied, so every marker it had is
    // below the new base and goes.
    let dir = TempDir::new().expect("dir");
    {
        let (engine, oracle) = open(&dir);
        engine.reset_raft_coverage(0, &[]).expect("establish");
        engine
            .apply_raft_proposal(&node_and_adj(), oracle.next().as_raw(), 4, 0, |_| false)
            .expect("apply");
        engine.reset_raft_coverage(10, b"id-of-9").expect("reset");
        assert_eq!(engine.raft_durable_floor().expect("floor"), 10);
    }
    let (engine, _) = open(&dir);
    let coverage = engine.raft_coverage().expect("read");
    assert_eq!(coverage.resume_point(), Some((10, b"id-of-9".as_slice())));
    assert!(
        coverage.holds(engine.tree_id(Partition::Counter), 9, 0),
        "the base covers it"
    );
    assert!(
        !coverage.holds(engine.tree_id(Partition::Node), 10, 0),
        "nothing past the snapshot is recorded"
    );
    assert_eq!(coverage.skip_until(), 10, "the old marker is gone");
}

/// A deployment at `dir` holding namespaces `a` and `b`, both trees of
/// every namespace bound to the start of the log.
fn two_namespaces(dir: &TempDir) -> (Arc<Deployment>, StorageEngine, StorageEngine) {
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let deployment =
        Deployment::open_with_oracle(&config, Arc::new(TimestampOracle::new())).expect("open");
    let a = deployment
        .engine(deployment.create_namespace("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.create_namespace("b").expect("b"))
        .expect("bind b");
    deployment.reset_raft_coverage(0, &[]).expect("establish");
    (deployment, a, b)
}

/// The same deployment opened again, as a restart finds it.
fn reopened(dir: &TempDir) -> (Arc<Deployment>, StorageEngine, StorageEngine) {
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let deployment =
        Deployment::open_with_oracle(&config, Arc::new(TimestampOracle::new())).expect("reopen");
    let a = deployment
        .engine(deployment.namespace_id("a").expect("a"))
        .expect("bind a");
    let b = deployment
        .engine(deployment.namespace_id("b").expect("b"))
        .expect("bind b");
    (deployment, a, b)
}

/// The Raft position `engine`'s `partition` tree records on disk.
fn base_of(engine: &StorageEngine, partition: Partition) -> Option<u64> {
    let tree = engine.tree_of(engine.tree_id(partition)).expect("tree");
    crate::engine::coverage::TreeCoverage::read(&tree, crate::engine::coverage::Domain::Raft)
        .expect("coverage")
        .base()
        .map(|(next, _)| next)
}

/// One row of a snapshot as a copy carries it: its payload and revision.
fn snapshot_rows() -> Rows {
    vec![(
        b"node:00:0001".to_vec(),
        crate::engine::revision::stamp(b"n", 5),
    )]
}

/// A snapshot installs one namespace after another. A tree of the first,
/// held further along than the snapshot, keeps that position through the
/// install of the second and a restart: lowered to the snapshot's, the
/// entries between would apply to it a second time.
#[test]
fn an_install_keeps_the_position_an_earlier_namespace_holds_ahead() {
    let dir = TempDir::new().expect("dir");
    {
        let (_deployment, a, b) = two_namespaces(&dir);
        let ahead = [(
            a.tree_id(Partition::Node),
            RaftPosition {
                next: 20,
                payload: b"id-of-19".to_vec(),
            },
        )];
        a.install_raft_image(
            &[Partition::Node],
            RowsCopy::of_rows(&snapshot_rows()),
            10,
            b"id-of-9",
            &ahead,
            None,
        )
        .expect("install a");
        b.install_raft_image(
            &[Partition::Node],
            RowsCopy::of_rows(&snapshot_rows()),
            10,
            b"id-of-9",
            &[],
            None,
        )
        .expect("install b");
    }
    let (_deployment, a, b) = reopened(&dir);
    assert_eq!(
        base_of(&a, Partition::Node),
        Some(20),
        "a's tree held ahead"
    );
    assert_eq!(
        base_of(&b, Partition::Node),
        Some(10),
        "b's tree at the snapshot"
    );
}

/// An install binds to the snapshot only the trees it replaced. A tree of
/// another namespace, not yet replaced when a crash cuts the install short,
/// holds its old rows and must not claim the snapshot's entries.
#[test]
fn an_install_claims_no_tree_it_did_not_replace() {
    let dir = TempDir::new().expect("dir");
    {
        let (_deployment, a, _b) = two_namespaces(&dir);
        a.install_raft_image(
            &[Partition::Node],
            RowsCopy::of_rows(&snapshot_rows()),
            10,
            b"id-of-9",
            &[],
            None,
        )
        .expect("install a");
    }
    let (_deployment, a, b) = reopened(&dir);
    assert_eq!(base_of(&a, Partition::Node), Some(10), "the replaced tree");
    assert_eq!(
        base_of(&b, Partition::Node),
        Some(0),
        "b's tree was not replaced"
    );
    assert_eq!(
        base_of(&a, Partition::Adj),
        Some(0),
        "a's tree outside the install"
    );
}

/// Records the state machine writes as it applies the group's entries (the
/// version pairs the group recorded, the identities it retired) are group
/// state: a member caught up by a copy of the store holds them as one that
/// applied the entries does. Kept as a member's own, a joiner never knew
/// the group's pair, a version move waited forever for it, and a retired
/// identity could be admitted back on a member that never saw it retired.
#[test]
fn records_the_group_applies_travel_with_its_state() {
    for key in [
        coordinode_core::version::group_pair_key(1),
        coordinode_core::group::retired_identity_key(b"spiffe://cluster/node/3"),
    ] {
        assert!(
            !is_node_local(Partition::Deployment, &key),
            "{} is the group's",
            String::from_utf8_lossy(&key)
        );
    }
    // What is a member's own stays its own.
    assert!(is_node_local(
        Partition::Deployment,
        coordinode_core::group::DEPLOYMENT_KEY
    ));
    assert!(is_node_local(Partition::Deployment, b"raft:sm:applied"));
}

/// A whole copy installed over a partition replaces its content in one step:
/// a key the partition held before and the copy holds too reads present all
/// the way through. Cleared first and filled row by row, the partition read
/// empty meanwhile, and a member took a record it held for gone.
#[test]
fn a_reader_never_finds_a_replaced_partition_empty() {
    let dir = TempDir::new().expect("tempdir");
    let (engine, _) = open(&dir);
    let key = |i: u32| format!("node:00:{i:08}").into_bytes();
    const ROWS: u32 = 20_000;
    for i in 0..ROWS {
        engine.put(Partition::Node, &key(i), &[7; 64]).expect("put");
    }
    let copy = PartitionCopy {
        rows: engine.replicated_rows(Partition::Node).expect("rows"),
        position: None,
    };
    assert_eq!(copy.rows.len(), ROWS as usize);

    let done = std::sync::atomic::AtomicBool::new(false);
    // The last row a row-by-row fill writes: absent for the whole fill.
    let last = key(ROWS - 1);
    let absent = std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut absent = 0u64;
            while !done.load(std::sync::atomic::Ordering::Acquire) {
                if engine.get(Partition::Node, &last).expect("get").is_none() {
                    absent += 1;
                }
            }
            absent
        });
        for _ in 0..3 {
            engine
                .install_partition(Partition::Node, &copy, true)
                .expect("install");
        }
        done.store(true, std::sync::atomic::Ordering::Release);
        reader.join().expect("reader")
    });
    assert_eq!(absent, 0, "reads that found the partition without the key");
    assert_eq!(
        engine.replicated_rows(Partition::Node).expect("rows"),
        copy.rows,
        "the installed partition holds the copy"
    );
}

/// A read of the latest value that took its seqno just before a whole copy
/// replaced the partition reads the copy: the tree no longer answers below
/// the replacement, and the latest is what the caller asked for, so the read
/// takes the seqno again. A read at that exact earlier snapshot is still
/// refused: its history is gone.
#[test]
fn a_latest_read_across_a_replacement_reads_the_copy() {
    let dir = TempDir::new().expect("tempdir");
    let (engine, _) = open(&dir);
    let key = b"node:00:00000001".to_vec();
    engine.put(Partition::Node, &key, b"before").expect("put");
    let source_dir = TempDir::new().expect("tempdir");
    let (source, _) = open(&source_dir);
    source.put(Partition::Node, &key, b"after").expect("put");
    let copy = PartitionCopy {
        rows: source.replicated_rows(Partition::Node).expect("rows"),
        position: None,
    };

    let mut taken = None;
    let latest = || {
        let seqno = engine.coordinator.current_seqno();
        // The replacement lands between the seqno taken and the tree read.
        if taken.is_none() {
            taken = Some(seqno);
            engine
                .install_partition(Partition::Node, &copy, true)
                .expect("install");
        }
        seqno
    };
    // Lent from the tree where it is, which the read of a copy of it is
    // built on too.
    let lent = engine.with_latest_from(Partition::Node, &key, latest, |value| {
        value.map(<[u8]>::to_vec)
    });
    assert_eq!(
        lent.expect("the latest value").as_deref(),
        Some(&b"after"[..]),
        "the copy's value"
    );
    assert_eq!(
        engine.get(Partition::Node, &key).expect("get").as_deref(),
        Some(&b"after"[..])
    );
    let taken = taken.expect("a seqno was taken");
    assert!(
        matches!(
            engine.snapshot_get(&taken, Partition::Node, &key),
            Err(StorageError::SnapshotOutsideRetention { .. })
        ),
        "the exact earlier snapshot is refused"
    );
    // A clock that has not moved past the replacement gives nothing newer to
    // read at: the refusal stands, with no wait.
    assert!(
        matches!(
            engine.get_latest_with(Partition::Node, &key, || taken),
            Err(StorageError::SnapshotOutsideRetention { .. })
        ),
        "no progress, no second read"
    );
    assert!(
        matches!(
            engine.with_latest_from(Partition::Node, &key, || taken, |_| ()),
            Err(StorageError::SnapshotOutsideRetention { .. })
        ),
        "nor one that lends the value"
    );
}

/// A fence whose applies are always paused: marks the store as a member's.
struct OpenFence;

impl RaftApplyFence for OpenFence {
    fn with_applies_paused(
        &self,
        work: &mut dyn FnMut(&mut RaftApplyState, &[u8]) -> StorageResult<()>,
    ) -> StorageResult<()> {
        work(&mut RaftApplyState::new(0), &[])
    }
}

/// Applies paused below an entry, with its predecessor's log id.
struct AppliedBelow(u64);

impl RaftApplyFence for AppliedBelow {
    fn with_applies_paused(
        &self,
        work: &mut dyn FnMut(&mut RaftApplyState, &[u8]) -> StorageResult<()>,
    ) -> StorageResult<()> {
        work(&mut RaftApplyState::new(self.0), b"last-applied")
    }
}

/// A record of the Schema tree that is the member's own and no peer's.
const OWN_RECORD: &[u8] = b"meta:own";

/// A member with rows in several trees, whose Schema tree also took a record
/// of the member's own.
fn member_with_own_records(dir: &TempDir) -> StorageEngine {
    use crate::engine::core::{LocalSync, LocalWrite};
    let (engine, _) = open(dir);
    engine
        .put(Partition::Schema, b"schema:idx:1", b"definition")
        .expect("put");
    engine
        .put(Partition::Node, b"node:00:0001", b"n")
        .expect("put");
    engine
        .commit_local(
            vec![LocalWrite::Put {
                partition: Partition::Schema,
                key: OWN_RECORD.to_vec(),
                value: b"x".to_vec(),
            }],
            LocalSync::BeforeUse,
        )
        .expect("a record of the member's own");
    engine.register_raft_fence(Arc::new(AppliedBelow(7)));
    engine
}

/// Every partition of a member can be copied for a peer once one of its trees
/// took records of the member's own: the copy holds that partition's rows as
/// stored, revisions included, at the applies' position, and none of the
/// member's own. A partition without rows is copied as one without rows.
/// Bug prevented: the capture of the one tree was opened as a whole store, so
/// the trees it never held were taken for ones that lost those records, and no
/// member could give its catalog to a peer that asked.
#[test]
fn a_partition_of_a_member_with_own_records_is_copied() {
    let dir = TempDir::new().expect("dir");
    let engine = member_with_own_records(&dir);
    let own = engine.get(Partition::Schema, OWN_RECORD).expect("get");
    assert_eq!(own.as_deref(), Some(b"x".as_slice()), "the member has it");
    let mut without_rows = 0;
    for &partition in Partition::all() {
        if partition == Partition::Raft {
            continue;
        }
        let copy = engine
            .copy_partition(partition)
            .expect("every partition is copied");
        without_rows += usize::from(copy.rows.is_empty());
        assert_eq!(
            copy.rows,
            engine.replicated_rows(partition).expect("rows"),
            "{}",
            partition.name()
        );
        assert_eq!(
            copy.position,
            Some(RaftPosition {
                next: 7,
                payload: b"last-applied".to_vec(),
            })
        );
    }
    let schema = engine
        .copy_partition(Partition::Schema)
        .expect("copy the catalog");
    assert!(
        schema.rows.iter().any(|(key, _)| key == b"schema:idx:1"),
        "the definition travels"
    );
    assert!(
        schema.rows.iter().all(|(key, _)| key != OWN_RECORD),
        "the member's own record stays"
    );
    assert!(without_rows > 0, "a partition without rows was copied");
}

/// Capture the Schema tree of `engine`, damage the capture with `damage`,
/// given the tree's directory, and check that no engine is opened over it,
/// while the live tree still gives its copy. Returns the refusal.
fn refusal_of_damaged_capture(engine: &StorageEngine, damage: impl FnOnce(&Path)) -> StorageError {
    let captures = TempDir::new().expect("dir");
    let target = captures.path().join("schema");
    engine
        .capture_partition(Partition::Schema, &target)
        .expect("capture");
    damage(&target.join(engine.tree_id(Partition::Schema).dir()));

    let refused = engine
        .open_capture(&target, Partition::Schema)
        .map(drop)
        .expect_err("the capture lost rows");
    let live = engine
        .copy_partition(Partition::Schema)
        .expect("the live tree is whole");
    assert!(live.rows.iter().any(|(key, _)| key == b"schema:idx:1"));
    refused
}

fn assert_no_whole_capture(refused: &StorageError) {
    assert!(
        matches!(refused, StorageError::CutNotReady { reason } if reason.contains("schema")),
        "{refused:?}"
    );
}

/// Replace each file of `dir` that `chosen` picks by name with what `damaged`
/// makes of its bytes: a file of its own in place of the link, so the live
/// tree keeps its own.
fn replace_files(dir: &Path, chosen: impl Fn(&str) -> bool, damaged: impl Fn(&[u8]) -> Vec<u8>) {
    let mut replaced = 0;
    for entry in std::fs::read_dir(dir).expect("list") {
        let path = entry.expect("entry").path();
        let name = path.file_name().and_then(std::ffi::OsStr::to_str);
        if !path.is_file() || !name.is_some_and(&chosen) {
            continue;
        }
        let bytes = std::fs::read(&path).expect("read");
        std::fs::remove_file(&path).expect("unlink");
        std::fs::write(&path, damaged(&bytes)).expect("write the damaged file");
        replaced += 1;
    }
    assert!(replaced > 0, "a file to damage in {}", dir.display());
}

/// Whether `name` is that of an installed snapshot of a manifest.
fn is_manifest_snapshot(name: &str) -> bool {
    name.strip_prefix('v')
        .is_some_and(|id| !id.is_empty() && id.bytes().all(|b| b.is_ascii_digit()))
}

fn half(bytes: &[u8]) -> Vec<u8> {
    bytes[..bytes.len() / 2].to_vec()
}

/// A capture whose own tree opens only by a repair gives no rows: what the
/// repair left out is known to nobody who would read them.
#[test]
fn a_capture_opened_by_a_repair_is_refused() {
    let dir = TempDir::new().expect("dir");
    let engine = member_with_own_records(&dir);
    let refused = refusal_of_damaged_capture(&engine, |tree| {
        // Of its whole length and holding nothing: the manifest is built anew
        // from the tables, and those are cut short.
        replace_files(tree, is_manifest_snapshot, |bytes| vec![0; bytes.len()]);
        replace_files(&tree.join("tables"), |_| true, half);
    });
    assert_no_whole_capture(&refused);
}

/// A capture whose own tree does not open, with a repair or without, is
/// refused with what the engine found: here a manifest cut below the shortest
/// one there can be, which no repair is made on.
#[test]
fn a_capture_that_does_not_open_is_refused() {
    let dir = TempDir::new().expect("dir");
    let engine = member_with_own_records(&dir);
    let refused = refusal_of_damaged_capture(&engine, |tree| {
        replace_files(tree, is_manifest_snapshot, |bytes| bytes[..1].to_vec());
    });
    assert!(
        matches!(
            refused,
            StorageError::Engine(lsm_tree::Error::Unrecoverable)
        ),
        "{refused:?}"
    );
}

/// A capture whose own tree is gone gives no rows either: its directory
/// removed while the set's stays, or left without a file.
/// Bug prevented: the open made the missing tree anew, so a peer was handed an
/// empty catalog at a valid position and replaced its own with it.
#[test]
fn a_capture_without_its_tree_is_refused() {
    let dir = TempDir::new().expect("dir");
    let (engine, _) = open(&dir);
    engine
        .put(Partition::Schema, b"schema:idx:1", b"definition")
        .expect("put");
    engine.register_raft_fence(Arc::new(AppliedBelow(7)));
    assert_no_whole_capture(&refusal_of_damaged_capture(&engine, |tree| {
        std::fs::remove_dir_all(tree).expect("remove the tree");
        assert!(tree.parent().is_some_and(Path::is_dir), "the set stays");
    }));
    assert_no_whole_capture(&refusal_of_damaged_capture(&engine, |tree| {
        std::fs::remove_dir_all(tree).expect("remove the tree");
        std::fs::create_dir(tree).expect("an empty directory");
    }));
}

/// Apply entry `index` as the state machine does: a node put at `ts`, then
/// the closure records with the closed bound `below` it carries (0 for none).
fn apply_put(engine: &StorageEngine, index: u64, ts: u64, value: &[u8], below: u64) {
    let put = crate::engine::scope::store_unit([Mutation::Put {
        partition: PartitionId::Node,
        key: b"node:00:0001".to_vec(),
        value: value.to_vec(),
    }]);
    engine
        .apply_raft_proposal(&put, ts, index, 0, |_| false)
        .expect("apply the put");
    if let Some((records, at)) = engine
        .closure_record(below, index, false)
        .expect("plan the closure records")
    {
        engine
            .apply_raft_proposal(&records, at, index, 1, |_| false)
            .expect("write the closure records");
    }
    engine
        .raise_closure_frontier(below, index)
        .expect("install the plan");
}

/// A member whose log closed below the returned bound with entry 1, and whose
/// node tree a copy standing at `next` then replaced. The bound is below the
/// moment of the install, which this member's clock names.
fn member_with_a_replaced_tree(dir: &TempDir, next: u64) -> (StorageEngine, u64) {
    let (engine, oracle) = open(dir);
    engine.reset_raft_coverage(0, &[]).expect("establish");
    engine.register_raft_fence(Arc::new(OpenFence));
    let ts = oracle.next().as_raw();
    let bound = ts + 1;
    apply_put(&engine, 1, ts, b"n", bound);
    assert_eq!(engine.settled_view(), Some(bound), "closed and served");
    // The clock moves only as it is asked for the next time.
    while oracle.next().as_raw() <= bound {}
    engine
        .install_raft_image(
            &[Partition::Node],
            RowsCopy::of_rows(&snapshot_rows()),
            next,
            b"position",
            &[],
            None,
        )
        .expect("install");
    assert!(
        node_floor(&engine) >= bound,
        "the scenario needs a tree that refuses the bound"
    );
    assert_eq!(engine.settled_view(), None, "no view of both states");
    (engine, bound)
}

fn node_floor(engine: &StorageEngine) -> u64 {
    engine
        .tree(Partition::Node)
        .expect("tree")
        .retention_floor()
}

/// A tree replaced whole refuses every view up to its install by this
/// member's clock, while the group's closed bound stays below it for as long
/// as nobody writes. Once the applies stand where the copy does, the tree
/// serves the bound again, with no entry after it.
/// Bug prevented: a follower caught up by a snapshot on a quiet group had no
/// view to answer from until somebody wrote.
#[test]
fn a_replaced_tree_serves_the_closed_bound_below_its_install() {
    let dir = TempDir::new().expect("dir");
    let (engine, bound) = member_with_a_replaced_tree(&dir, 2);
    assert!(engine.has_trees_to_serve(2));
    engine.serve_replaced_trees(2).expect("serve");
    assert_eq!(engine.settled_view(), Some(bound));
    let row = engine
        .snapshot_get(&bound, Partition::Node, b"node:00:0001")
        .expect("the bound is served");
    assert_eq!(row.as_deref(), Some(b"n".as_slice()));
    assert!(!engine.has_trees_to_serve(3), "nothing is left to serve");
}

/// A group's member that holds history and has lost its deployment is refused
/// a base with the error a store of its own gets, before anything is copied.
/// Bug prevented: the whole store was copied, then the copy was removed for an
/// I/O error.
#[test]
fn a_member_that_lost_its_name_gets_no_base() {
    let dir = TempDir::new().expect("dir");
    let (engine, _) = open(&dir);
    engine.reset_raft_coverage(7, &[]).expect("a position");
    engine.register_raft_fence(Arc::new(OpenFence));
    engine
        .put(Partition::NodeHistory, b"version", b"v")
        .expect("history");
    let refused = engine.create_rebuild_base(1);
    assert!(
        matches!(
            refused,
            Err(crate::error::StorageError::HistoryDomainMissing)
        ),
        "{refused:?}"
    );
    let bases = crate::engine::rebuild::checkpoint_dirs(&engine.checkpoint_root()).expect("list");
    assert!(bases.is_empty(), "{bases:?}");
}

/// The same tree after a crash between the install and its serving: the tree
/// records that it was replaced, so the reopened member serves the bound.
#[test]
fn a_tree_replaced_before_a_crash_serves_the_closed_bound_after_it() {
    let dir = TempDir::new().expect("dir");
    let bound = {
        let (engine, bound) = member_with_a_replaced_tree(&dir, 2);
        engine.persist().expect("persist");
        bound
    };
    let (engine, _) = open(&dir);
    engine.register_raft_fence(Arc::new(OpenFence));
    engine.reload_closure_frontier().expect("reload");
    assert_eq!(engine.closure_frontier(), bound, "the bound is on disk");
    assert_eq!(engine.settled_view(), None, "the tree refuses it still");
    engine.serve_reopened_trees(2).expect("serve");
    assert_eq!(engine.settled_view(), Some(bound));
}

/// A tree installed ahead of the applies holds entries no other tree has: no
/// view is settled until the applies reach it, before a crash and after one.
#[test]
fn a_tree_installed_ahead_settles_no_view_until_the_applies_reach_it() {
    let dir = TempDir::new().expect("dir");
    let (bound, floor) = {
        let (engine, bound) = member_with_a_replaced_tree(&dir, 20);
        let floor = node_floor(&engine);
        engine.serve_replaced_trees(2).expect("serve");
        assert_eq!(engine.settled_view(), None, "entries 2..20 are missing");
        assert_eq!(node_floor(&engine), floor, "still refusing");
        assert!(!engine.has_trees_to_serve(19));
        engine.persist().expect("persist");
        (bound, floor)
    };
    let (engine, _) = open(&dir);
    engine.register_raft_fence(Arc::new(OpenFence));
    engine.reload_closure_frontier().expect("reload");
    engine.serve_reopened_trees(2).expect("serve");
    assert_eq!(engine.settled_view(), None, "still missing after the crash");
    assert_eq!(node_floor(&engine), floor);
    assert!(engine.has_trees_to_serve(20));
    engine.serve_replaced_trees(20).expect("serve");
    assert_eq!(engine.settled_view(), Some(bound));
}

/// History a collection dropped is never served again: neither in a tree
/// that was not replaced, nor in a replaced one whose floor the collection
/// raised since. The member has no view until its log closes past the
/// floor.
/// Bug prevented: at reopen the floor of any tree with an apply record was
/// lowered to the closed bound, whatever had raised it.
#[test]
fn a_floor_raised_by_collection_is_not_lowered() {
    for replaced in [false, true] {
        let dir = TempDir::new().expect("dir");
        let (bound, floor) = {
            let (engine, bound) = if replaced {
                member_with_a_replaced_tree(&dir, 2)
            } else {
                let (engine, oracle) = open(&dir);
                engine.reset_raft_coverage(0, &[]).expect("establish");
                engine.register_raft_fence(Arc::new(OpenFence));
                let ts = oracle.next().as_raw();
                apply_put(&engine, 1, ts, b"n", ts + 1);
                (engine, ts + 1)
            };
            let left = node_floor(&engine);
            for value in [b"a", b"b"] {
                engine
                    .put(Partition::Node, b"node:00:0002", value)
                    .expect("a version to collect");
            }
            engine.set_gc_watermark(engine.next_seqno());
            engine
                .force_compaction(Partition::Node)
                .expect("collect the older version");
            let floor = node_floor(&engine);
            assert!(
                floor > left && floor >= bound,
                "the collection raised it: {left} to {floor}, bound {bound}"
            );
            engine.persist().expect("persist");
            (bound, floor)
        };
        let (engine, _) = open(&dir);
        engine.register_raft_fence(Arc::new(OpenFence));
        engine.reload_closure_frontier().expect("reload");
        engine.serve_reopened_trees(2).expect("serve");
        assert_eq!(engine.closure_frontier(), bound);
        assert_eq!(node_floor(&engine), floor, "replaced: {replaced}");
        assert_eq!(engine.settled_view(), None, "replaced: {replaced}");
        assert!(engine.owes_first_bound(), "a leader closes a later one");

        apply_put(&engine, 2, floor + 1, b"later", floor + 2);
        assert_eq!(
            engine.settled_view(),
            Some(floor + 2),
            "a bound past the floor is served, replaced: {replaced}"
        );
    }
}

/// A reader that chose its view while the closed bound rose is granted the
/// pin of what it chose: the settled view is shown before collection may
/// follow the bound.
#[test]
fn a_settled_view_is_pinned_while_the_bound_rises() {
    let dir = TempDir::new().expect("dir");
    let (engine, oracle) = open(&dir);
    engine.reset_raft_coverage(0, &[]).expect("establish");
    engine.register_raft_fence(Arc::new(OpenFence));
    assert!(
        engine
            .pin_whole_view(ViewScope::Deployment, false, || u64::MAX - 1)
            .is_none(),
        "no bound closed: no view"
    );
    // No window: the watermark follows the bound at once.
    engine.set_retention_window(std::time::Duration::ZERO);
    let ts = oracle.next().as_raw();
    apply_put(&engine, 1, ts, b"n", ts + 1);
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        let reader = s.spawn(|| {
            let mut last = 0;
            while !done.load(std::sync::atomic::Ordering::Acquire) {
                let (view, pin) = engine
                    .pin_whole_view(ViewScope::Deployment, false, || u64::MAX - 1)
                    .expect("the bound never goes back");
                assert!(pin.is_some(), "the view {view} is pinned");
                assert!(view >= last, "{view} after {last}");
                last = view;
            }
        });
        for index in 2..500 {
            let ts = oracle.next().as_raw();
            apply_put(&engine, index, ts, b"n", ts + 1);
        }
        done.store(true, std::sync::atomic::Ordering::Release);
        reader.join().expect("reader");
    });
}
