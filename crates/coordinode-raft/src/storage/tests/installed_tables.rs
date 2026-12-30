//! `STORAGE COLUMNAR` tables a snapshot brings: what the applies do with the
//! entries such a table already holds, in the process that installed it and
//! after one that stopped while installing.

use super::*;
use coordinode_core::namespace::NamespaceId;
use coordinode_core::schema::definition::{
    LabelSchema, PlacementPolicy, StorageLayout, encode_label_current_revision_key,
    encode_label_schema_key,
};
use coordinode_core::schema::label_id::{BindingState, LabelBinding, LabelId};
use coordinode_core::txn::proposal::{MetadataCommand, ProposalId, in_namespace};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_storage::engine::core::Deployment;
use coordinode_storage::engine::core::UnitTree;
use coordinode_storage::error::StorageError;
use coordinode_test_fixtures::PowerRig;
use core::sync::atomic::{AtomicUsize, Ordering};

/// The tree of `Trade`, declared as label 1.
const TRADE: &str = "Trade@1";
const ROW: &[u8] = b"node:1:row";
const COUNTER: &[u8] = b"counter:entries";

/// The commit timestamp of entry `index` of a history that starts at `ts`.
fn commit(ts: u64, index: u64) -> u64 {
    ts + index * 10
}

/// The bound entry `index` closes: above its own commit, below the next one.
fn closed(ts: u64, index: u64) -> u64 {
    commit(ts, index) + 5
}

/// Entry `index`: a unit of `mutations`, and the bound it closes.
fn entry(ts: u64, index: u64, mutations: Vec<Mutation>) -> Entry {
    use openraft::entry::RaftEntry;
    let proposal = RaftProposal {
        id: ProposalId::from_raw(index),
        mutations,
        commit_ts: Timestamp::from_raw(commit(ts, index)),
        start_ts: Timestamp::from_raw(commit(ts, index) - 1),
        bypass_rate_limiter: false,
    };
    let request = Request {
        proposals: vec![proposal],
        closed_below: closed(ts, index),
    };
    Entry::new_normal(log_id(1, index), request)
}

fn put(partition: PartitionId, key: Vec<u8>, value: Vec<u8>) -> Mutation {
    Mutation::Put {
        partition,
        key,
        value,
    }
}

/// What declares `Trade`.
fn declaration() -> [Mutation; 2] {
    let id = LabelId::new(1).expect("a label id");
    let mut schema = LabelSchema::new("Trade", PlacementPolicy::NodeId);
    schema.set_storage_layout(StorageLayout::Columnar);
    let binding = LabelBinding {
        id,
        revision: 1,
        state: BindingState::Declared,
    };
    [
        put(
            PartitionId::Schema,
            encode_label_schema_key(id, 1),
            schema.to_msgpack().expect("encode"),
        ),
        put(
            PartitionId::Schema,
            encode_label_current_revision_key("Trade"),
            binding.encode().to_vec(),
        ),
    ]
}

/// `Trade`'s one row, as entry `index` writes it.
fn trade_row(index: u64) -> Mutation {
    Mutation::TableRow {
        tree: TRADE.into(),
        label: LabelId::new(1).expect("a label id"),
        key: b"k".to_vec(),
        value: index.to_string().into_bytes(),
    }
}

/// What entry `index` writes to the partitions: a row, and one more counted.
fn partition_writes(index: u64) -> [Mutation; 2] {
    let row = put(
        PartitionId::Node,
        ROW.to_vec(),
        index.to_string().into_bytes(),
    );
    let one = Mutation::Merge {
        partition: PartitionId::Counter,
        key: COUNTER.to_vec(),
        operand: coordinode_storage::engine::merge::encode_counter_delta(1),
    };
    [row, one]
}

type Rows = Vec<(Vec<u8>, Vec<u8>)>;

/// `Trade` holding what entry `index` wrote.
fn holding(index: u64) -> Rows {
    vec![(b"k".to_vec(), index.to_string().into_bytes())]
}

/// `Trade` of `namespace` as of `view`.
fn trade(engine: &StorageEngine, namespace: NamespaceId, view: u64) -> Result<Rows, StorageError> {
    let engine = engine.deployment().engine(namespace).expect("bind");
    engine.columnar_scan(TRADE, view)
}

/// The partitions hold what the entries through `index` wrote, `counted` of
/// them counted.
fn check_partitions(engine: &StorageEngine, index: u64, counted: i64, when: &str) {
    let row = engine.get(Partition::Node, ROW).expect("read");
    assert_eq!(
        row.as_deref(),
        Some(index.to_string().as_bytes()),
        "{when}: the row"
    );
    let count = engine
        .get(Partition::Counter, COUNTER)
        .expect("read")
        .expect("the counter");
    let count = coordinode_storage::engine::merge::decode_counter(&count).expect("decode");
    assert_eq!(count, counted, "{when}: each entry counted once");
}

/// Wait out `bound`: every clock of this host is past it.
fn pass(bound: u64) {
    let clock = TimestampOracle::new();
    while clock.next().as_raw() <= bound {}
}

/// A table a snapshot brings further along than the snapshot itself takes
/// none of the entries it holds again, in the process that installed it: the
/// row half of such an entry lands, the columnar half does not, and from the
/// table's own position on both do. A table of the same tree id in the
/// namespace beside it, which came at the snapshot's position, takes them all.
/// Bug prevented: only partitions were left alone until the applies passed
/// them, and the table's rows went back to what each older entry wrote.
#[tokio::test(flavor = "multi_thread")]
async fn a_table_ahead_of_its_snapshot_takes_no_entry_twice() {
    let (sending, receiving) = (PowerRig::new(), PowerRig::new());
    let (leader, clock) = open_rig_engine(&sending);
    let (follower, follower_clock) = open_rig_engine(&receiving);
    let own = leader.namespace();
    let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&leader), Some(clock.clone()))
        .expect("open the leader");
    let mut fsm = CoordinodeStateMachine::with_oracle(Arc::clone(&follower), Some(follower_clock))
        .expect("open the follower");

    let ts = clock.next().as_raw();
    let create = MetadataCommand::CreateNamespace {
        name: "beside".into(),
        token: coordinode_storage::engine::metadata::namespace_token(),
        storage: Default::default(),
    };
    let first = entry(ts, 1, unit![Mutation::Command(create)]);
    apply_entries(&mut sm, vec![first]).await;
    let beside = leader
        .deployment()
        .namespace_id("beside")
        .expect("the namespace");
    // Both halves of an entry in one unit, in both namespaces.
    let mixed = |index: u64| {
        let [row, one] = partition_writes(index);
        let mut unit = in_namespace(own, [row, one, trade_row(index)]);
        unit.extend(in_namespace(beside, [trade_row(index)]));
        entry(ts, index, unit)
    };
    let mut declared = in_namespace(own, declaration());
    declared.extend(in_namespace(beside, declaration()));
    let entries = vec![entry(ts, 2, declared), mixed(3), mixed(4)];
    apply_entries(&mut sm, entries).await;

    // The leader's own table is a copy taken at entry 8, its applies at 4.
    let through = |index| rmp_serde::to_vec(&log_id(1, index)).expect("encode");
    let position = through(8);
    let copy = vec![(TRADE.to_owned(), holding(8))];
    let at = |_: &str| Some((9, position.as_slice()));
    leader.replace_columnar_tables(copy, at).expect("the copy");
    leader
        .deployment()
        .serve_replaced_trees(5)
        .expect("serve what stands at 5");
    let (meta, bytes) = sent(pinned(&mut sm).await);
    assert_eq!(meta.last_log_id, Some(log_id(1, 4)));

    pass(closed(ts, 9));
    fsm.install_snapshot(&meta, received(&follower, &bytes))
        .await
        .expect("install");
    let latest = |namespace| trade(&follower, namespace, u64::MAX).expect("scan");
    assert_eq!(latest(own), holding(8), "installed");
    assert_eq!(latest(beside), holding(4), "installed");
    for index in 5..=8 {
        assert_eq!(follower.settled_view(), None, "before {index}: owed");
        apply_entries(&mut fsm, vec![mixed(index)]).await;
        let counted = i64::try_from(index).expect("small") - 2;
        check_partitions(&follower, index, counted, &format!("after {index}"));
        assert_eq!(latest(own), holding(8), "after {index}: held already");
        assert_eq!(latest(beside), holding(index), "after {index}");
    }
    // The applies stand where the table does.
    let bound = closed(ts, 8);
    assert_eq!(follower.settled_view(), Some(bound));
    for namespace in [own, beside] {
        let served = trade(&follower, namespace, bound).expect("served");
        assert_eq!(served, holding(8), "{namespace}");
    }

    apply_entries(&mut fsm, vec![mixed(9)]).await;
    check_partitions(&follower, 9, 7, "after 9");
    for namespace in [own, beside] {
        assert_eq!(latest(namespace), holding(9), "{namespace}: written by 9");
    }
}

/// A member stopped right after a snapshot's rows took a table's place, with
/// nothing more written of it: reopened, it knows the table stands at the
/// snapshot, serves no view of it, and gives it none of the entries the log
/// brings again; once those have applied it serves exactly the snapshot's
/// rows, an empty table included, with nobody writing anything.
/// Bugs prevented: the reopened member took the table to stand where the log
/// does and applied the entries over the newer rows; and it did not know the
/// table still refused the group's views, so it reported them served and every
/// read of the table failed.
#[tokio::test(flavor = "multi_thread")]
async fn a_table_whose_install_stopped_after_its_rows_is_served_once_caught_up() {
    for has_rows in [true, false] {
        // The member knew the table, or meets it in the snapshot.
        for applied in [3, 1] {
            stopped_after_the_rows(has_rows, applied).await;
        }
    }
}

async fn stopped_after_the_rows(has_rows: bool, applied: u64) {
    let at = format!("rows: {has_rows}, applied: {applied}");
    let sending = PowerRig::new();
    let receiving = Arc::new(PowerRig::new());
    let (leader, clock) = open_rig_engine(&sending);
    let (follower, follower_clock) = open_rig_engine(&receiving);
    let own = leader.namespace();
    let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&leader), Some(clock.clone()))
        .expect("open the leader");
    let mut fsm = CoordinodeStateMachine::with_oracle(Arc::clone(&follower), Some(follower_clock))
        .expect("open the follower");

    let ts = clock.next().as_raw();
    let entries: Vec<Entry> = (1..=8)
        .map(|index| {
            let mut writes = partition_writes(index).to_vec();
            if index == 2 {
                writes.extend(declaration());
            } else if index > 2 && has_rows {
                writes.push(trade_row(index));
            }
            entry(ts, index, in_namespace(own, writes))
        })
        .collect();
    let known = usize::try_from(applied).expect("small");
    apply_entries(&mut fsm, entries[..known].to_vec()).await;
    let through = rmp_serde::to_vec(&log_id(1, applied)).expect("encode");
    follower.fold_raft_coverage(0, applied + 1, &through, |_| false);
    follower.persist().expect("persist");
    apply_entries(&mut sm, entries.clone()).await;
    let (meta, bytes) = sent(pinned(&mut sm).await);
    let bound = closed(ts, 8);
    pass(bound);

    // From the moment the rows are in, the member writes nothing more.
    let stops = Arc::new(AtomicUsize::new(0));
    follower.deployment().set_table_replaced_hook(Some({
        let (rig, stops) = (Arc::clone(&receiving), Arc::clone(&stops));
        Box::new(move || {
            use lsm_tree::fs::FaultOp;
            stops.fetch_add(1, Ordering::SeqCst);
            for op in [
                FaultOp::Open,
                FaultOp::Write,
                FaultOp::SyncAll,
                FaultOp::SyncData,
                FaultOp::Rename,
            ] {
                rig.fail_from(op, 0);
            }
        })
    }));
    let snapshot = received(&follower, &bytes);
    let stopped = fsm.install_snapshot(&meta, snapshot).await;
    assert!(stopped.is_err(), "{at}: nothing was written after the rows");
    assert_eq!(stops.load(Ordering::SeqCst), 1, "{at}");
    drop(fsm);
    receiving.cut(follower);

    let held = if has_rows { holding(8) } else { Vec::new() };
    let clock = Arc::new(TimestampOracle::new());
    let deployment = Deployment::open_with_oracle(&receiving.config(), Arc::clone(&clock))
        .expect("reopen the store");
    let follower = Arc::new(deployment.engine(own).expect("bind"));
    drop(deployment);
    let coverage = follower.raft_coverage().expect("read");
    assert_eq!(
        coverage.resume_point().map(|(next, _)| next),
        Some(applied + 1),
        "{at}: the log was not bound to the snapshot"
    );
    let table = UnitTree::Table {
        namespace: own,
        id: TRADE,
    };
    assert_eq!(trade(&follower, own, u64::MAX).expect("scan"), held, "{at}");
    assert!(
        coverage.holds(table, 8, 0) && !coverage.holds(table, 9, 0),
        "{at}: the table stands at the snapshot"
    );
    let mut fsm = CoordinodeStateMachine::with_oracle(Arc::clone(&follower), Some(clock))
        .expect("the state machine opens");
    assert_eq!(follower.settled_view(), None, "{at}: no view is served");
    let early = trade(&follower, own, bound);
    assert!(
        matches!(early, Err(StorageError::SnapshotOutsideRetention { .. })),
        "{at}: read before the member caught up: {early:?}"
    );

    let again = Arc::new(AtomicUsize::new(0));
    follower.deployment().set_columnar_row_hook(Some({
        let again = Arc::clone(&again);
        Box::new(move || {
            again.fetch_add(1, Ordering::SeqCst);
        })
    }));
    apply_entries(&mut fsm, entries[known..].to_vec()).await;
    assert_eq!(again.load(Ordering::SeqCst), 0, "{at}: applied twice");
    assert_eq!(follower.settled_view(), Some(bound), "{at}: caught up");
    let served = trade(&follower, own, bound);
    assert!(
        matches!(&served, Ok(rows) if *rows == held),
        "{at}: caught up, {served:?}"
    );
    check_partitions(&follower, 8, 8, &at);
}
