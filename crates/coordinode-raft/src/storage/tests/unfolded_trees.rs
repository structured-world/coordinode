//! What a tree without a bound of its own does to the point the applies resume
//! at: the bounds of the trees beside it say nothing of what it holds.

use super::*;
use coordinode_core::namespace::NamespaceId;
use coordinode_core::txn::proposal::{MetadataCommand, ProposalId, in_namespace};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_storage::engine::core::Deployment;
use coordinode_storage::engine::scope::{Scope, TreeId};
use coordinode_test_fixtures::PowerRig;

const ROW: &[u8] = b"node:1:b";
const COUNTER: &[u8] = b"counter:neighbour";

fn entry(index: u64, ts: u64, mutations: Vec<Mutation>) -> Entry {
    use openraft::entry::RaftEntry;
    let proposal = RaftProposal {
        id: ProposalId::from_raw(index),
        mutations,
        commit_ts: Timestamp::from_raw(ts),
        start_ts: Timestamp::from_raw(ts - 1),
        bypass_rate_limiter: false,
    };
    Entry::new_normal(log_id(1, index), Request::single(proposal))
}

/// Entries 1..=3 applied: a namespace created, a row of it, and one added to
/// a counter of the namespace beside it. The power is cut while the first
/// fold goes to disk: every tree has its bound there but the new namespace's,
/// which have nothing there. The log holds all three. Returns the member's own
/// namespace and the new one.
async fn cut_in_the_first_fold(rig: &PowerRig) -> (NamespaceId, NamespaceId) {
    let (engine, oracle) = open_rig_engine(rig);
    let own = engine.namespace();
    let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
    let mut sm =
        CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(Arc::clone(&oracle)))
            .expect("open state machine");
    let ts = oracle.current().as_raw() + 1_000;

    let create = MetadataCommand::CreateNamespace {
        name: "created".into(),
        token: coordinode_storage::engine::metadata::namespace_token(),
        storage: Default::default(),
    };
    let first = entry(1, ts + 1, unit![Mutation::Command(create)]);
    append_durable(&mut log, vec![first.clone()]).await;
    apply_entries(&mut sm, vec![first]).await;
    let created = engine
        .deployment()
        .namespace_id("created")
        .expect("the namespace");
    let row = Mutation::Put {
        partition: PartitionId::Node,
        key: ROW.to_vec(),
        value: b"acknowledged".to_vec(),
    };
    let one = Mutation::Merge {
        partition: PartitionId::Counter,
        key: COUNTER.to_vec(),
        operand: coordinode_storage::engine::merge::encode_counter_delta(1),
    };
    let rest = vec![
        entry(2, ts + 2, in_namespace(created, [row])),
        entry(3, ts + 3, unit![one]),
    ];
    append_durable(&mut log, rest.clone()).await;
    apply_entries(&mut sm, rest).await;

    let through = rmp_serde::to_vec(&log_id(1, 3)).expect("encode");
    engine.fold_raft_coverage(0, 4, &through, |_| false);
    for &part in Partition::all() {
        engine.persist_partition(part).expect("persist");
    }
    drop(sm);
    drop(log);
    rig.cut(engine);
    (own, created)
}

/// The store again, bound to the member's `own` namespace: it holds two, so
/// it does not open as a store of one.
fn reopen(rig: &PowerRig, own: NamespaceId) -> (Arc<StorageEngine>, Arc<TimestampOracle>) {
    let oracle = Arc::new(TimestampOracle::new());
    let deployment =
        Deployment::open_with_oracle(&rig.config(), Arc::clone(&oracle)).expect("reopen the store");
    (Arc::new(deployment.engine(own).expect("bind")), oracle)
}

/// The new namespace's row is there, and the neighbour's counter took its one
/// addition once.
fn check(engine: &StorageEngine, created: NamespaceId, when: &str) {
    let bound = engine.deployment().engine(created).expect("bind");
    let row = bound.get(Partition::Node, ROW).expect("read");
    assert_eq!(row.as_deref(), Some(b"acknowledged".as_slice()), "{when}");
    let counted = engine
        .get(Partition::Counter, COUNTER)
        .expect("read")
        .expect("the counter");
    let counted = coordinode_storage::engine::merge::decode_counter(&counted).expect("decode");
    assert_eq!(counted, 1, "{when}: added once");
}

/// A namespace created since the last fold has no bound on disk, and its
/// entries are in the log: the member takes them from there, while the trees
/// beside it, whose bound is past them, take none twice. Bug prevented: the
/// applies resumed after the neighbours' bound, and an acknowledged row the
/// log still held was never applied again.
#[tokio::test]
async fn a_namespace_the_fold_did_not_reach_is_applied_from_the_log() {
    let rig = PowerRig::new();
    let (own, created) = cut_in_the_first_fold(&rig).await;
    for when in ["the first start", "the next start"] {
        let (engine, oracle) = reopen(&rig, own);
        let engine = replay_log(engine, oracle).await;
        check(&engine, created, when);
        rig.cut(engine);
    }
}

/// The log keeps what such a namespace lacks until it is applied again: a
/// purge asked for before the replay removes and records nothing. Bug
/// prevented: the purge went by the neighbours' bound, and the entries were
/// gone before the namespace took them.
#[tokio::test]
async fn a_purge_before_the_replay_keeps_what_an_unfolded_namespace_lacks() {
    let rig = PowerRig::new();
    let (own, created) = cut_in_the_first_fold(&rig).await;
    {
        let (engine, oracle) = reopen(&rig, own);
        let mut log = LogStore::open(Arc::clone(&engine)).expect("reopen log");
        let sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle))
            .expect("reopen state machine");
        log.purge(log_id(1, 3)).await.expect("put off, not fatal");
        assert_eq!(log.purge.purged().expect("purged"), None);
        drop(sm);
        drop(log);
        rig.cut(engine);
    }
    let (engine, oracle) = reopen(&rig, own);
    let engine = replay_log(engine, oracle).await;
    check(&engine, created, "after the purge");
}

/// The entries of a group through 8: a namespace created, a row of it, and
/// one added to a counter of the namespace beside it by each entry from 3 on
/// but the last, which writes the row again.
fn idle_history(ts: u64) -> Vec<Entry> {
    let create = MetadataCommand::CreateNamespace {
        name: "idle".into(),
        token: coordinode_storage::engine::metadata::namespace_token(),
        storage: Default::default(),
    };
    let row = |value: &[u8]| Mutation::Put {
        partition: PartitionId::Node,
        key: ROW.to_vec(),
        value: value.to_vec(),
    };
    // The id every new store gives the first namespace created in it.
    let idle = {
        let (_dir, engine) = test_engine();
        let probe = unit![Mutation::Command(create.clone())];
        engine.apply_proposal_at(&probe, ts).expect("create");
        engine.deployment().namespace_id("idle").expect("its id")
    };
    let one = || Mutation::Merge {
        partition: PartitionId::Counter,
        key: COUNTER.to_vec(),
        operand: coordinode_storage::engine::merge::encode_counter_delta(1),
    };
    (1..=8)
        .map(|index| {
            let mutations = match index {
                1 => unit![Mutation::Command(create.clone())],
                2 => in_namespace(idle, [row(b"old")]),
                8 => in_namespace(idle, [row(b"new")]),
                _ => unit![one()],
            };
            entry(index, ts + index, mutations)
        })
        .collect()
}

/// What a tree answers a persist with once a sync of one of its flushed files
/// was refused to another caller.
const REFUSED_BEFORE: &str = "a file a deferred install wrote failed to sync";

/// What a power cut during an install found.
struct InstallCut {
    /// The disk stopped the install.
    stopped: bool,
    /// The install was told by the tree of a sync refused to another caller.
    told_later: bool,
    /// A tree of the namespace was left owed.
    owed: bool,
}

/// Install the snapshot `bytes`, taken at entry 8, on a member at entry 5
/// whose namespace "idle" closed at entry 2 and whose log is purged past it.
/// The disk stops accepting `op`s on that namespace's tree of `part`, `skip`
/// after the install came to the namespace, and the power is cut. The member
/// starts: its applies resume at or past the purge, which the consensus engine
/// requires, and the snapshot installs again. With `told_first`, another
/// caller's persist of a row of that tree is the one the disk refuses, before
/// the install comes to it.
async fn idle_install_cut_at(
    part: Partition,
    op: lsm_tree::fs::FaultOp,
    skip: u64,
    told_first: bool,
    entries: &[Entry],
    meta: &SnapshotMeta,
    bytes: &[u8],
) -> InstallCut {
    let purged = log_id(1, 4);
    let rig = Arc::new(PowerRig::new());
    let (engine, oracle) = open_rig_engine(&rig);
    let own = engine.namespace();
    let mut log = LogStore::open(Arc::clone(&engine)).expect("open log");
    let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle))
        .expect("open state machine");
    append_durable(&mut log, entries[..5].to_vec()).await;
    let through = |index| rmp_serde::to_vec(&log_id(1, index)).expect("encode");

    apply_entries(&mut sm, entries[..2].to_vec()).await;
    engine.fold_raft_coverage(0, 3, &through(2), |_| false);
    engine.persist().expect("persist");
    let deployment = Arc::clone(engine.deployment());
    let idle = deployment.namespace_id("idle").expect("the namespace");
    close_idle(&engine, idle);
    apply_entries(&mut sm, entries[2..5].to_vec()).await;
    engine.fold_raft_coverage(3, 6, &through(5), |_| false);
    engine.persist().expect("persist");
    log.purge(purged).await.expect("purge");
    assert_eq!(log.purge.purged().expect("purged"), Some(purged));

    let at = format!("{part:?}, {op:?} {skip}");
    let snapshot = received(&engine, bytes);
    let injected = format!("injected fault on {op:?}");
    let dir = TreeId::namespace(idle, part).dir();
    *crate::snapshot::BEFORE_NAMESPACE.lock() = Some({
        let (rig, dir) = (Arc::clone(&rig), dir.clone());
        let (deployment, injected) = (Arc::clone(&deployment), injected.clone());
        Box::new(move |namespace| {
            if namespace != idle {
                return Ok(());
            }
            let bound = deployment.engine(idle).expect("bind");
            if told_first {
                bound.put(part, b"another", b"row").expect("write");
            }
            rig.fail_from_in(&dir, op, skip);
            // A persist that asks for no such sync is refused nothing.
            if told_first && let Err(e) = bound.persist_partition(part) {
                assert!(e.to_string().contains(&injected), "{e}");
            }
            Ok(())
        })
    });
    let refused = sm.install_snapshot(meta, snapshot).await.err();
    *crate::snapshot::BEFORE_NAMESPACE.lock() = None;
    // A flush or compaction worker may be the one the disk refused. The tree
    // then tells every later persist, and not in the disk's words.
    let told_later = refused
        .as_ref()
        .is_some_and(|e| e.to_string().contains(REFUSED_BEFORE))
        && rig.take_syncs_in(&dir, op) > skip;
    // Any other error would end no search for the last cut.
    if let Some(e) = &refused {
        assert!(told_later || e.to_string().contains(&injected), "{at}: {e}");
    }
    let stopped = refused.is_some();
    drop((sm, log, deployment));
    rig.cut(engine);

    let (engine, oracle) = reopen(&rig, own);
    let owed = engine.pending_rebuilds().expect("intents");
    let owed = owed.iter().any(|tree| tree.scope == Scope::Namespace(idle));
    drop(LogStore::open(Arc::clone(&engine)).expect("the log opens"));
    let resumed = applied_point(&engine).expect("the applied point");
    assert!(resumed >= Some(purged), "{at}: behind the log, {resumed:?}");
    let mut sm = CoordinodeStateMachine::with_oracle(Arc::clone(&engine), Some(oracle))
        .expect("the state machine opens");
    if stopped {
        assert_eq!(engine.settled_view(), None, "{at}: a view of a part");
    }
    sm.install_snapshot(meta, received(&engine, bytes))
        .await
        .expect("the snapshot installs again");
    let bound = engine.deployment().engine(idle).expect("bind");
    let row = bound.get(Partition::Node, ROW).expect("read");
    assert_eq!(row.as_deref(), Some(b"new".as_slice()), "{at}");
    // One by each of the entries 3..=7: none is missed, none taken twice.
    let counted = engine
        .get(Partition::Counter, COUNTER)
        .expect("read")
        .expect("the neighbour's counter");
    let counted = coordinode_storage::engine::merge::decode_counter(&counted).expect("decode");
    assert_eq!(counted, 5, "{at}: the neighbour's additions");
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
    InstallCut {
        stopped,
        told_later,
        owed,
    }
}

/// The snapshot of [`idle_history`] taken at its last entry, and the history.
async fn idle_snapshot() -> (Vec<Entry>, SnapshotMeta, Vec<u8>) {
    // An hour past the clock: later than what each member's store writes of
    // its own when it is made.
    let ts = TimestampOracle::new().next().as_raw() + 3_600_000_000;
    let entries = idle_history(ts);
    let (_dir, engine) = test_engine();
    let mut sm = CoordinodeStateMachine::new(Arc::clone(&engine)).expect("open");
    apply_entries(&mut sm, entries.clone()).await;
    let (meta, bytes) = sent(pinned(&mut sm).await);
    (entries, meta, bytes)
}

/// The disk refuses a sync of the idle namespace's tree to another caller
/// first, as to a flush or compaction worker: the install is then told by the
/// tree, not by the disk. What the cut leaves recovers as after any other
/// refused sync.
#[tokio::test(flavor = "multi_thread")]
async fn a_power_cut_after_another_caller_was_refused_the_sync_leaves_a_member_that_starts() {
    use lsm_tree::fs::FaultOp;

    let (entries, meta, bytes) = idle_snapshot().await;
    let mut told_later = 0;
    // Which of the two a table's data goes through differs between platforms.
    for op in [FaultOp::SyncAll, FaultOp::SyncData] {
        let part = Partition::Node;
        let cut = idle_install_cut_at(part, op, 0, true, &entries, &meta, &bytes).await;
        told_later += usize::from(cut.told_later);
    }
    assert!(told_later > 0, "no install was told by the tree");
}

/// A namespace closed for being idle keeps the bound it closed with, below a
/// log purged since. A snapshot stopped inside its trees leaves them owed a
/// rebuild, and the member starts all the same and takes the snapshot again.
/// Bug prevented: an owed tree at such a bound put the point the applies
/// resume at below the purge, the consensus engine refused to start on it, and
/// no leader could ever send the member its snapshot.
#[tokio::test(flavor = "multi_thread")]
async fn a_power_cut_inside_an_idle_namespaces_install_leaves_a_member_that_starts() {
    use lsm_tree::fs::FaultOp;

    // At every sync of the first tree the install replaces and of the last:
    // what a cut leaves on disk differs only from one sync to the next.
    for part in [Partition::Node, Partition::NodeHistory] {
        cut_at_every(part, &[FaultOp::SyncAll, FaultOp::SyncData]).await;
    }
}

/// The same at every write and every sync of one tree: a refused write takes
/// the install's own way of undoing what it began, which a refused sync past
/// it does not.
macro_rules! cut_in_the_tree {
    ($($name:ident: $part:ident,)*) => {
        mod a_power_cut_in_one_tree_of_an_idle_namespaces_install {
            use super::*;
            use lsm_tree::fs::FaultOp;

            $(
                #[tokio::test(flavor = "multi_thread")]
                async fn $name() {
                    let ops = [FaultOp::Write, FaultOp::SyncAll, FaultOp::SyncData];
                    cut_at_every(Partition::$part, &ops).await;
                }
            )*

            /// Every tree a namespace has is one of the above.
            #[test]
            fn covers_every_tree() {
                let mut covered = vec![$(Partition::$part),*];
                covered.sort_by_key(|part| part.name());
                let all = Partition::all().iter().copied();
                let mut own: Vec<_> = all.filter(|part| !part.is_deployment()).collect();
                own.sort_by_key(|part| part.name());
                assert_eq!(covered, own);
            }
        }
    };
}

cut_in_the_tree! {
    node: Node,
    adj: Adj,
    edge_prop: EdgeProp,
    blob: Blob,
    blob_ref: BlobRef,
    schema: Schema,
    idx: Idx,
    counter: Counter,
    vector_f32: VectorF32,
    node_history: NodeHistory,
}

/// [`idle_install_cut_at`] every one of `ops` on the tree of `part`, until
/// the install takes no more of them. A write, where asked for, and a sync are
/// each refused at least once, and some refusal leaves a tree owed.
async fn cut_at_every(part: Partition, ops: &[lsm_tree::fs::FaultOp]) {
    let (entries, meta, bytes) = idle_snapshot().await;
    let (mut left_owed, mut writes, mut syncs) = (false, 0, 0);
    for &op in ops {
        for skip in 0.. {
            let cut = idle_install_cut_at(part, op, skip, false, &entries, &meta, &bytes).await;
            if !cut.stopped {
                break;
            }
            left_owed |= cut.owed;
            match op {
                lsm_tree::fs::FaultOp::Write => writes += 1,
                _ => syncs += 1,
            }
        }
    }
    assert!(left_owed, "{part:?}: no refusal left a tree owed");
    assert!(
        writes > 0 || !ops.contains(&lsm_tree::fs::FaultOp::Write),
        "{part:?}: no write was refused"
    );
    // Which of the two syncs a platform's flush goes through differs.
    assert!(syncs > 0, "{part:?}: no sync was refused");
}

/// A member alone that recorded a loss through entry 5, with every tree
/// holding the entries through 6 but one whose replacement did not end: that
/// tree may lack what was lost, so the member is refused and the record of
/// the loss stays, at every start. The replacement done, it opens. Bug
/// prevented: a tree without a bound was left out of the count, and the
/// record of the loss was erased.
#[tokio::test]
async fn a_loss_an_unfinished_replacement_may_lack_refuses_a_member_alone() {
    let (_dir, config) = log_with_a_hole_at_3(5).await;
    {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        let (_, through) =
            LogStore::open_with(Arc::clone(&engine), LostCommitted::CatchUp).expect("open");
        assert_eq!(through, Some(log_id(1, 5)), "the loss is recorded");
    }
    data_holds_through(&config, log_id(1, 6));
    {
        let engine = StorageEngine::open(&config).expect("reopen engine");
        drop(
            engine
                .begin_partition_rebuild(Partition::Node, &Vec::new())
                .expect("begin"),
        );
    }

    for start in ["the first start", "the next start"] {
        let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
        let refused = LogStore::open(Arc::clone(&engine))
            .err()
            .expect("the tree may lack what was lost");
        assert!(
            refused.to_string().contains("index 5"),
            "{start}: {refused}"
        );
        let recorded: Option<LogId> =
            load_stored(&engine, Partition::Raft, KEY_CATCH_UP).expect("the record");
        assert_eq!(recorded, Some(log_id(1, 5)), "{start}");
    }

    let engine = Arc::new(StorageEngine::open(&config).expect("reopen engine"));
    let repair = engine
        .begin_partition_rebuild(Partition::Node, &Vec::new())
        .expect("begin again");
    let through = rmp_serde::to_vec(&log_id(1, 6)).expect("encode");
    engine
        .finish_raft_rebuild(repair, 7, &through)
        .expect("finish");
    LogStore::open(Arc::clone(&engine)).expect("every tree holds what was lost");
}
