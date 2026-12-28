use super::*;
use coordinode_core::txn::proposal::{
    Mutation, PartitionId, ProposalIdGenerator, ProposalPipeline, RaftProposal,
};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::partition::Partition;

/// A unit of the store's namespace: its marker, then the operations listed.
macro_rules! unit {
    ($($mutation:expr),* $(,)?) => {
        coordinode_storage::engine::scope::store_unit([$($mutation),*])
    };
}

fn test_engine() -> (tempfile::TempDir, Arc<StorageEngine>) {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = Arc::new(StorageEngine::open(&config).expect("open"));
    (dir, engine)
}

/// A snapshot is due when the log moved by either threshold, entries or
/// bytes, and the minimum interval since the last one has passed. Time
/// alone never makes one due: a trickle of writes would otherwise capture
/// the whole store every interval while the log stays small; and however
/// fast the log grows, snapshots come no closer than the minimum interval.
#[test]
fn a_snapshot_is_due_on_log_growth_past_the_minimum_interval() {
    let config = SnapshotTriggerConfig {
        logs_since_last: 10,
        log_bytes: 1000,
        min_interval: std::time::Duration::from_secs(60),
    };
    let secs = std::time::Duration::from_secs;
    let moved = |entries, bytes| LogGrowth { entries, bytes };
    assert_eq!(
        snapshot_due(moved(0, 1000), secs(60), &config),
        Some("log size")
    );
    assert_eq!(
        snapshot_due(moved(10, 0), secs(60), &config),
        Some("entries")
    );
    assert_eq!(
        snapshot_due(moved(1_000_000, 5000), secs(59), &config),
        None,
        "not sooner than the minimum interval"
    );
    assert_eq!(
        snapshot_due(moved(9, 999), secs(3600), &config),
        None,
        "time alone is not a reason"
    );
    assert_eq!(snapshot_due(moved(0, 0), secs(0), &config), None);
}

/// openraft takes no snapshot on its own: both thresholds belong to the
/// trigger task, under its minimum interval. The rest of the Raft
/// configuration stays the node's default.
#[test]
fn openraft_takes_no_snapshot_of_its_own() {
    let config = SnapshotTriggerConfig {
        logs_since_last: 1234,
        ..Default::default()
    }
    .raft_config(ElectionTiming::RACK, ElectionPreference::Ordinary);
    assert_eq!(config.snapshot_policy, openraft::SnapshotPolicy::Never);
    assert_eq!(
        config.max_payload_entries,
        default_raft_config().max_payload_entries
    );
}

/// A snapshot transfer is given the time of a dial and a call to open,
/// whatever the operator set them to, not openraft's own 200 ms.
#[test]
fn a_transfer_opens_within_a_dial_and_a_call() {
    use std::time::Duration;
    let opening = |connect, call| {
        let timeouts = coordinode_wire::peer::PeerTimeouts {
            connect,
            call,
            ..Default::default()
        };
        openraft::network::RPCOption::new(Duration::from_millis(snapshot_timeout_ms(timeouts)))
            .soft_ttl()
    };
    let (dial, call) = (Duration::from_secs(5), Duration::from_secs(30));
    let given = opening(dial, call);
    assert!(
        given >= dial + call && given < dial + call + Duration::from_millis(2),
        "{given:?}"
    );
    // Short ones are not rounded away, and the longest are not cut short.
    assert!(
        opening(Duration::from_millis(1), Duration::from_millis(1)) >= Duration::from_millis(2)
    );
    assert!(opening(dial, Duration::MAX) > Duration::from_secs(u64::from(u32::MAX)));
}

/// The member's timing reaches openraft: a personal-fleet profile and a
/// member that stands last both change the election window the engine runs.
#[test]
fn the_member_timing_reaches_the_engine_config() {
    // The harness's generous window would lengthen the rack profile; the
    // fleet profile and the stands-last window are longer than it anyway.
    let fleet = SnapshotTriggerConfig::default()
        .raft_config(ElectionTiming::PERSONAL_FLEET, ElectionPreference::Ordinary);
    assert_eq!(fleet.heartbeat_interval, 2_000);
    assert_eq!(fleet.election_timeout_min, 20_000);
    assert_eq!(fleet.election_timeout_max, 40_000);

    let last = SnapshotTriggerConfig::default()
        .raft_config(ElectionTiming::PERSONAL_FLEET, ElectionPreference::Last);
    assert_eq!(last.election_timeout_min, 80_000);
    assert_eq!(last.election_timeout_max, 120_000);
    assert!(last.validate().is_ok(), "openraft accepts the window");
}

/// A member that stands last stands after every other member under the rack
/// profile too, whatever the harness's generous window does to it: the
/// preference is derived from the group's window as widened, not widened
/// after the fact.
#[test]
fn a_member_that_stands_last_stays_last_on_the_rack_profile() {
    let ordinary = SnapshotTriggerConfig::default()
        .raft_config(ElectionTiming::RACK, ElectionPreference::Ordinary);
    let last = SnapshotTriggerConfig::default()
        .raft_config(ElectionTiming::RACK, ElectionPreference::Last);
    assert!(
        last.election_timeout_min > ordinary.election_timeout_max,
        "last stands from {} ms, the others by {} ms",
        last.election_timeout_min,
        ordinary.election_timeout_max
    );
}

/// A snapshot build still running when the node shuts down holds the engine
/// on its blocking thread. Shutdown waits for it, so the caller that reopens
/// the directory right after finds it free rather than locked.
#[tokio::test(flavor = "multi_thread")]
async fn a_directory_reopens_right_after_a_shutdown_during_a_snapshot() {
    let (dir, engine) = test_engine();
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;

    crate::storage::BUILD_DELAY_MS.store(1500, core::sync::atomic::Ordering::Relaxed);
    let (compaction, raft) = (node.compaction.clone(), Arc::clone(&node.raft));
    let applied = node.applied_index();
    let asked = tokio::spawn(async move { compaction.cover(&raft, applied).await });
    // Let it begin before the shutdown.
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    assert!(!asked.is_finished(), "the flush is under way");
    node.shutdown().await.expect("shutdown");
    drop(node);
    drop(engine);

    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    StorageEngine::open(&config).expect("the directory is free after shutdown");
}

/// `checkpoint` returns only once a snapshot covers what was applied when it
/// was called, however long the build takes: a pre-shutdown checkpoint that
/// returned early would let the shutdown proceed without it.
#[tokio::test(flavor = "multi_thread")]
async fn a_checkpoint_returns_once_the_snapshot_covers_the_applied_log() {
    use openraft::async_runtime::watch::WatchReceiver;

    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine).await.expect("bootstrap");
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    let proposal = RaftProposal {
        id: ProposalIdGenerator::new().next(),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: b"node:1:checkpoint".to_vec(),
            value: b"v".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(100),
        start_ts: Timestamp::from_raw(99),
        bypass_rate_limiter: false,
    };
    node.pipeline()
        .propose_and_wait(&proposal)
        .expect("propose");
    let applied = node
        .raft()
        .metrics()
        .borrow_watched()
        .last_applied
        .map(|id| id.index);

    // A build slower than any fixed pause the checkpoint could take.
    crate::storage::BUILD_DELAY_MS.store(1500, core::sync::atomic::Ordering::Relaxed);
    node.checkpoint().await.expect("checkpoint");

    let snapshot = node
        .raft()
        .metrics()
        .borrow_watched()
        .snapshot
        .map(|id| id.index);
    assert!(
        snapshot >= applied,
        "checkpoint returned with snapshot {snapshot:?} behind the applied {applied:?}"
    );
    node.shutdown().await.expect("shutdown");
}

/// Entries applied together are each applied as soon as it is done, while the
/// metrics move once all of them are: a checkpoint called between them covers
/// the ones done already, whose writers were answered.
/// Bug prevented: the checkpoint took what to cover from the metrics and
/// returned at once, on a snapshot older than a write already acknowledged.
#[tokio::test(flavor = "multi_thread")]
async fn a_checkpoint_covers_an_entry_applied_before_the_rest_of_its_batch() {
    use core::time::Duration;
    use openraft::async_runtime::watch::WatchReceiver;

    const WAIT: Duration = Duration::from_secs(20);
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine).await.expect("bootstrap");
    let pipeline = Arc::new(node.pipeline());
    let write = |n: u64| {
        let proposal = RaftProposal {
            id: ProposalIdGenerator::with_base(n << 32).next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: format!("node:1:{n}").into_bytes(),
                value: b"v".to_vec(),
            }],
            commit_ts: Timestamp::from_raw(100 * n),
            start_ts: Timestamp::from_raw(100 * n - 1),
            bypass_rate_limiter: false,
        };
        let pipeline = Arc::clone(&pipeline);
        tokio::task::spawn_blocking(move || pipeline.propose_and_wait(&proposal))
    };
    let committed = |index: u64| {
        let raft = Arc::clone(&node.raft);
        async move {
            loop {
                let reached = raft
                    .with_raft_state(move |state| {
                        state.local_committed().is_some_and(|id| id.index >= index)
                    })
                    .await
                    .expect("the member runs");
                if reached {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
    };
    let snapshot = || {
        let metrics = node.raft().metrics().borrow_watched().clone();
        metrics.snapshot.map(|id| id.index)
    };

    // The one entry a new leader appends on its own, at any moment after it
    // leads: applied first, it takes no index between the test's writes.
    let mut applied = node.subscribe_applied();
    let recorded = applied.wait_for(|_| node.version.group_pair().is_some());
    let recorded = tokio::time::timeout(WAIT, recorded).await;
    drop(
        recorded
            .expect("recorded in time")
            .expect("the member runs"),
    );

    let written = write(1).await.expect("joined").expect("the first write");
    node.checkpoint().await.expect("the first checkpoint");
    let covered = node.applied_index();
    assert_eq!(
        written.applied_index,
        Some(covered),
        "the write is the last"
    );
    assert_eq!(snapshot(), Some(covered), "nothing is left to cover");

    // While the state machine is busy, what commits waits, and is then
    // applied as one batch.
    let (busy, is_busy) = tokio::sync::oneshot::channel();
    let (go_on, wait) = tokio::sync::oneshot::channel::<()>();
    let raft = Arc::clone(&node.raft);
    let holding = tokio::spawn(async move {
        raft.with_state_machine(move |_| {
            Box::pin(async move {
                busy.send(()).expect("the test waits");
                wait.await.expect("let go");
            })
        })
        .await
    });
    is_busy.await.expect("the state machine is held");
    let (first, last) = (covered + 1, covered + 2);
    let acknowledged = write(2);
    tokio::time::timeout(WAIT, committed(first))
        .await
        .expect("the first of the batch commits");
    let unfinished = write(3);
    tokio::time::timeout(WAIT, committed(last))
        .await
        .expect("the last of the batch commits");
    let (reached, release) = node.pause_apply_at(last);
    go_on.send(()).expect("held until now");
    holding.await.expect("joined").expect("the member runs");
    reached.await.expect("the apply stops at the last");
    acknowledged
        .await
        .expect("joined")
        .expect("the first is answered");
    assert_eq!(node.applied_index(), first);
    let told = node.raft().metrics().borrow_watched().last_applied;
    assert_eq!(
        told.map(|id| id.index),
        Some(covered),
        "the metrics are behind it: one batch"
    );

    // Polled once, so it has begun, before the rest of the batch goes on.
    let mut checkpoint = Box::pin(node.checkpoint());
    assert!(futures_util::poll!(checkpoint.as_mut()).is_pending());
    release.send(()).expect("the apply waits");
    tokio::time::timeout(WAIT, checkpoint)
        .await
        .expect("in time")
        .expect("checkpoint");
    let through = snapshot();
    assert!(
        through >= Some(first),
        "returned on a snapshot through {through:?}, with {first} applied when it was called"
    );
    unfinished
        .await
        .expect("joined")
        .expect("the last is answered");
    node.shutdown().await.expect("shutdown");
}

/// A checkpoint the store has no room for tells its caller so, well before
/// the time a checkpoint may take is up. The member goes on, and the same
/// call succeeds once there is room.
#[tokio::test(flavor = "multi_thread")]
async fn a_checkpoint_without_room_answers_its_caller() {
    use crate::limited_store::{give_room_back, limited_engine, take_all_room};

    let (dir, engine) = limited_engine(10_000);
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");
    let put = |n: u64| RaftProposal {
        id: ProposalIdGenerator::with_base(n << 32).next(),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: format!("node:1:{n}").into_bytes(),
            value: b"v".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(100 * n),
        start_ts: Timestamp::from_raw(100 * n - 1),
        bypass_rate_limiter: false,
    };
    node.pipeline()
        .propose_and_wait(&put(1))
        .expect("a write to persist");
    let scratch = dir.path().join("scratch");
    let taken = take_all_room(&engine, &scratch);

    let answer = tokio::time::timeout(std::time::Duration::from_secs(10), node.checkpoint())
        .await
        .expect("the caller is answered");
    assert!(
        matches!(&answer, Err(RaftNodeError::Shutdown(why)) if why.contains("no room")),
        "{answer:?}"
    );

    give_room_back(&engine, &scratch, taken);
    node.pipeline()
        .propose_and_wait(&put(2))
        .expect("the member still takes writes");
    node.checkpoint().await.expect("there is room now");
    node.shutdown().await.expect("shutdown");
}

/// While a snapshot install is under way no read passes the fence, and a
/// stop records no applied prefix over the trees it left; once it is
/// finished both are as ever.
#[tokio::test(flavor = "multi_thread")]
async fn an_unfinished_install_serves_no_read_and_folds_nothing_at_stop() {
    use crate::read_fence::{ReadConcern, ReadFenceError, ReadPreference};

    let base = |engine: &StorageEngine| {
        engine
            .raft_coverage()
            .expect("coverage")
            .base_of(engine.tree_id(Partition::Node))
    };
    for unfinished in [true, false] {
        let (_dir, engine) = test_engine();
        let node = RaftNode::single_node(Arc::clone(&engine))
            .await
            .expect("bootstrap");
        node.pipeline()
            .propose_and_wait(&RaftProposal {
                id: ProposalIdGenerator::with_base(5 << 32).next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: b"node:1:a".to_vec(),
                    value: b"v".to_vec(),
                }],
                commit_ts: Timestamp::from_raw(100),
                start_ts: Timestamp::from_raw(99),
                bypass_rate_limiter: false,
            })
            .expect("a write");
        let before = base(&engine);
        engine.deployment().begin_install();
        if !unfinished {
            engine.deployment().finish_install();
        }
        for preference in [ReadPreference::Primary, ReadPreference::Nearest] {
            let mut fence = node.read_fence();
            let served = fence
                .apply(preference, ReadConcern::Local, None, None)
                .await;
            if unfinished {
                assert!(
                    matches!(
                        &served,
                        Err(ReadFenceError::NotReady { missing, waited: false })
                            if missing.contains("installing a snapshot")
                    ),
                    "{preference:?}: {served:?}"
                );
            } else {
                served.expect("a finished install serves reads");
            }
        }
        node.shutdown().await.expect("shutdown");
        // Read once nothing applies any more: the group's own entries may
        // still have applied while the reads above were served.
        let applied = node.applied_index();
        let last = node.applied.lock().expect("lock").map(|id| id.index);
        assert_eq!(last, Some(applied), "the published index is the last");
        let after = base(&engine);
        if unfinished {
            assert_eq!(after, before, "nothing is claimed for the trees");
        } else {
            assert_eq!(after, Some(applied + 1), "the applied prefix is recorded");
        }
    }
}

/// A group formed around a store that already holds data publishes it as the
/// group's base through a snapshot, however long that snapshot takes to
/// build: a slow disk or a loaded host makes forming the group slower, never
/// makes it fail.
#[tokio::test(flavor = "multi_thread")]
async fn a_group_forms_around_existing_data_however_slow_its_snapshot() {
    use openraft::async_runtime::watch::WatchReceiver;

    let (_dir, engine) = test_engine();
    engine
        .put(Partition::Node, b"node:1:existing", b"v")
        .expect("existing data");
    // Longer than any fixed wait the formation could allow itself.
    crate::storage::BUILD_DELAY_MS.store(11_000, core::sync::atomic::Ordering::Relaxed);
    let node = RaftNode::single_node(engine)
        .await
        .expect("the group forms around the existing data");
    assert!(
        node.raft().metrics().borrow_watched().snapshot.is_some(),
        "the existing data was published as the group's base"
    );
    node.shutdown().await.expect("shutdown");
}

/// A group formed around existing data has closed it by the time its first
/// member serves: every commit the store held is below the bound, though no
/// entry of the log carried one, and the base snapshot carries the bound to
/// the members that start from it. Reopened, the member still holds it.
#[tokio::test(flavor = "multi_thread")]
async fn a_group_formed_around_existing_data_has_closed_it() {
    use coordinode_core::txn::timestamp::TimestampOracle;

    let dir = tempfile::tempdir().expect("tempdir");
    let config = coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
        coordinode_storage::engine::config::EndpointConfig::new(
            "default",
            dir.path(),
            coordinode_storage::engine::config::Media::Hdd,
            coordinode_storage::engine::config::Durability::Durable,
            coordinode_storage::engine::config::Tier::Warm,
        ),
    ]);
    let mut closed = 0;
    for formed in [false, true] {
        let oracle = Arc::new(TimestampOracle::new());
        let engine = Arc::new(
            StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).expect("open the store"),
        );
        if !formed {
            engine
                .put(Partition::Node, b"node:1:existing", b"v")
                .expect("existing data");
            closed = engine.current_seqno();
        }
        let node = RaftNode::open_with_oracle(1, Arc::clone(&engine), Some(oracle))
            .await
            .expect("open the member");
        let bound = engine.closure_frontier();
        assert!(
            bound >= closed,
            "formed before: {formed}; the bound {bound} leaves out what is below {closed}"
        );
        assert_eq!(engine.settled_view(), Some(bound));
        closed = bound;
        node.shutdown().await.expect("shutdown");
    }
}

/// A group formed over an empty store closes a first bound by itself: its
/// first command stands on a settled view, with nothing written before it.
/// Bug prevented: the leader closed a bound only after a write, and the
/// first command, waiting for a bound, waited for itself.
#[tokio::test]
async fn an_empty_group_settles_a_view_with_no_write() {
    use coordinode_core::txn::timestamp::TimestampOracle;

    let dir = tempfile::tempdir().expect("tempdir");
    let config = coordinode_storage::engine::config::StorageConfig::with_endpoints(vec![
        coordinode_storage::engine::config::EndpointConfig::new(
            "default",
            dir.path(),
            coordinode_storage::engine::config::Media::Hdd,
            coordinode_storage::engine::config::Durability::Durable,
            coordinode_storage::engine::config::Tier::Warm,
        ),
    ]);
    let oracle = Arc::new(TimestampOracle::new());
    let engine = Arc::new(
        StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).expect("open the store"),
    );
    let node = RaftNode::open_with_oracle(1, Arc::clone(&engine), Some(oracle))
        .await
        .expect("open the member");
    tokio::time::timeout(
        std::time::Duration::from_secs(10),
        engine.pending_commits().settled_above(0),
    )
    .await
    .expect("the group closes a bound by itself");
    assert_eq!(engine.settled_view(), Some(engine.closure_frontier()));
    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn single_node_bootstrap_becomes_leader() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine).await.expect("bootstrap");

    // Single-node cluster should become leader almost immediately
    // Give it a moment for the election
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;

    assert!(node.is_leader().await, "single node should be leader");
    assert_eq!(node.node_id(), 1);

    node.shutdown().await.expect("shutdown");
}

/// The snapshot trigger counts as work holding the engine for as long as its
/// task lives, so a shutdown that waits for that work to end finds the
/// engine let go: the work is busy while the task runs and idle once the
/// task is gone.
#[tokio::test(flavor = "multi_thread")]
async fn the_snapshot_trigger_is_work_until_its_task_ends() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");
    let work = crate::storage::EngineWork::default();
    let (_applied, applied_rx) = tokio::sync::watch::channel(0u64);
    let task = spawn_snapshot_trigger(
        Arc::clone(node.raft()),
        Arc::clone(&engine),
        node.oplog.clone(),
        &node.compaction,
        &work,
        SnapshotTriggerConfig::default(),
        applied_rx,
    );

    assert!(
        !work.wait_idle(std::time::Duration::from_millis(50)).await,
        "the running trigger holds the engine as work"
    );
    task.abort();
    assert!(task.await.is_err_and(|e| e.is_cancelled()));
    assert!(
        work.wait_idle(std::time::Duration::from_secs(10)).await,
        "the trigger's work ends with its task"
    );

    node.shutdown().await.expect("shutdown");
}

/// A leader that is its own quorum never loses it: a write waiting on it
/// longer than the lease is not answered as if the leadership were lost,
/// though no other member ever acknowledges anything.
#[tokio::test(flavor = "multi_thread")]
async fn a_single_voter_leader_keeps_its_authority_past_the_lease() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine).await.expect("bootstrap");
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    let term = crate::authority::leading_term(node.raft()).expect("the single node leads");
    let lease = std::time::Duration::from_millis(node.raft().config().election_timeout_max);

    let lost = tokio::time::timeout(lease * 3, crate::authority::lost(node.raft(), term)).await;
    assert!(
        lost.is_err(),
        "a self-quorum leader lost its authority: {lost:?}"
    );

    node.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread")]
async fn single_node_propose_and_read() {
    let (_dir, engine) = test_engine();
    let engine_clone = Arc::clone(&engine);
    let node = RaftNode::single_node(engine).await.expect("bootstrap");

    // Wait for leadership
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;

    let pipeline = node.pipeline();
    let id_gen = ProposalIdGenerator::new();

    let proposal = RaftProposal {
        id: id_gen.next(),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: b"node:1:42".to_vec(),
            value: b"hello-raft".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(100),
        start_ts: Timestamp::from_raw(99),
        bypass_rate_limiter: false,
    };

    // Propose through Raft pipeline
    pipeline.propose_and_wait(&proposal).expect("propose");

    // Verify data was applied to storage (plain keys, no versioned encoding)
    let result = engine_clone
        .get(Partition::Node, b"node:1:42")
        .expect("read");
    assert_eq!(result.as_deref(), Some(b"hello-raft".as_slice()));

    node.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread")]
async fn applied_watermark_advances() {
    let (_dir, engine) = test_engine();
    let mut node = RaftNode::single_node(engine).await.expect("bootstrap");

    // Wait for leadership
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;

    // Initial watermark may be >0 due to membership entry
    let initial = node.applied_index();

    let pipeline = node.pipeline();
    let id_gen = ProposalIdGenerator::new();

    // Submit a proposal
    let proposal = RaftProposal {
        id: id_gen.next(),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: b"node:1:1".to_vec(),
            value: b"data".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(100),
        start_ts: Timestamp::from_raw(99),
        bypass_rate_limiter: false,
    };
    pipeline.propose_and_wait(&proposal).expect("propose");

    // Watermark should have advanced
    let after = node.applied_index();
    assert!(
        after > initial,
        "watermark should advance: initial={initial}, after={after}"
    );

    // wait_for_applied should return immediately for already-applied index
    let result = node
        .wait_for_applied(after, std::time::Duration::from_secs(5))
        .await
        .expect("should not timeout for already-applied index");
    assert_eq!(result, after);

    node.shutdown().await.expect("shutdown");
}

#[tokio::test(flavor = "multi_thread")]
async fn multiple_proposals_sequential() {
    let (_dir, engine) = test_engine();
    let engine_clone = Arc::clone(&engine);
    let node = RaftNode::single_node(engine).await.expect("bootstrap");

    tokio::time::sleep(std::time::Duration::from_millis(500)).await;

    let pipeline = node.pipeline();
    let id_gen = ProposalIdGenerator::new();

    // Submit 5 proposals
    for i in 1..=5u64 {
        let proposal = RaftProposal {
            id: id_gen.next(),
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: format!("node:1:{i}").into_bytes(),
                value: format!("value-{i}").into_bytes(),
            }],
            commit_ts: Timestamp::from_raw(100 + i),
            start_ts: Timestamp::from_raw(99 + i),
            bypass_rate_limiter: false,
        };
        pipeline.propose_and_wait(&proposal).expect("propose");
    }

    // Verify all 5 writes (plain keys, direct engine reads)
    for i in 1..=5u64 {
        let result = engine_clone
            .get(Partition::Node, format!("node:1:{i}").as_bytes())
            .expect("read");
        assert_eq!(
            result.as_deref(),
            Some(format!("value-{i}").as_bytes()),
            "mismatch at i={i}"
        );
    }

    node.shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn graceful_shutdown() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine).await.expect("bootstrap");

    tokio::time::sleep(std::time::Duration::from_millis(300)).await;

    // Shutdown should succeed cleanly
    node.shutdown().await.expect("shutdown");
}

/// A membership is taken as a replacement's starting point, or as its
/// result, only when the same metrics show it committed. Metrics holding a
/// uniform configuration with 4 voting and 3 gone, installed at index 7
/// while this node has committed only up to 6, look like a replacement of 3
/// by 4 already done; that membership can still be lost with its leader,
/// so it gives no view until index 7 is committed.
#[test]
fn an_uncommitted_membership_gives_no_view() {
    let at = |index| {
        openraft::LogId::new(
            crate::storage::CommittedLeaderId {
                term: 2,
                node_id: 1,
            },
            index,
        )
    };
    let member = |id: u64| MemberNode::new(format!("http://node-{id}"), None);
    let membership = openraft::Membership::new(
        vec![std::collections::BTreeSet::from([1, 2, 4])],
        std::collections::BTreeMap::from([(1, member(1)), (2, member(2)), (4, member(4))]),
    )
    .expect("a uniform configuration");
    let mut metrics = openraft::RaftMetrics::<TypeConfig>::new_initial(1);
    metrics.membership_config = Arc::new(openraft::StoredMembership::new(Some(at(7)), membership));
    metrics.local_committed = Some(at(6));
    assert!(
        MembershipView::committed(&metrics).is_none(),
        "a membership above the committed index gives no view"
    );

    metrics.local_committed = Some(at(7));
    let view = MembershipView::committed(&metrics).expect("the committed membership");
    assert_eq!(view.target, std::collections::BTreeSet::from([1, 2, 4]));
    assert!(!view.joint);
    assert!(!view.nodes.contains_key(&3));
    assert_eq!(view.log_id, Some(at(7)));
}
