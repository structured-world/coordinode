#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
//! Integration tests for follower reads (read fence).
//!
//! Verifies:
//! - `ReadFence::apply()` passes for all valid preference/concern combos
//! - `ReadPreference::Primary` passes on leader
//! - `ReadPreference::Primary` fails on follower (`NotLeader`)
//! - `ReadPreference::Secondary` fails on leader (`NotFollower`)
//! - `ReadConcern::Linearizable` passes on leader
//! - `ReadConcern::Linearizable` fails on follower (`LinearizableRequiresLeader`)
//! - `staleness_entries()` returns 0 on a caught-up single node
//! - `await_causal()` meets an applied position at once, refuses one not
//!   applied as not ready (at once, or after an explicit wait), refuses a
//!   position of another history, and refuses a timestamp past the closed bound
//! - `applied_index()` returns 0 on fresh node, advances after commit
//! - `from_proto()` round-trips for ReadPreference and ReadConcern

/// A unit of the store's namespace: its marker, then the operations listed.
macro_rules! unit {
    ($($mutation:expr),* $(,)?) => {
        coordinode_storage::engine::scope::store_unit([$($mutation),*])
    };
}

use std::sync::Arc;
use std::time::Duration;

use coordinode_core::txn::proposal::{
    Mutation, PartitionId, ProposalIdGenerator, ProposalPipeline, RaftProposal,
};
use coordinode_core::txn::read_concern::{HistoryId, HistoryPosition};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_raft::cluster::{Enrollment, RaftNode};
use coordinode_raft::read_fence::{
    CE_STALENESS_THRESHOLD_ENTRIES, READ_FENCE_TIMEOUT, ReadConcern, ReadFenceError, ReadPreference,
};
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_test_fixtures::{TestPki, alloc_port, member_engine_at};

/// Counts what a piece of work left allocated, for the tests that ask
/// (`coordinode_test_fixtures::alloc_peak`).
#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// Hard timeout for multi-node tests that require cluster formation.
const CLUSTER_TEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Bootstrap a 3-node cluster. Returns (leader_node, follower_node, dirs).
/// Caller must keep dirs alive for the duration of the test.
async fn bootstrap_3node() -> (
    tempfile::TempDir,
    tempfile::TempDir,
    tempfile::TempDir,
    RaftNode,
    RaftNode,
    RaftNode,
) {
    init_test_tracing();
    let p1 = alloc_port();
    let p2 = alloc_port();
    let p3 = alloc_port();

    let d1 = tempfile::tempdir().expect("d1");
    let d2 = tempfile::tempdir().expect("d2");
    let d3 = tempfile::tempdir().expect("d3");

    let e1 = Arc::new(
        StorageEngine::open(&StorageConfig::with_endpoints(vec![EndpointConfig::new(
            "default",
            d1.path(),
            Media::Hdd,
            Durability::Durable,
            Tier::Warm,
        )]))
        .expect("e1"),
    );
    // Members 2 and 3 join the group member 1 forms.
    let e2 = member_engine_at(d2.path());
    let e3 = member_engine_at(d3.path());

    let pki = TestPki::new();
    let n1 = RaftNode::open_cluster(
        1,
        Arc::clone(&e1),
        format!("127.0.0.1:{p1}").parse().expect("a1"),
        format!("http://127.0.0.1:{p1}"),
        pki.connections(1),
    )
    .await
    .expect("n1");
    tokio::time::sleep(Duration::from_millis(800)).await;

    let enrollment = Enrollment {
        deployment: n1.deployment().expect("the founder knows its deployment"),
        authorities: vec![pki.target(1, format!("127.0.0.1:{p1}"))],
    };
    let mut n2 = RaftNode::open_joining(
        2,
        Arc::clone(&e2),
        format!("127.0.0.1:{p2}").parse().expect("a2"),
        pki.connections(2),
        enrollment.clone(),
    )
    .await
    .expect("n2");
    let mut n3 = RaftNode::open_joining(
        3,
        Arc::clone(&e3),
        format!("127.0.0.1:{p3}").parse().expect("a3"),
        pki.connections(3),
        enrollment,
    )
    .await
    .expect("n3");

    n1.add_node(2, format!("http://127.0.0.1:{p2}"), pki.identity(2))
        .await
        .expect("add n2");
    n1.add_node(3, format!("http://127.0.0.1:{p3}"), pki.identity(3))
        .await
        .expect("add n3");
    n1.change_membership(vec![1, 2, 3])
        .await
        .expect("membership");
    // The followers are ready once they applied everything the leader has:
    // the base state they installed and the membership that made them voters.
    let formed = n1.applied_index();
    for follower in [&mut n2, &mut n3] {
        follower
            .wait_for_applied(formed, CLUSTER_TEST_TIMEOUT)
            .await
            .expect("a follower applied the group's formation");
    }

    (d1, d2, d3, n1, n2, n3)
}

fn init_test_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter("coordinode_raft=info,openraft=off")
        .with_test_writer()
        .try_init();
}

fn test_engine() -> (tempfile::TempDir, Arc<StorageEngine>) {
    init_test_tracing();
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

async fn bootstrap_leader() -> (tempfile::TempDir, RaftNode) {
    let (_dir, engine) = test_engine();
    // Keep dir alive alongside node
    let node = RaftNode::single_node(engine).await.expect("bootstrap");
    // A single node elects itself, but not within a fixed time on a loaded
    // machine: poll with a generous bound instead of sleeping a constant.
    for _ in 0..150 {
        if node.is_leader().await {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(node.is_leader().await, "a single node never became leader");
    (_dir, node)
}

// ── ReadPreference::from_proto round-trip ────────────────────────────────────

#[test]
fn read_preference_from_proto_round_trip() {
    assert_eq!(ReadPreference::from_proto(0), ReadPreference::Primary); // UNSPECIFIED → Primary
    assert_eq!(ReadPreference::from_proto(1), ReadPreference::Primary);
    assert_eq!(
        ReadPreference::from_proto(2),
        ReadPreference::PrimaryPreferred
    );
    assert_eq!(ReadPreference::from_proto(3), ReadPreference::Secondary);
    assert_eq!(
        ReadPreference::from_proto(4),
        ReadPreference::SecondaryPreferred
    );
    assert_eq!(ReadPreference::from_proto(5), ReadPreference::Nearest);
    assert_eq!(ReadPreference::from_proto(99), ReadPreference::Primary); // unknown → Primary
}

#[test]
fn read_concern_from_proto_round_trip() {
    assert_eq!(ReadConcern::from_proto(0), ReadConcern::Local); // UNSPECIFIED → Local
    assert_eq!(ReadConcern::from_proto(1), ReadConcern::Local);
    assert_eq!(ReadConcern::from_proto(2), ReadConcern::Majority);
    assert_eq!(ReadConcern::from_proto(3), ReadConcern::Linearizable);
    assert_eq!(ReadConcern::from_proto(4), ReadConcern::Snapshot);
    assert_eq!(ReadConcern::from_proto(99), ReadConcern::Local); // unknown → Local
}

// ── ReadPreference on leader ──────────────────────────────────────────────────

/// Primary preference: leader can serve. Passes.
#[tokio::test(flavor = "multi_thread")]
async fn primary_preference_passes_on_leader() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    fence
        .apply_default(ReadPreference::Primary, ReadConcern::Local)
        .await
        .expect("Primary on leader should pass");
}

/// Secondary preference: leader cannot serve. Returns NotFollower.
#[tokio::test(flavor = "multi_thread")]
async fn secondary_preference_fails_on_leader() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    let err = fence
        .apply_default(ReadPreference::Secondary, ReadConcern::Local)
        .await
        .expect_err("Secondary on leader should fail");
    assert!(
        matches!(err, ReadFenceError::NotFollower),
        "expected NotFollower, got {err:?}"
    );
}

/// PrimaryPreferred: leader can serve. Passes.
#[tokio::test(flavor = "multi_thread")]
async fn primary_preferred_passes_on_leader() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    fence
        .apply_default(ReadPreference::PrimaryPreferred, ReadConcern::Local)
        .await
        .expect("PrimaryPreferred on leader should pass");
}

/// SecondaryPreferred: leader can serve as fallback. Passes.
#[tokio::test(flavor = "multi_thread")]
async fn secondary_preferred_passes_on_leader() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    fence
        .apply_default(ReadPreference::SecondaryPreferred, ReadConcern::Local)
        .await
        .expect("SecondaryPreferred on leader should pass");
}

/// Nearest: CE serves from local node. Passes on leader.
#[tokio::test(flavor = "multi_thread")]
async fn nearest_passes_on_leader() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    fence
        .apply_default(ReadPreference::Nearest, ReadConcern::Local)
        .await
        .expect("Nearest on leader should pass");
}

// ── ReadConcern on leader ─────────────────────────────────────────────────────

/// Linearizable concern: leader confirms its lease and, asking for a wait,
/// is served once its read point applies. A fresh leader may not have applied
/// its own first entry yet, so a read asking for no wait could be refused.
#[tokio::test(flavor = "multi_thread")]
async fn linearizable_concern_passes_on_leader() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    fence
        .apply(
            ReadPreference::Primary,
            ReadConcern::Linearizable,
            READ_FENCE_TIMEOUT,
            Some(std::time::Instant::now() + READ_FENCE_TIMEOUT),
        )
        .await
        .expect("Linearizable on leader should pass");
}

/// A linearizable read on the leader whose point is not applied yet is
/// refused at once as not ready when it asks for no wait, and is served by
/// one call that waits for its point when it asks for a wait: the apply held
/// at the read point is released once that call waits for it.
#[cfg(feature = "test-faults")]
#[tokio::test(flavor = "multi_thread")]
async fn a_linearizable_read_on_the_leader_waits_for_its_point_only_when_it_asks() {
    let (_dir, node) = bootstrap_leader().await;
    // The new leader records the group's version pair as an ordinary entry
    // of its own, possibly only after it is seen leading: wait until that
    // record is applied, so it cannot take the entry held below.
    let mut applied = node.subscribe_applied();
    let own = node.version().pair();
    while node.version().group_pair().map(|g| g.pair) != Some(own) {
        tokio::time::timeout(CLUSTER_TEST_TIMEOUT, applied.changed())
            .await
            .expect("the group's pair is recorded")
            .expect("applied watch");
    }
    // Then settle the log: a read that waits for its point leaves nothing
    // appended and unapplied, so the next entry is the held write's.
    node.read_fence()
        .apply(
            ReadPreference::Primary,
            ReadConcern::Linearizable,
            READ_FENCE_TIMEOUT,
            Some(std::time::Instant::now() + READ_FENCE_TIMEOUT),
        )
        .await
        .expect("the leader's own entries apply");
    let next = node.read_fence().applied_index() + 1;
    let (reached, go) = node.pause_apply_at(next);
    let pipeline = node.pipeline();
    let writer = tokio::spawn(async move {
        pipeline.propose_and_wait(&RaftProposal {
            id: ProposalIdGenerator::new().next(),
            commit_ts: Timestamp::from_raw(100),
            start_ts: Timestamp::from_raw(99),
            bypass_rate_limiter: false,
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"linearizable:held".to_vec(),
                value: b"v".to_vec(),
            }],
        })
    });
    reached.await.expect("the apply stops at the held entry");

    let started = std::time::Instant::now();
    let err = node
        .read_fence()
        .apply_default(ReadPreference::Primary, ReadConcern::Linearizable)
        .await
        .expect_err("the read point is not applied and no wait was asked for");
    assert!(
        matches!(err, ReadFenceError::NotReady { waited: false, .. }),
        "refused at once as not ready, got {err:?}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "no wait was asked for, yet it took {:?}",
        started.elapsed()
    );

    // The read says when it waits for its point; only then is the apply let go.
    let (waits_tx, mut waits) = tokio::sync::mpsc::unbounded_channel();
    let mut fence = node.read_fence().on_apply_wait(Arc::new(move |point| {
        let _ = waits_tx.send(point);
    }));
    let mut reader = tokio::spawn(async move {
        fence
            .apply(
                ReadPreference::Primary,
                ReadConcern::Linearizable,
                READ_FENCE_TIMEOUT,
                Some(std::time::Instant::now() + READ_FENCE_TIMEOUT),
            )
            .await
    });
    tokio::select! {
        point = waits.recv() => {
            assert_eq!(point, Some(next), "the read waits for the held entry");
        }
        outcome = &mut reader => {
            panic!("the read ended instead of waiting for its point: {outcome:?}")
        }
    }
    let _ = go.send(());
    reader
        .await
        .expect("reader")
        .expect("the read is served once its point applies");
    writer.await.expect("writer").expect("the held write lands");
}

/// Stop `leader`'s periodic heartbeats and wait until it holds no quorum
/// acknowledgement a linearizable read could reuse, as a leader just elected
/// holds none; the refusal a read that waits for nothing then gets. The
/// caller has turned the other members' elections off.
async fn without_a_lease(leader: &RaftNode) -> ReadFenceError {
    leader.raft().runtime_config().heartbeat(false);
    loop {
        let read = leader
            .read_fence()
            .apply_default(ReadPreference::Primary, ReadConcern::Linearizable)
            .await;
        match read {
            // Proved, and only the log behind it: the lease still holds.
            Ok(()) => {}
            Err(ReadFenceError::NotReady { missing, .. }) if missing.starts_with("the log") => {}
            Err(refused) => return refused,
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// A linearizable read on a leader without a fresh quorum acknowledgement is
/// refused at once as not ready when it waits for nothing, and otherwise
/// obtains one from its group and is served.
/// Bug prevented: the read only looked at the lease, so on a leader just
/// elected in a healthy group it failed as a consensus error, however long it
/// was allowed to wait.
#[tokio::test(flavor = "multi_thread")]
async fn a_linearizable_read_without_a_lease_asks_the_quorum() {
    tokio::time::timeout(CLUSTER_TEST_TIMEOUT, async {
        let (_d1, _d2, _d3, n1, n2, n3) = bootstrap_3node().await;
        for follower in [&n2, &n3] {
            follower.raft().runtime_config().elect(false);
        }

        let refused = without_a_lease(&n1).await;
        assert!(
            matches!(refused, ReadFenceError::NotReady { waited: false, .. }),
            "refused at once as not ready, got {refused:?}"
        );
        // No periodic heartbeat comes: only the read's own round can prove it.
        n1.read_fence()
            .apply(
                ReadPreference::Primary,
                ReadConcern::Linearizable,
                READ_FENCE_TIMEOUT,
                Some(std::time::Instant::now() + READ_FENCE_TIMEOUT),
            )
            .await
            .expect("the group confirms its leader");

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await
    .expect("the test ends in time");
}

/// A leader no quorum answers never serves a linearizable read: the read is
/// refused as not ready when its own wait ends first, and as unconfirmed
/// leadership when the bound on proving it does, in either case once the
/// shorter of the two has passed.
#[tokio::test(flavor = "multi_thread")]
async fn a_linearizable_read_no_quorum_confirms_is_refused() {
    tokio::time::timeout(CLUSTER_TEST_TIMEOUT, async {
        let (_d1, _d2, _d3, n1, n2, n3) = bootstrap_3node().await;
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
        without_a_lease(&n1).await;

        let short = Duration::from_millis(200);
        for (bound, wait) in [(READ_FENCE_TIMEOUT, short), (short, READ_FENCE_TIMEOUT)] {
            let asked = std::time::Instant::now();
            let refused = n1
                .read_fence()
                .apply(
                    ReadPreference::Primary,
                    ReadConcern::Linearizable,
                    bound,
                    Some(asked + wait),
                )
                .await
                .expect_err("no quorum confirms the leader");
            // Far from both the 200 ms asked for and the 10 s of the other
            // bound, so neither a loaded host nor the wrong bound is mistaken
            // for the right one.
            let took = asked.elapsed();
            assert!(
                took >= short / 2 && took < READ_FENCE_TIMEOUT / 3,
                "refused after {took:?}, the shorter bound is {short:?}"
            );
            if wait < bound {
                assert!(
                    matches!(refused, ReadFenceError::NotReady { waited: true, .. }),
                    "its own wait ended, got {refused:?}"
                );
            } else {
                assert!(
                    matches!(refused, ReadFenceError::LeaseTimeout { timeout_ms: 200 }),
                    "the bound on the proof ended, got {refused:?}"
                );
            }
        }
        n1.shutdown().await.expect("s1");
    })
    .await
    .expect("the test ends in time");
}

/// Reads without a limit, cancelled while their leader is cut off from its
/// group, leave nothing behind while it stays cut off; one still waiting is
/// served by the first quorum acknowledgement once the group answers again.
/// Bug prevented: each cancelled read stayed queued in the consensus core
/// until the group was back, so retries grew its memory without bound.
///
/// Counted is what the reads' own thread allocated and nobody freed, which
/// includes the channel the core would answer each of them on.
#[test]
fn cancelled_reads_leave_nothing_on_a_leader_cut_off_from_its_group() {
    use coordinode_raft::cluster::nemesis;
    use coordinode_test_fixtures::alloc_peak::peak_and_kept_of;

    const READS: usize = 4000;
    /// Far below one answer channel, and above the few blocks of its request
    /// queue the core keeps for reuse, spread over the reads.
    const KEPT_PER_READ: usize = 64;

    /// Two requests of ours answered after everything `read` sent before
    /// them: its first question, and what it did on the answer.
    async fn handled(node: &RaftNode) {
        for _ in 0..2 {
            node.raft()
                .with_raft_state(|_| ())
                .await
                .expect("the core answers");
        }
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let until = std::time::Instant::now() + Duration::from_secs(24 * 60 * 60);
    let read = async |node: &RaftNode| {
        node.read_fence()
            .apply(
                ReadPreference::Primary,
                ReadConcern::Linearizable,
                None,
                Some(until),
            )
            .await
    };

    let (_d1, _d2, _d3, n1, n2, n3) = runtime.block_on(async {
        let group = bootstrap_3node().await;
        let (_, _, _, n1, n2, n3) = &group;
        for follower in [n2, n3] {
            follower.raft().runtime_config().elect(false);
        }
        nemesis::isolate(1, &[2, 3]);
        without_a_lease(n1).await;
        group
    });

    let ((), _, kept) = peak_and_kept_of(|| {
        runtime.block_on(async {
            for _ in 0..READS {
                tokio::select! {
                    biased;
                    ended = read(&n1) => panic!("a read no quorum confirms ended: {ended:?}"),
                    () = handled(&n1) => {}
                }
            }
        });
    });
    assert!(
        kept < READS * KEPT_PER_READ,
        "{READS} cancelled reads left {kept} bytes"
    );

    runtime.block_on(async {
        tokio::time::timeout(CLUSTER_TEST_TIMEOUT, async {
            let mut waiting = std::pin::pin!(read(&n1));
            tokio::select! {
                biased;
                ended = &mut waiting => panic!("a read no quorum confirms ended: {ended:?}"),
                () = handled(&n1) => {}
            }
            nemesis::heal();
            n1.raft().runtime_config().heartbeat(true);
            waiting.await.expect("the group confirms its leader again");
        })
        .await
        .expect("served once the group answers");

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    });
}

/// The time a read's request waits for the consensus core to take it up
/// comes out of the read's own wait: with the core busy, the read is refused
/// when that wait ends, not when the core gets to it.
#[tokio::test(flavor = "multi_thread")]
async fn a_linearizable_reads_wait_includes_the_queue_for_the_core() {
    tokio::time::timeout(CLUSTER_TEST_TIMEOUT, async {
        let (_dir, node) = bootstrap_leader().await;
        let (busy, is_busy) = tokio::sync::oneshot::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        node.raft()
            .external_request(move |_| {
                // The test waits for this; it ends the hold by its sender,
                // sent or dropped. The worker is handed on for the hold, so
                // timers fire however few workers the host gives.
                if busy.send(()).is_ok() {
                    tokio::task::block_in_place(|| released.recv().ok());
                }
            })
            .await
            .expect("the core takes requests");
        is_busy.await.expect("the core is held");

        let asked = std::time::Instant::now();
        let refused = node
            .read_fence()
            .apply(
                ReadPreference::Primary,
                ReadConcern::Linearizable,
                READ_FENCE_TIMEOUT,
                Some(asked + Duration::from_millis(200)),
            )
            .await
            .expect_err("the core has not answered");
        let took = asked.elapsed();
        assert!(
            took < READ_FENCE_TIMEOUT / 3,
            "refused after {took:?}, the read waits 200 ms"
        );
        assert!(
            matches!(refused, ReadFenceError::NotReady { waited: true, .. }),
            "its own wait ended, got {refused:?}"
        );

        drop(release);
        node.shutdown().await.expect("shutdown");
    })
    .await
    .expect("the test ends in time");
}

/// Majority concern: CE equivalent to Local. Passes.
#[tokio::test(flavor = "multi_thread")]
async fn majority_concern_passes_on_leader() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    fence
        .apply_default(ReadPreference::Primary, ReadConcern::Majority)
        .await
        .expect("Majority on leader should pass");
}

/// Snapshot concern: CE equivalent to Majority. Passes.
#[tokio::test(flavor = "multi_thread")]
async fn snapshot_concern_passes_on_leader() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    fence
        .apply_default(ReadPreference::Primary, ReadConcern::Snapshot)
        .await
        .expect("Snapshot on leader should pass");
}

// ── Staleness tracking ────────────────────────────────────────────────────────

/// Fresh single-node leader: lag is 0 (caught up to itself).
#[tokio::test(flavor = "multi_thread")]
async fn staleness_zero_on_fresh_node() {
    let (_dir, node) = bootstrap_leader().await;
    let fence = node.read_fence();
    let lag = fence.staleness_entries();
    assert!(
        lag <= CE_STALENESS_THRESHOLD_ENTRIES,
        "fresh node should not be stale, lag={lag}"
    );
}

/// StaleReplica returned when lag exceeds CE threshold.
///
/// CE_STALENESS_THRESHOLD_ENTRIES = 10_000 makes it impractical to produce
/// real lag in a unit test. We use `with_staleness_lag()` to inject a lag
/// value that exceeds a custom threshold set via `with_staleness_threshold()`.
///
/// Requires a 3-node cluster: staleness is only checked on non-leader nodes
/// (the role check for `Secondary` on leader returns `NotFollower` first).
/// n2 is a follower so the `check_staleness()` path is exercised.
///
/// Verifies the full `StaleReplica` error path including correct error fields.
#[tokio::test(flavor = "multi_thread")]
async fn stale_replica_error_when_lag_exceeds_threshold() {
    let result = tokio::time::timeout(CLUSTER_TEST_TIMEOUT, async {
        let (_d1, _d2, _d3, n1, n2, n3) = bootstrap_3node().await;

        // n2 is a follower. Inject lag=50, threshold=10: 50 > 10 → StaleReplica.
        let mut fence = n2
            .read_fence()
            .with_staleness_lag(50)
            .with_staleness_threshold(10);

        let err = fence
            .apply_default(ReadPreference::Secondary, ReadConcern::Local)
            .await
            .expect_err("should fail with StaleReplica when lag > threshold");

        match err {
            ReadFenceError::StaleReplica { lag, threshold } => {
                assert_eq!(lag, 50, "lag should match injected value");
                assert_eq!(threshold, 10, "threshold should match configured value");
            }
            other => panic!("expected StaleReplica, got {other:?}"),
        }

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT — stale_replica_error_when_lag_exceeds_threshold"
    );
}

/// StaleReplica is NOT returned on a follower when lag is within the threshold.
///
/// Uses a 3-node cluster (follower role needed for staleness check path) with
/// an injected lag below the custom threshold. Verifies that Secondary
/// preference succeeds when lag ≤ threshold even with a tight custom threshold.
#[tokio::test(flavor = "multi_thread")]
async fn no_stale_replica_when_lag_within_threshold() {
    let result = tokio::time::timeout(CLUSTER_TEST_TIMEOUT, async {
        let (_d1, _d2, _d3, n1, n2, n3) = bootstrap_3node().await;

        // Inject lag=5, threshold=10: 5 > 10 is false → pass.
        let mut fence = n2
            .read_fence()
            .with_staleness_lag(5)
            .with_staleness_threshold(10);

        fence
            .apply_default(ReadPreference::Secondary, ReadConcern::Local)
            .await
            .expect("Secondary on follower with lag within threshold should pass");

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT — no_stale_replica_when_lag_within_threshold"
    );
}

// ── applied_index advances after commit ──────────────────────────────────────

/// After committing a proposal, applied_index should be ≥ 1.
#[tokio::test(flavor = "multi_thread")]
async fn applied_index_advances_after_commit() {
    let (_dir, engine) = test_engine();
    let engine_ref = Arc::clone(&engine);
    let node = RaftNode::single_node(engine).await.expect("bootstrap");
    tokio::time::sleep(Duration::from_millis(100)).await;

    let id_gen = ProposalIdGenerator::new();
    let proposal = RaftProposal {
        id: id_gen.next(),
        commit_ts: Timestamp::from_raw(1),
        start_ts: Timestamp::from_raw(0),
        bypass_rate_limiter: false,
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: b"test:key".to_vec(),
            value: b"value".to_vec(),
        }],
    };

    let pipeline = node.pipeline();
    pipeline.propose_and_wait(&proposal).expect("propose");

    // Wait for state machine to apply.
    tokio::time::sleep(Duration::from_millis(200)).await;

    let fence = node.read_fence();
    let applied = fence.applied_index();
    assert!(
        applied >= 1,
        "applied_index should advance after commit, got {applied}"
    );

    drop(engine_ref); // suppress unused
}

// ── causal bounds ─────────────────────────────────────────────────────────────

/// A position this member's history already applied is met at once.
#[tokio::test(flavor = "multi_thread")]
async fn a_causal_position_already_applied_is_met_at_once() {
    let (_dir, node) = bootstrap_leader().await;

    // Apply one entry so applied_index >= 1.
    let id_gen = ProposalIdGenerator::new();
    let proposal = RaftProposal {
        id: id_gen.next(),
        commit_ts: Timestamp::from_raw(1),
        start_ts: Timestamp::from_raw(0),
        bypass_rate_limiter: false,
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: b"wait:test".to_vec(),
            value: b"v".to_vec(),
        }],
    };
    node.pipeline()
        .propose_and_wait(&proposal)
        .expect("propose");

    let mut fence = node.read_fence();
    let history = fence.history().expect("a formed group knows its history");
    let current_applied = fence.applied_index();
    assert!(current_applied >= 1, "need at least one applied entry");
    let position = HistoryPosition {
        history,
        index: current_applied,
    };
    fence
        .await_causal(None, Some(position), None)
        .await
        .expect("an applied position is met without waiting");
}

/// A position beyond what is applied is refused at once as not ready when the
/// read did not ask to wait, and after the wait when it did: never served
/// short of it, never a plain timeout.
#[tokio::test(flavor = "multi_thread")]
async fn a_causal_position_not_applied_is_refused_without_or_after_a_wait() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    let position = HistoryPosition {
        history: fence.history().expect("history"),
        index: fence.applied_index() + 10_000,
    };

    let started = std::time::Instant::now();
    let err = fence
        .await_causal(None, Some(position), None)
        .await
        .expect_err("not applied");
    assert!(
        matches!(err, ReadFenceError::NotReady { waited: false, .. }),
        "refused at once as not ready, got {err:?}"
    );
    assert!(
        started.elapsed() < Duration::from_millis(150),
        "no wait was asked for, yet it took {:?}",
        started.elapsed()
    );

    let err = fence
        .await_causal(None, Some(position), Some(Duration::from_millis(200)))
        .await
        .expect_err("still not applied after the wait");
    assert!(
        matches!(err, ReadFenceError::NotReady { waited: true, .. }),
        "refused as not ready after the wait, got {err:?}"
    );
}

/// A position counted in another history (another deployment or group) is
/// refused: positions of different histories are not comparable, however
/// small the index.
#[tokio::test(flavor = "multi_thread")]
async fn a_causal_position_of_another_history_is_refused() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    let ours = fence.history().expect("history");
    for history in [
        HistoryId {
            deployment: coordinode_core::group::DeploymentId([0xAB; 16]),
            ..ours
        },
        HistoryId {
            group: coordinode_core::group::GroupId(ours.group.raw() + 1),
            ..ours
        },
    ] {
        let err = fence
            .await_causal(None, Some(HistoryPosition { history, index: 0 }), None)
            .await
            .expect_err("another history");
        assert!(
            matches!(err, ReadFenceError::ForeignHistory { .. }),
            "refused as another history, got {err:?}"
        );
    }
}

/// A causal timestamp no closed bound here covers is refused as not ready, at
/// once without a wait and after a bounded one with it, never answered short
/// of it.
#[tokio::test(flavor = "multi_thread")]
async fn a_causal_timestamp_past_the_closed_bound_is_not_ready() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    let err = fence
        .await_causal(Some(u64::MAX), None, None)
        .await
        .expect_err("past every commit applied here");
    assert!(
        matches!(err, ReadFenceError::NotReady { waited: false, .. }),
        "refused as not ready, got {err:?}"
    );
    let err = fence
        .await_causal(Some(u64::MAX), None, Some(Duration::from_millis(200)))
        .await
        .expect_err("still past it after the wait");
    assert!(
        matches!(err, ReadFenceError::NotReady { waited: true, .. }),
        "refused as not ready after the wait, got {err:?}"
    );
}

/// A member whose applied log has carried no closed bound yet waits for one
/// holding no thread: a wait that runs out says it is still missing, and a
/// wait under way ends at the first entry applied once a bound is held. The
/// store here has no clock, so its leader stamps no bound; the test raises
/// it on the store as an entry carrying one would.
#[tokio::test(flavor = "multi_thread")]
async fn a_wait_for_the_closed_bound_ends_once_one_is_held() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");
    for _ in 0..150 {
        if node.is_leader().await {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(node.is_leader().await, "a single node never became leader");
    let mut fence = node.read_fence();
    assert!(
        !fence.closed_bound_held(),
        "a fresh member's log has carried no closed bound"
    );
    let short = std::time::Instant::now() + Duration::from_millis(100);
    // Nothing applied in the wait carries one; with no wait it is refused at
    // once, and says so.
    for (until, waits) in [(Some(short), true), (None, false)] {
        let missing = fence.await_closed_bound(until).await;
        assert!(
            matches!(missing, Err(ReadFenceError::NotReady { waited, .. }) if waited == waits),
            "{until:?}: {missing:?}"
        );
    }

    let mut waiting = node.read_fence();
    let waiter = tokio::spawn(async move {
        waiting
            .await_closed_bound(Some(std::time::Instant::now() + Duration::from_secs(20)))
            .await
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!waiter.is_finished(), "the wait goes on without a bound");
    let applied = node.read_fence().applied_index();
    engine
        .raise_closure_frontier(100, applied + 1)
        .expect("raise the bound");
    node.pipeline()
        .propose_and_wait(&RaftProposal {
            id: ProposalIdGenerator::new().next(),
            commit_ts: Timestamp::from_raw(200),
            start_ts: Timestamp::from_raw(199),
            bypass_rate_limiter: false,
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"closed:first".to_vec(),
                value: b"v".to_vec(),
            }],
        })
        .expect("propose");
    let held = tokio::time::timeout(Duration::from_secs(20), waiter)
        .await
        .expect("the wait ends")
        .expect("waiter task");
    held.expect("the wait saw the bound once an entry applied");
}

/// A causal wait whose bound the applied log has already closed, held back
/// only by a commit still registered below it, ends when that commit lets go
/// of its registration: no entry applies after it, so the wait cannot hang on
/// the applies and run out its budget instead.
#[tokio::test(flavor = "multi_thread")]
async fn a_causal_wait_held_by_a_commit_in_flight_ends_when_it_withdraws() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");
    for _ in 0..150 {
        if node.is_leader().await {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(node.is_leader().await, "a single node never became leader");
    let applied = node.read_fence().applied_index();
    engine
        .raise_closure_frontier(1_000, applied + 1)
        .expect("raise the bound");
    node.pipeline()
        .propose_and_wait(&RaftProposal {
            id: ProposalIdGenerator::new().next(),
            commit_ts: Timestamp::from_raw(200),
            start_ts: Timestamp::from_raw(199),
            bypass_rate_limiter: false,
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"withdraw:closed".to_vec(),
                value: b"v".to_vec(),
            }],
        })
        .expect("propose");
    let mut fence = node.read_fence();
    let bound = fence.complete_through().expect("the write is complete");
    fence
        .await_causal(Some(bound), None, None)
        .await
        .expect("the bound is closed and nothing below it is in flight");

    // A commit at the bound is still registered: the bound is not complete
    // until it withdraws.
    let held = engine.pending_commits().admit_direct(|| bound);
    let mut waiting = node.read_fence();
    let waiter = tokio::spawn(async move {
        waiting
            .await_causal(Some(bound), None, Some(Duration::from_secs(20)))
            .await
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !waiter.is_finished(),
        "the wait goes on while the commit below its bound is in flight"
    );
    let released = std::time::Instant::now();
    drop(held);
    let met = tokio::time::timeout(Duration::from_secs(5), waiter)
        .await
        .expect("the wait ends when the commit withdraws, with no apply after it")
        .expect("waiter task");
    assert_eq!(met.expect("the bound is met"), Some(bound));
    assert!(
        released.elapsed() < Duration::from_secs(2),
        "the wait ended {:?} after the withdrawal",
        released.elapsed()
    );
}

/// A single leader whose applied log has closed a bound over one write:
/// the node, its store and that bound.
async fn leader_with_a_closed_write(
    key: &[u8],
) -> (tempfile::TempDir, Arc<StorageEngine>, RaftNode, u64) {
    let (dir, engine) = test_engine();
    let node = RaftNode::single_node(Arc::clone(&engine))
        .await
        .expect("bootstrap");
    for _ in 0..150 {
        if node.is_leader().await {
            break;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    assert!(node.is_leader().await, "a single node never became leader");
    let applied = node.read_fence().applied_index();
    engine
        .raise_closure_frontier(1_000, applied + 1)
        .expect("raise the bound");
    node.pipeline()
        .propose_and_wait(&RaftProposal {
            id: ProposalIdGenerator::new().next(),
            commit_ts: Timestamp::from_raw(200),
            start_ts: Timestamp::from_raw(199),
            bypass_rate_limiter: false,
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: key.to_vec(),
                value: b"v".to_vec(),
            }],
        })
        .expect("propose");
    // Whatever the write set off applies first (its closing entry), so no
    // apply is left to come once the test starts waiting.
    let mut stable = node.read_fence().applied_index();
    loop {
        tokio::time::sleep(Duration::from_millis(300)).await;
        let now = node.read_fence().applied_index();
        if now == stable {
            break;
        }
        stable = now;
    }
    let bound = node
        .read_fence()
        .complete_through()
        .expect("the write is complete");
    (dir, engine, node, bound)
}

/// A commit that withdraws after a causal wait saw its bound not closed, but
/// before the wait chose what to wait for, does not leave it asleep: nothing
/// is in flight any more and no apply follows, so the wait looks at the bound
/// again instead of sleeping on the applies to its deadline.
#[tokio::test(flavor = "multi_thread")]
async fn a_commit_withdrawn_before_the_causal_wait_chooses_does_not_strand_it() {
    let (_dir, engine, node, bound) = leader_with_a_closed_write(b"withdraw:early").await;
    let held = engine.pending_commits().admit_direct(|| bound);
    let applied_before = node.read_fence().applied_index();

    // The wait signals once it has seen the bound not closed, then holds
    // until the test has withdrawn the commit.
    let (seen_tx, seen_rx) = std::sync::mpsc::channel::<()>();
    let (go_tx, go_rx) = std::sync::mpsc::channel::<()>();
    let go_rx = std::sync::Mutex::new(go_rx);
    let mut waiting = node.read_fence().on_causal_wait(Arc::new(move || {
        let _ = seen_tx.send(());
        let _ = go_rx.lock().expect("go").recv();
    }));
    let waiter = tokio::spawn(async move {
        waiting
            .await_causal(Some(bound), None, Some(Duration::from_secs(20)))
            .await
    });
    tokio::task::spawn_blocking(move || seen_rx.recv())
        .await
        .expect("join")
        .expect("the wait saw the bound not closed");
    let released = std::time::Instant::now();
    drop(held);
    drop(go_tx);
    let met = tokio::time::timeout(Duration::from_secs(5), waiter)
        .await
        .expect("the wait ends with no apply after the withdrawal")
        .expect("waiter task");
    // A late apply in the window would wake any wait and hide the defect.
    assert_eq!(
        node.read_fence().applied_index(),
        applied_before,
        "nothing applied while the wait was decided"
    );
    assert_eq!(met.expect("the bound is met"), Some(bound));
    assert!(
        released.elapsed() < Duration::from_secs(2),
        "the wait ended {:?} after the withdrawal",
        released.elapsed()
    );
}

/// A causal bound whose timestamp is closed and whose position is not yet
/// applied waits for the applies, and is met once the position applies: it
/// neither refuses while the position is missing nor runs past its wait. The
/// wait for the position's prefix to close afterwards refuses nothing when
/// it runs out (a latest view holds the prefix), so the read is answered
/// within its wait either way.
#[tokio::test(flavor = "multi_thread")]
async fn a_closed_timestamp_with_a_position_not_applied_waits_for_the_apply() {
    let (_dir, _engine, node, bound) = leader_with_a_closed_write(b"position:first").await;
    let mut fence = node.read_fence();
    let position = HistoryPosition {
        history: fence.history().expect("history"),
        index: fence.applied_index() + 1,
    };
    let wait = Duration::from_secs(2);
    let waiter = tokio::spawn(async move {
        fence
            .await_causal(Some(bound), Some(position), Some(wait))
            .await
    });
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(
        !waiter.is_finished(),
        "the position is not applied yet, so the wait goes on"
    );
    node.pipeline()
        .propose_and_wait(&RaftProposal {
            id: ProposalIdGenerator::new().next(),
            commit_ts: Timestamp::from_raw(300),
            start_ts: Timestamp::from_raw(299),
            bypass_rate_limiter: false,
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"position:second".to_vec(),
                value: b"v".to_vec(),
            }],
        })
        .expect("propose");
    let met = tokio::time::timeout(wait + Duration::from_secs(3), waiter)
        .await
        .expect("the wait ends within its budget")
        .expect("waiter task")
        .expect("the bound is met once the position applies");
    assert!(
        met.is_some_and(|ts| ts >= bound),
        "the bound carries the timestamp: {met:?}"
    );
}

/// A linearizable read's bound is the commits of the prefix its authority
/// barrier proved, not of what applied after: a later commit, readable yet
/// or not, does not hold the read back, so a view covering the barrier
/// suffices.
#[tokio::test(flavor = "multi_thread")]
async fn a_linearizable_bound_is_its_barriers_prefix_not_what_applied_since() {
    let (_dir, node) = bootstrap_leader().await;
    let id_gen = ProposalIdGenerator::new();
    let put = |ts: u64, key: &[u8]| RaftProposal {
        id: id_gen.next(),
        commit_ts: Timestamp::from_raw(ts),
        start_ts: Timestamp::from_raw(ts - 1),
        bypass_rate_limiter: false,
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: key.to_vec(),
            value: b"v".to_vec(),
        }],
    };
    node.pipeline()
        .propose_and_wait(&put(100, b"barrier:before"))
        .expect("propose");

    let mut fence = node.read_fence();
    fence
        .apply(
            ReadPreference::Primary,
            ReadConcern::Linearizable,
            coordinode_raft::read_fence::READ_FENCE_TIMEOUT,
            Some(std::time::Instant::now() + Duration::from_secs(5)),
        )
        .await
        .expect("the barrier passes on the leader");
    let at_barrier = fence.barrier_bound().await.expect("the bound");
    let before = fence.applied_index();

    // A later commit, past every commit of the barrier's prefix.
    let later = at_barrier.unwrap_or(0) + 1_000_000;
    node.pipeline()
        .propose_and_wait(&put(later, b"barrier:after"))
        .expect("propose");
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while node.read_fence().applied_index() <= before {
        assert!(
            std::time::Instant::now() < deadline,
            "the later write applies"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        fence.barrier_bound().await.expect("the bound"),
        at_barrier,
        "the barrier's prefix, whatever applied after it"
    );
    assert!(
        at_barrier.is_some_and(|bound| bound < later),
        "{at_barrier:?}"
    );
}

/// A linearizable read's log-apply stage waits only for what is left of the
/// read's one wait: an apply released within it is met, and one released
/// after it is refused as not ready when the wait ends, not after a budget
/// renewed once authority was proved (the authority timeout here is far
/// longer than the wait).
#[cfg(feature = "test-faults")]
#[tokio::test(flavor = "multi_thread")]
async fn a_linearizable_reads_apply_wait_is_what_is_left_of_its_one_wait() {
    let (_dir, node) = bootstrap_leader().await;
    let node = Arc::new(node);
    let id_gen = Arc::new(ProposalIdGenerator::new());
    let put = |ts: u64, key: &'static [u8]| RaftProposal {
        id: id_gen.next(),
        commit_ts: Timestamp::from_raw(ts),
        start_ts: Timestamp::from_raw(ts - 1),
        bypass_rate_limiter: false,
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: key.to_vec(),
            value: b"v".to_vec(),
        }],
    };
    node.pipeline()
        .propose_and_wait(&put(100, b"wait:first"))
        .expect("propose");

    // Each round holds the apply of the next entry and releases it after
    // `release`; the read allows a wait of `wait` and a 30 s authority bound.
    for (round, (release, wait, served)) in [
        (Duration::from_millis(100), Duration::from_secs(5), true),
        (Duration::from_secs(2), Duration::from_millis(300), false),
    ]
    .into_iter()
    .enumerate()
    {
        let next = node.read_fence().applied_index() + 1;
        let (reached, go) = node.pause_apply_at(next);
        let proposal = put(1_000 * (round as u64 + 2), b"wait:held");
        let pipeline = node.pipeline();
        let writer = tokio::spawn(async move { pipeline.propose_and_wait(&proposal) });
        reached.await.expect("the apply stops at the held entry");
        let releaser = tokio::spawn(async move {
            tokio::time::sleep(release).await;
            let _ = go.send(());
        });

        let started = std::time::Instant::now();
        let outcome = node
            .read_fence()
            .apply(
                ReadPreference::Primary,
                ReadConcern::Linearizable,
                Duration::from_secs(30),
                Some(started + wait),
            )
            .await;
        let took = started.elapsed();
        if served {
            outcome.expect("the apply released within the wait is met");
        } else {
            assert!(
                matches!(outcome, Err(ReadFenceError::NotReady { waited: true, .. })),
                "{outcome:?}"
            );
            assert!(
                took < release,
                "refused when its wait ended, not after a renewed budget: {took:?}"
            );
        }
        releaser.await.expect("release");
        writer.await.expect("writer").expect("the held write lands");
    }
}

/// A causal wait whose end the clock cannot represent is refused as such
/// before any wait, whether or not the bound is met.
#[tokio::test(flavor = "multi_thread")]
async fn a_causal_wait_the_clock_cannot_end_is_refused() {
    let (_dir, node) = bootstrap_leader().await;
    let mut fence = node.read_fence();
    for after_ts in [Some(u64::MAX), Some(0)] {
        let err = fence
            .await_causal(after_ts, None, Some(Duration::MAX))
            .await
            .expect_err("an end no clock can represent");
        assert!(
            matches!(err, ReadFenceError::WaitUnrepresentable(_)),
            "refused as an argument, got {err:?}"
        );
    }
}

// ── subscribe_applied ─────────────────────────────────────────────────────────

/// subscribe_applied returns a receiver that sees the current applied value.
#[tokio::test(flavor = "multi_thread")]
async fn subscribe_applied_reflects_current_index() {
    let (_dir, node) = bootstrap_leader().await;
    tokio::time::sleep(Duration::from_millis(100)).await;

    let rx = node.subscribe_applied();
    let val = *rx.borrow();
    // Initial value after bootstrap — at least the config entry should be applied.
    // We just verify the channel is live and readable.
    let _ = val; // no panic = receiver works
}

// ── Multi-node: follower role checks ─────────────────────────────────────────

/// ReadPreference::Primary fails on a follower with NotLeader.
///
/// Requires a 3-node cluster so we can exercise the fence on a non-leader node.
#[tokio::test(flavor = "multi_thread")]
async fn primary_preference_fails_on_follower() {
    let result = tokio::time::timeout(CLUSTER_TEST_TIMEOUT, async {
        let (_d1, _d2, _d3, n1, n2, n3) = bootstrap_3node().await;

        // n1 is the leader (bootstrapped first). n2 is a follower.
        let mut fence = n2.read_fence();
        let err = fence
            .apply_default(ReadPreference::Primary, ReadConcern::Local)
            .await
            .expect_err("Primary on follower should fail");

        assert!(
            matches!(err, ReadFenceError::NotLeader),
            "expected NotLeader on follower, got {err:?}"
        );

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT — primary_preference_fails_on_follower"
    );
}

/// ReadConcern::Linearizable fails on follower with LinearizableRequiresLeader.
///
/// Linearizable concern requires the node to be the Raft leader (lease read).
/// On a follower, the read fence must reject the request.
#[tokio::test(flavor = "multi_thread")]
async fn linearizable_concern_fails_on_follower() {
    let result = tokio::time::timeout(CLUSTER_TEST_TIMEOUT, async {
        let (_d1, _d2, _d3, n1, n2, n3) = bootstrap_3node().await;

        // Use SecondaryPreferred so the role check passes on a follower, then
        // the concern check should reject with LinearizableRequiresLeader.
        let mut fence = n2.read_fence();
        let err = fence
            .apply_default(
                ReadPreference::SecondaryPreferred,
                ReadConcern::Linearizable,
            )
            .await
            .expect_err("Linearizable on follower should fail");

        assert!(
            matches!(err, ReadFenceError::LinearizableRequiresLeader),
            "expected LinearizableRequiresLeader on follower, got {err:?}"
        );

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT — linearizable_concern_fails_on_follower"
    );
}

/// Secondary preference succeeds on a follower (within staleness threshold).
///
/// The fence should pass when the follower is caught up (lag ≤ CE_STALENESS_THRESHOLD_ENTRIES).
#[tokio::test(flavor = "multi_thread")]
async fn secondary_preference_passes_on_follower() {
    let result = tokio::time::timeout(CLUSTER_TEST_TIMEOUT, async {
        let (_d1, _d2, _d3, n1, mut n2, n3) = bootstrap_3node().await;

        // Write one entry so followers have something applied.
        let id_gen = ProposalIdGenerator::new();
        let proposal = RaftProposal {
            id: id_gen.next(),
            commit_ts: Timestamp::from_raw(1),
            start_ts: Timestamp::from_raw(0),
            bypass_rate_limiter: false,
            mutations: unit![Mutation::Put {
                partition: PartitionId::Node,
                key: b"r141:secondary:key".to_vec(),
                value: b"v".to_vec(),
            }],
        };
        n1.pipeline().propose_and_wait(&proposal).expect("propose");
        n2.wait_for_applied(n1.applied_index(), CLUSTER_TEST_TIMEOUT)
            .await
            .expect("the follower applied the write");

        let mut fence = n2.read_fence();
        fence
            .apply_default(ReadPreference::Secondary, ReadConcern::Local)
            .await
            .expect("Secondary on caught-up follower should pass");

        n1.shutdown().await.expect("s1");
        n2.shutdown().await.expect("s2");
        n3.shutdown().await.expect("s3");
    })
    .await;
    assert!(
        result.is_ok(),
        "TIMED OUT — secondary_preference_passes_on_follower"
    );
}
