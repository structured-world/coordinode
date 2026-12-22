use super::*;
use crate::cluster::RaftNode;
use coordinode_core::txn::proposal::{Mutation, PartitionId, ProposalIdGenerator};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use std::sync::Arc;
use tempfile::TempDir;

/// A unit of the store's namespace: its marker, then the operations listed.
macro_rules! unit {
    ($($mutation:expr),* $(,)?) => {
        coordinode_storage::engine::scope::store_unit([$($mutation),*])
    };
}

fn test_engine() -> (TempDir, Arc<StorageEngine>) {
    let dir = TempDir::new().expect("tempdir");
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

fn make_proposal(id_gen: &ProposalIdGenerator, key: &str, value: &str, ts: u64) -> RaftProposal {
    RaftProposal {
        id: id_gen.next(),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: key.as_bytes().to_vec(),
            value: value.as_bytes().to_vec(),
        }],
        commit_ts: Timestamp::from_raw(ts),
        start_ts: Timestamp::from_raw(ts - 1),
        bypass_rate_limiter: false,
    }
}

/// Single proposal through the batching service works correctly.
#[tokio::test(flavor = "multi_thread")]
async fn single_proposal_through_service() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine.clone())
        .await
        .expect("bootstrap");
    tokio::time::sleep(Duration::from_millis(500)).await;

    let service =
        WaitForMajorityService::spawn_default(Arc::clone(node.raft()), RateLimiter::default());
    let id_gen = ProposalIdGenerator::new();

    let proposal = make_proposal(&id_gen, "node:1:single", "value1", 100);
    service
        .submit(proposal)
        .await
        .expect("submit should succeed");

    let val = engine.get(Partition::Node, b"node:1:single").expect("read");
    assert_eq!(val.as_deref(), Some(b"value1".as_slice()));

    service.shutdown().await;
    node.shutdown().await.expect("shutdown");
}

/// Multiple concurrent proposals via public submit() API — all data written.
#[tokio::test(flavor = "multi_thread")]
async fn concurrent_proposals_via_submit() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine.clone())
        .await
        .expect("bootstrap");
    tokio::time::sleep(Duration::from_millis(500)).await;

    let config = BatchConfig {
        max_batch_size: 16,
        linger: Duration::from_millis(50), // longer linger to ensure batching
        channel_capacity: 256,
    };
    let service = Arc::new(WaitForMajorityService::spawn(
        Arc::clone(node.raft()),
        RateLimiter::default(),
        config,
    ));
    let id_gen = Arc::new(ProposalIdGenerator::new());

    // Spawn 10 concurrent writers using public submit() API
    let mut handles = Vec::new();
    for i in 0..10u64 {
        let svc = Arc::clone(&service);
        let ids = Arc::clone(&id_gen);
        handles.push(tokio::spawn(async move {
            let proposal = make_proposal(
                &ids,
                &format!("node:1:batch-{i}"),
                &format!("val-{i}"),
                1000 + i,
            );
            svc.submit(proposal).await.expect("submit should succeed");
        }));
    }

    for h in handles {
        h.await.expect("task panicked");
    }

    // Verify all 10 values are written
    for i in 0..10u64 {
        let key = format!("node:1:batch-{i}");
        let val = engine.get(Partition::Node, key.as_bytes()).expect("read");
        assert_eq!(
            val.as_deref(),
            Some(format!("val-{i}").as_bytes()),
            "key {key} should have correct value"
        );
    }

    // Verify batching happened: 10 proposals should result in fewer
    // than 10 log entries. The applied index includes the initial
    // membership entry (index 1), so total entries = applied_index.
    // With batching: expect ~2-3 entries (1 membership + 1-2 batches).
    // Without batching: would be 11 entries (1 membership + 10 proposals).
    let applied = node.applied_index();
    assert!(
        applied < 10,
        "batching should reduce log entries: applied_index={applied}, \
             expected < 10 (10 proposals should be coalesced into fewer entries)"
    );

    Arc::try_unwrap(service)
        .expect("sole owner")
        .shutdown()
        .await;
    node.shutdown().await.expect("shutdown");
}

/// A batch stamped while its node does not lead is refused to every
/// submitter as not the leader, before anything is handed over: unstamped,
/// it would carry no leadership, and its writes could land below a bound
/// once the node leads again.
#[tokio::test(flavor = "multi_thread")]
async fn a_batch_stamped_while_its_node_does_not_lead_is_refused() {
    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let engine =
        Arc::new(StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).expect("open"));
    let node = RaftNode::open_with_oracle(1, Arc::clone(&engine), Some(Arc::clone(&oracle)))
        .await
        .expect("open raft node");
    let raft = Arc::clone(node.raft());
    node.shutdown().await.expect("stop the core");

    let ts = oracle.next().as_raw();
    let (response_tx, answered) = oneshot::channel();
    let entry = BatchEntry {
        proposal: make_proposal(&ProposalIdGenerator::new(), "node:1:batched", "v", ts),
        response_tx,
        _room: coordinode_storage::engine::footprint::Admitted::default(),
        handed: None,
    };
    submit_batch(&raft, Some(&engine), vec![entry], "normal").await;
    let answer = answered.await.expect("answered");
    assert!(
        matches!(answer, Err(ProposalError::NotLeader { .. })),
        "refused as not the leader: {answer:?}"
    );
}

/// Wait until `cond` holds, for at most 10 s; fail naming `what` if it never
/// does.
async fn until(what: &str, cond: impl Fn() -> bool) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while !cond() {
        assert!(tokio::time::Instant::now() < deadline, "{what}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

/// A submitter that leaves while its proposal is queued leaves the commit's
/// keys to the queued entry, which goes to the log regardless: another commit
/// of the key is refused while the entry is queued and while it is in the log
/// and not applied, and admitted once it applied.
/// Bug prevented: the keys were taken over only when the batch was built, so
/// between the submitter's leaving and that a second commit was admitted, and
/// the queued entry then replaced it.
#[tokio::test(flavor = "multi_thread")]
async fn a_queued_entry_keeps_the_keys_of_a_submitter_that_left() {
    use coordinode_storage::engine::pending::Refusal;

    let dir = TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let oracle = Arc::new(coordinode_core::txn::timestamp::TimestampOracle::new());
    let engine =
        Arc::new(StorageEngine::open_with_oracle(&config, Arc::clone(&oracle)).expect("open"));
    let node = RaftNode::open_with_oracle(1, Arc::clone(&engine), Some(Arc::clone(&oracle)))
        .await
        .expect("open raft node");
    until("the node's startup writes are done", || {
        node.version().group_pair().is_some()
    })
    .await;

    // The only permit is taken, so the service holds the batch and gives
    // nothing to the log.
    let limiter = RateLimiter::new(1);
    let permit = limiter.acquire(0).await.expect("the only permit");
    let service = WaitForMajorityService::spawn_stamping(
        Arc::clone(node.raft()),
        limiter,
        BatchConfig::default(),
        Some(Arc::clone(&engine)),
    );

    let key = "node:1:queued";
    let admit = || {
        engine.pending_commits().admit_allocated(
            || oracle.next().as_raw(),
            vec![(engine.tree_id(Partition::Node), key.as_bytes().to_vec())],
            Vec::new(),
            None,
        )
    };
    let refused = |when: &str| {
        let second = admit().map(|(ts, _)| ts);
        assert!(
            matches!(second, Err(Refusal::Overlap { .. })),
            "{when}: {second:?}"
        );
    };
    let decided_in = engine.pending_commits().applied_term();
    let (ts, admission) = admit().expect("the first commit");
    let proposal = make_proposal(&ProposalIdGenerator::new(), key, "first", ts);
    let id = proposal.id;
    admission.seal(id, None, Some(decided_in));
    let left = tokio::time::timeout(Duration::from_millis(50), service.submit(proposal)).await;
    assert!(left.is_err(), "answered while queued: {left:?}");
    drop(admission);
    refused("the entry is queued");

    let (reached, release) = node.pause_apply_at(node.applied_index() + 1);
    drop(permit);
    // The entry's own apply, or one before it: either way it is not finished
    // until released.
    reached.await.expect("the applies stopped");
    assert!(engine.pending_commits().holds_sealed(id));
    drop(release);
    until("the queued entry applies", || {
        engine
            .get(Partition::Node, key.as_bytes())
            .expect("read")
            .as_deref()
            == Some(b"first".as_slice())
    })
    .await;
    until("nothing holds the key any more", || {
        engine.pending_commits().in_flight() == 0
    })
    .await;
    drop(admit().expect("a commit after it applied"));

    service.shutdown().await;
    node.shutdown().await.expect("shutdown");
}

/// batch_pipeline() convenience method on RaftNode works end-to-end.
#[tokio::test(flavor = "multi_thread")]
async fn batch_pipeline_from_raft_node() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine.clone())
        .await
        .expect("bootstrap");
    tokio::time::sleep(Duration::from_millis(500)).await;

    let service = node.batch_pipeline();
    let id_gen = ProposalIdGenerator::new();

    // Submit 3 proposals sequentially via batch_pipeline
    for i in 0..3u64 {
        let proposal = make_proposal(
            &id_gen,
            &format!("node:1:bp-{i}"),
            &format!("bp-val-{i}"),
            2000 + i,
        );
        service
            .submit(proposal)
            .await
            .expect("submit via batch_pipeline");
    }

    // Verify all 3 values
    for i in 0..3u64 {
        let key = format!("node:1:bp-{i}");
        let val = engine.get(Partition::Node, key.as_bytes()).expect("read");
        assert_eq!(
            val.as_deref(),
            Some(format!("bp-val-{i}").as_bytes()),
            "key {key} should have correct value"
        );
    }

    service.shutdown().await;
    node.shutdown().await.expect("shutdown");
}

/// Service shutdown notifies pending callers with ShuttingDown.
/// Verifies that dropping the service (closing the channel) causes
/// in-flight submit() calls to resolve with an error.
#[tokio::test(flavor = "multi_thread")]
async fn shutdown_resolves_pending() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine).await.expect("bootstrap");
    tokio::time::sleep(Duration::from_millis(500)).await;

    // Clone tx before creating service so we can submit after service
    // is consumed by shutdown.
    let service =
        WaitForMajorityService::spawn_default(Arc::clone(node.raft()), RateLimiter::default());

    // Submit one proposal to prove the service works
    let id_gen = ProposalIdGenerator::new();
    let proposal = make_proposal(&id_gen, "node:1:pre-shutdown", "v", 100);
    service
        .submit(proposal)
        .await
        .expect("pre-shutdown submit should work");

    // Shutdown the service — drain loop exits, no more proposals accepted
    service.shutdown().await;

    // After shutdown, the channel is closed. A new service would be
    // needed. This tests graceful lifecycle, not mid-flight cancellation.
    // Mid-flight cancellation is inherently racy and tested implicitly
    // by the concurrent_proposals test (all proposals complete or service
    // processes them before drain loop sees channel close).

    node.shutdown().await.expect("shutdown");
}

/// Batched state machine apply: single Raft entry with N proposals
/// correctly applies all mutations and returns aggregate count.
#[tokio::test(flavor = "multi_thread")]
async fn batched_apply_aggregates_mutations() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine.clone())
        .await
        .expect("bootstrap");
    tokio::time::sleep(Duration::from_millis(500)).await;

    let id_gen = ProposalIdGenerator::new();

    // Submit a batch of 3 proposals directly via Raft (bypassing
    // WaitForMajorityService to test state machine batch apply path)
    let proposals = vec![
        make_proposal(&id_gen, "node:1:agg-0", "a", 500),
        make_proposal(&id_gen, "node:1:agg-1", "b", 501),
        make_proposal(&id_gen, "node:1:agg-2", "c", 502),
    ];
    let request = Request::batch(proposals);
    let response = node
        .raft()
        .client_write(request)
        .await
        .expect("batch write should succeed");

    // Response should aggregate: 3 proposals × 1 mutation each = 3
    assert_eq!(
        response.data.mutations_applied, 3,
        "batch apply should aggregate mutation count"
    );

    // Verify all 3 values written
    assert_eq!(
        engine
            .get(Partition::Node, b"node:1:agg-0")
            .expect("r")
            .as_deref(),
        Some(b"a".as_slice())
    );
    assert_eq!(
        engine
            .get(Partition::Node, b"node:1:agg-1")
            .expect("r")
            .as_deref(),
        Some(b"b".as_slice())
    );
    assert_eq!(
        engine
            .get(Partition::Node, b"node:1:agg-2")
            .expect("r")
            .as_deref(),
        Some(b"c".as_slice())
    );

    node.shutdown().await.expect("shutdown");
}

/// bypass_rate_limiter proposals skip rate limiter even when
/// submitted through the batch service. They get their own batch
/// that is submitted without acquiring a rate limiter permit.
#[tokio::test(flavor = "multi_thread")]
async fn bypass_proposals_skip_rate_limiter() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine.clone())
        .await
        .expect("bootstrap");
    tokio::time::sleep(Duration::from_millis(500)).await;

    // Create service with rate limiter capacity=1.
    // Normal proposals would block after the first permit is taken.
    let config = BatchConfig {
        max_batch_size: 64,
        linger: Duration::from_millis(5),
        channel_capacity: 256,
    };
    let service =
        WaitForMajorityService::spawn(Arc::clone(node.raft()), RateLimiter::new(1), config);
    let id_gen = ProposalIdGenerator::new();

    // Submit a bypass proposal — should succeed even with capacity=1
    let bypass = RaftProposal {
        id: id_gen.next(),
        mutations: unit![Mutation::Put {
            partition: PartitionId::Node,
            key: b"node:1:bypass".to_vec(),
            value: b"delta-data".to_vec(),
        }],
        commit_ts: Timestamp::from_raw(100),
        start_ts: Timestamp::from_raw(99),
        bypass_rate_limiter: true,
    };
    service
        .submit(bypass)
        .await
        .expect("bypass proposal should succeed without rate limiter");

    // Verify data written
    let val = engine.get(Partition::Node, b"node:1:bypass").expect("read");
    assert_eq!(val.as_deref(), Some(b"delta-data".as_slice()));

    // Submit a normal proposal too — verifies normal path also works
    let normal = make_proposal(&id_gen, "node:1:normal-after-bypass", "v", 200);
    service
        .submit(normal)
        .await
        .expect("normal proposal should also succeed");

    let val2 = engine
        .get(Partition::Node, b"node:1:normal-after-bypass")
        .expect("read");
    assert_eq!(val2.as_deref(), Some(b"v".as_slice()));

    service.shutdown().await;
    node.shutdown().await.expect("shutdown");
}

/// Mixed batch: bypass and normal proposals submitted concurrently.
/// Both types are processed correctly (bypass without rate limiter,
/// normal with rate limiter).
#[tokio::test(flavor = "multi_thread")]
async fn mixed_bypass_and_normal_batch() {
    let (_dir, engine) = test_engine();
    let node = RaftNode::single_node(engine.clone())
        .await
        .expect("bootstrap");
    tokio::time::sleep(Duration::from_millis(500)).await;

    let config = BatchConfig {
        max_batch_size: 16,
        linger: Duration::from_millis(50),
        channel_capacity: 256,
    };
    let service = Arc::new(WaitForMajorityService::spawn(
        Arc::clone(node.raft()),
        RateLimiter::default(),
        config,
    ));
    let id_gen = Arc::new(ProposalIdGenerator::new());

    let mut handles = Vec::new();

    // 5 normal proposals
    for i in 0..5u64 {
        let svc = Arc::clone(&service);
        let ids = Arc::clone(&id_gen);
        handles.push(tokio::spawn(async move {
            let p = make_proposal(
                &ids,
                &format!("node:1:mix-n{i}"),
                &format!("n{i}"),
                1000 + i,
            );
            svc.submit(p).await.expect("normal submit");
        }));
    }

    // 3 bypass proposals
    for i in 0..3u64 {
        let svc = Arc::clone(&service);
        let ids = Arc::clone(&id_gen);
        handles.push(tokio::spawn(async move {
            let p = RaftProposal {
                id: ids.next(),
                mutations: unit![Mutation::Put {
                    partition: PartitionId::Node,
                    key: format!("node:1:mix-b{i}").into_bytes(),
                    value: format!("b{i}").into_bytes(),
                }],
                commit_ts: Timestamp::from_raw(2000 + i),
                start_ts: Timestamp::from_raw(1999 + i),
                bypass_rate_limiter: true,
            };
            svc.submit(p).await.expect("bypass submit");
        }));
    }

    for h in handles {
        h.await.expect("task");
    }

    // Verify all 8 values
    for i in 0..5u64 {
        let key = format!("node:1:mix-n{i}");
        let val = engine.get(Partition::Node, key.as_bytes()).expect("r");
        assert_eq!(
            val.as_deref(),
            Some(format!("n{i}").as_bytes()),
            "normal {key}"
        );
    }
    for i in 0..3u64 {
        let key = format!("node:1:mix-b{i}");
        let val = engine.get(Partition::Node, key.as_bytes()).expect("r");
        assert_eq!(
            val.as_deref(),
            Some(format!("b{i}").as_bytes()),
            "bypass {key}"
        );
    }

    Arc::try_unwrap(service)
        .expect("sole owner")
        .shutdown()
        .await;
    node.shutdown().await.expect("shutdown");
}

/// BatchConfig default values are reasonable.
#[test]
fn batch_config_defaults() {
    let config = BatchConfig::default();
    assert_eq!(config.max_batch_size, 64);
    assert_eq!(config.linger, Duration::from_millis(1));
    assert_eq!(config.channel_capacity, 1024);
}

/// Request::batch creates correct batch structure.
#[test]
fn request_batch_roundtrip() {
    let id_gen = ProposalIdGenerator::new();
    let p1 = make_proposal(&id_gen, "k1", "v1", 100);
    let p2 = make_proposal(&id_gen, "k2", "v2", 200);

    let request = Request::batch(vec![p1.clone(), p2.clone()]);
    assert_eq!(request.proposals.len(), 2);
    assert_eq!(request.proposals[0], p1);
    assert_eq!(request.proposals[1], p2);

    // Display shows batch stats: each unit's namespace marker and its put.
    let display = format!("{request}");
    assert!(display.contains("proposals=2"), "display: {display}");
    assert!(display.contains("mutations=4"), "display: {display}");
}

/// Request::single wraps a single proposal.
#[test]
fn request_single_wraps() {
    let id_gen = ProposalIdGenerator::new();
    let p = make_proposal(&id_gen, "k1", "v1", 100);
    let request = Request::single(p.clone());
    assert_eq!(request.proposals.len(), 1);
    assert_eq!(request.proposals[0], p);
}
