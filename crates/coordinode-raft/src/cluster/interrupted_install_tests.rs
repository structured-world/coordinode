//! A member stopped between two namespaces of its leader's snapshot: the
//! catalog and the first namespace are the snapshot's, the second is what
//! stood before, and nothing on disk is owed a rebuild.

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use coordinode_core::namespace::NamespaceId;
use coordinode_core::txn::proposal::{
    MetadataCommand, Mutation, PartitionId, ProposalIdGenerator, ProposalPipeline, RaftProposal,
    fresh_proposal_id_base, in_namespace,
};
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_storage::engine::config::StorageConfig;
use coordinode_storage::engine::core::{Deployment, StorageEngine};
use coordinode_storage::engine::partition::Partition;
use coordinode_test_fixtures::{TestPki, alloc_port};

use super::{Enrollment, RaftNode};
use crate::read_fence::{ReadConcern, ReadFenceError, ReadPreference};
use crate::snapshot::BEFORE_NAMESPACE;
use crate::storage::RECEIVE_GATE;

const WAIT: Duration = Duration::from_secs(30);
const ROW: &[u8] = b"node:1:row";

/// The deployment's store at `path`, with a clock commits are closed by.
fn deployment(path: &Path) -> Arc<Deployment> {
    let config = StorageConfig::single_directory(path);
    Deployment::open_with_oracle(&config, Arc::new(TimestampOracle::new())).expect("open the store")
}

async fn until(what: &str, holds: impl Fn() -> bool) {
    let waiting = async {
        while !holds() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    tokio::time::timeout(WAIT, waiting).await.expect(what);
}

/// Let go of `engine` once nothing of the node that ran on it holds it, so
/// the directory opens again.
async fn close(engine: Arc<StorageEngine>) {
    until("the node lets the store go", || {
        Arc::strong_count(&engine) == 1
    })
    .await;
}

/// Commit `mutations` through `leader` as a commit's admission does: its
/// timestamp holds the closed bound below it until it is in the log.
fn commit(leader: &RaftNode, engine: &StorageEngine, mutations: Vec<Mutation>) {
    let oracle = engine.oracle().expect("a clock");
    let (ts, held) = engine.pending_commits().obligate(|| oracle.next().as_raw());
    let id = ProposalIdGenerator::with_base(fresh_proposal_id_base()).next();
    held.seal(id);
    leader
        .pipeline()
        .propose_and_wait(&RaftProposal {
            id,
            mutations,
            commit_ts: Timestamp::from_raw(ts),
            start_ts: Timestamp::from_raw(ts),
            bypass_rate_limiter: false,
        })
        .expect("commit");
}

fn put(leader: &RaftNode, engine: &StorageEngine, namespace: NamespaceId, value: &[u8]) {
    let row = Mutation::Put {
        partition: PartitionId::Node,
        key: ROW.to_vec(),
        value: value.to_vec(),
    };
    commit(leader, engine, in_namespace(namespace, [row]));
}

fn create(leader: &RaftNode, engine: &StorageEngine, name: &str) -> NamespaceId {
    let create = MetadataCommand::CreateNamespace {
        name: name.into(),
        token: coordinode_storage::engine::metadata::namespace_token(),
        storage: Default::default(),
    };
    let unit = coordinode_storage::engine::scope::store_unit([Mutation::Command(create)]);
    commit(leader, engine, unit);
    let id = engine.deployment().namespace_id(name);
    id.expect("the namespace")
}

/// The latest row of `namespace` in the store of `engine`, whatever a view
/// would show.
fn stored(engine: &StorageEngine, namespace: NamespaceId) -> Option<Vec<u8>> {
    let bound = engine.deployment().engine(namespace).expect("bind");
    let row = bound.get(Partition::Node, ROW).expect("read");
    row.map(|row| row.to_vec())
}

/// The same row at `view`.
fn viewed(engine: &StorageEngine, namespace: NamespaceId, view: u64) -> Option<Vec<u8>> {
    let bound = engine.deployment().engine(namespace).expect("bind");
    let row = bound.snapshot_get(&view, Partition::Node, ROW);
    row.expect("the view is served").map(|row| row.to_vec())
}

/// The member's store at `path` opened again in the namespace it serves, and
/// the member on it.
async fn reopen(
    path: &Path,
    own: NamespaceId,
    pki: &TestPki,
    port: u16,
) -> (Arc<StorageEngine>, RaftNode) {
    let engine = Arc::new(deployment(path).engine(own).expect("bind"));
    let member = RaftNode::open_cluster(
        2,
        Arc::clone(&engine),
        format!("127.0.0.1:{port}").parse().expect("addr"),
        format!("http://127.0.0.1:{port}"),
        pki.connections(2),
    )
    .await
    .expect("the member starts");
    (engine, member)
}

/// Such a member starts, tells every read that it has no state to show, and
/// takes the snapshot again from the leader; a view then shows the snapshot in
/// both namespaces, in the one that came with it, and the next write. Bugs
/// prevented: a member started on a new catalog over old rows and answered
/// from both, or was refused and could not be brought up by its own leader.
#[tokio::test(flavor = "multi_thread")]
async fn a_member_stopped_between_two_namespaces_shows_neither_and_catches_up() {
    let dirs = [
        tempfile::tempdir().expect("dir"),
        tempfile::tempdir().expect("dir"),
    ];
    let (pki, leader_port, member_port) = (TestPki::new(), alloc_port(), alloc_port());
    let store = deployment(dirs[0].path());
    let source = Arc::new(store.single_store().expect("its namespace"));
    let leader = RaftNode::open_cluster(
        1,
        Arc::clone(&source),
        format!("127.0.0.1:{leader_port}").parse().expect("addr"),
        format!("http://127.0.0.1:{leader_port}"),
        pki.connections(1),
    )
    .await
    .expect("form");
    let own = source.namespace();
    let other = create(&leader, &source, "other");
    for namespace in [own, other] {
        put(&leader, &source, namespace, b"old");
    }

    // The member joins and holds both rows.
    let engine = Arc::new(deployment(dirs[1].path()).member_engine());
    let member = RaftNode::open_joining(
        2,
        Arc::clone(&engine),
        format!("127.0.0.1:{member_port}").parse().expect("addr"),
        pki.connections(2),
        Enrollment {
            deployment: leader.deployment().expect("its deployment"),
            authorities: vec![pki.target(1, format!("127.0.0.1:{leader_port}"))],
        },
    )
    .await
    .expect("open the member");
    let addr = format!("http://127.0.0.1:{member_port}");
    leader
        .add_node(2, addr, pki.identity(2))
        .await
        .expect("add the member");
    let caught_up = |member: &RaftNode, through: u64| member.applied_index() >= through;
    let through = leader.applied_index();
    until("the member holds the group's entries", || {
        caught_up(&member, through)
    })
    .await;
    for namespace in [own, other] {
        assert_eq!(stored(&engine, namespace).as_deref(), Some(&b"old"[..]));
    }
    member.shutdown().await.expect("stop the member");
    drop(member);
    close(engine).await;

    // Past it, the leader's log gone: only a snapshot brings it on.
    let later = create(&leader, &source, "later");
    for namespace in [own, other, later] {
        put(&leader, &source, namespace, b"new");
    }
    let through = leader.applied_index();
    leader.checkpoint().await.expect("checkpoint");
    let raft = leader.raft();
    raft.trigger().purge_log(through).await.expect("purge");
    raft.wait(Some(WAIT))
        .metrics(
            |m| m.purged.is_some_and(|id| id.index >= through),
            "the log is purged",
        )
        .await
        .expect("purged");

    *BEFORE_NAMESPACE.lock() = Some(Box::new(move |namespace| {
        if namespace == other {
            return Err(std::io::Error::other("the member stops here"));
        }
        Ok(())
    }));
    let (engine, member) = reopen(dirs[1].path(), own, &pki, member_port).await;
    let stopped = member
        .raft()
        .wait(Some(WAIT))
        .metrics(|m| m.running_state.is_err(), "the install ends the member")
        .await;
    if let Err(e) = stopped {
        assert!(
            !matches!(e, openraft::metrics::WaitError::Timeout(..)),
            "no install came to the namespace: {e}"
        );
    }
    assert_eq!(stored(&engine, own).as_deref(), Some(&b"new"[..]));
    assert_eq!(stored(&engine, other).as_deref(), Some(&b"old"[..]));
    // What a member already stopped answers is not what is asked here.
    if let Err(e) = member.shutdown().await {
        eprintln!("shutdown of the stopped member: {e}");
    }
    drop(member);
    close(engine).await;
    *BEFORE_NAMESPACE.lock() = None;

    // Started over it, with the leader's next snapshot held on its way.
    let held = RECEIVE_GATE.hold();
    let (engine, member) = reopen(dirs[1].path(), own, &pki, member_port).await;
    assert!(engine.pending_rebuilds().expect("intents").is_empty());
    assert_eq!(stored(&engine, own).as_deref(), Some(&b"new"[..]));
    assert_eq!(stored(&engine, other).as_deref(), Some(&b"old"[..]));
    assert!(
        !caught_up(&member, through),
        "it stands before the snapshot"
    );
    assert_eq!(engine.settled_view(), None);
    let mut fence = member.read_fence();
    fence
        .apply(ReadPreference::Nearest, ReadConcern::Local, WAIT, None)
        .await
        .expect("the member serves reads by itself");
    let refused = fence.await_closed_bound(None).await;
    assert!(
        matches!(refused, Err(ReadFenceError::NotReady { waited: false, .. })),
        "{refused:?}"
    );

    drop(held);
    let deadline = std::time::Instant::now() + WAIT;
    fence
        .await_closed_bound(Some(deadline))
        .await
        .expect("the snapshot installs");
    let view = engine.settled_view().expect("a view to stand on");
    for namespace in [own, other, later] {
        let row = viewed(&engine, namespace, view);
        assert_eq!(row.as_deref(), Some(&b"new"[..]), "{namespace}");
    }
    // The install publishes its view before the index it applied.
    let mut applied = member.subscribe_applied();
    tokio::time::timeout(WAIT, applied.wait_for(|&index| index >= through))
        .await
        .expect("the index follows the view")
        .expect("the member runs");
    put(&leader, &source, other, b"after");
    until("the next write reaches the member", || {
        stored(&engine, other).as_deref() == Some(&b"after"[..])
    })
    .await;
    member.shutdown().await.expect("stop the member");
    leader.shutdown().await.expect("stop the leader");
}
