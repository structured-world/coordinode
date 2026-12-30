//! A member restarts over a namespace whose trees never took part in a fold:
//! what tells one that is whole from one that lost what the log no longer
//! holds.

use super::*;
use coordinode_core::namespace::NamespaceId;
use coordinode_core::txn::proposal::{MetadataCommand, in_namespace};
use coordinode_storage::engine::config::StorageConfig;
use coordinode_storage::engine::core::Deployment;
use coordinode_storage::engine::scope::TreeId;

/// A one-member group sealing a log segment an entry.
struct Member {
    config: StorageConfig,
    own: NamespaceId,
    engine: Arc<StorageEngine>,
    node: RaftNode,
    ids: ProposalIdGenerator,
}

impl Member {
    async fn start(dir: &tempfile::TempDir) -> Self {
        let mut config = StorageConfig::single_directory(dir.path());
        config.oplog_segment_max_entries = 1;
        let engine = Arc::new(StorageEngine::open(&config).expect("open"));
        let node = leader(&engine).await;
        Self {
            config,
            own: engine.namespace(),
            engine,
            node,
            ids: ProposalIdGenerator::new(),
        }
    }

    /// The member again over the store it left, leading its group.
    async fn again(config: &StorageConfig, own: NamespaceId) -> Self {
        let (engine, node) = restart(config, own).await;
        let node = node.expect("the member starts past the purge");
        node.raft()
            .wait(Some(Duration::from_secs(10)))
            .metrics(|m| m.current_leader == Some(1), "it leads again")
            .await
            .expect("leader");
        Self {
            config: config.clone(),
            own,
            engine,
            node,
            // Past the ids of the entries the restart replays.
            ids: ProposalIdGenerator::with_base(1_000),
        }
    }

    fn propose(&self, ts: u64, mutations: Vec<Mutation>) {
        self.node
            .pipeline()
            .propose_and_wait(&RaftProposal {
                id: self.ids.next(),
                mutations,
                commit_ts: Timestamp::from_raw(ts),
                start_ts: Timestamp::from_raw(ts - 1),
                bypass_rate_limiter: false,
            })
            .expect("propose");
    }

    fn create(&self, ts: u64, name: &str) -> NamespaceId {
        let create = MetadataCommand::CreateNamespace {
            name: name.into(),
            token: coordinode_storage::engine::metadata::namespace_token(),
            storage: Default::default(),
        };
        self.propose(
            ts,
            coordinode_storage::engine::scope::store_unit([Mutation::Command(create)]),
        );
        let id = self.engine.deployment().namespace_id(name);
        id.expect("the namespace")
    }

    fn put(&self, ts: u64, namespace: NamespaceId, key: &[u8]) {
        let put = Mutation::Put {
            partition: PartitionId::Node,
            key: key.to_vec(),
            value: key.to_vec(),
        };
        self.propose(ts, in_namespace(namespace, [put]));
    }

    fn is_open(&self, namespace: NamespaceId) -> bool {
        self.engine.deployment().namespace_is_open(namespace)
    }

    async fn close(&self, namespace: NamespaceId) {
        until("the namespace closes", || {
            let deployment = self.engine.deployment();
            deployment.close_idle_namespaces().expect("pass");
            !deployment.namespace_is_open(namespace)
        })
        .await;
    }

    /// Write to the member's own namespace from `ts` on and purge the log
    /// through those writes: every earlier entry leaves it.
    async fn purge_past(&self, ts: u64) {
        let earlier = self.node.applied_index();
        for n in 0..3 {
            self.put(ts + n, self.own, format!("busy-{n}").as_bytes());
        }
        let covered = snapshot(&self.node).await;
        // Seals the segment of the last entry covered.
        self.put(ts + 3, self.own, b"last");
        let raft = self.node.raft();
        raft.trigger().purge_log(covered).await.expect("purge");
        assert!(purged(&self.node, covered).await > earlier);
        assert_eq!(sealed(&self.node), 0, "the earlier entries are gone");
    }

    async fn stop(self) -> (StorageConfig, NamespaceId) {
        self.node.shutdown().await.expect("shutdown");
        (self.config, self.own)
    }
}

/// Start the member again over the store of `config`.
async fn restart(
    config: &StorageConfig,
    own: NamespaceId,
) -> (Arc<StorageEngine>, Result<RaftNode, String>) {
    let deployment = Deployment::open(config).expect("reopen the store");
    let engine = Arc::new(deployment.engine(own).expect("bind"));
    let node = RaftNode::open(1, Arc::clone(&engine)).await;
    (engine, node.map_err(|e| e.to_string()))
}

fn holds(engine: &StorageEngine, namespace: NamespaceId, key: &[u8]) -> bool {
    let bound = engine.deployment().engine(namespace).expect("bind");
    let value = bound.get(Partition::Node, key).expect("read");
    value.is_some_and(|value| *value == *key)
}

/// Lose the files of `namespace`'s node tree in the closed store of `config`:
/// it opens empty, the log no longer holds what it held, and the member is
/// refused, naming the tree. The next start, which finds the empty tree of the
/// first, refuses it again.
async fn refused_without_the_tree(
    config: &StorageConfig,
    own: NamespaceId,
    namespace: NamespaceId,
) {
    let lost = TreeId::namespace(namespace, Partition::Node);
    std::fs::remove_dir_all(config.endpoints[0].path.join(lost.dir())).expect("lose the tree");
    for start in ["the first start", "the next start"] {
        let (_engine, node) = restart(config, own).await;
        let refused = node.err().expect("nothing can restore the tree");
        assert!(refused.contains(&lost.name()), "{start}: {refused}");
    }
}

/// A tree lost with entries the log was purged of refuses the member. Bug
/// prevented: the member started and answered as if an acknowledged write had
/// never been made.
#[tokio::test(flavor = "multi_thread")]
async fn a_tree_lost_behind_the_purge_refuses_a_member_alone() {
    let dir = tempfile::TempDir::new().expect("dir");
    let member = Member::start(&dir).await;
    let other = member.create(100, "other");
    member.put(200, other, b"acknowledged");
    snapshot(&member.node).await;
    member.purge_past(300).await;
    let (config, own) = member.stop().await;
    refused_without_the_tree(&config, own, other).await;
}

/// A namespace closed for being idle before any fold reached its trees is
/// whole, and so are those of its trees nothing was ever written to: the
/// member starts past the purge with what the namespace took, and the
/// namespace takes new writes.
#[tokio::test(flavor = "multi_thread")]
async fn a_namespace_closed_before_the_first_fold_survives_the_purge() {
    let dir = tempfile::TempDir::new().expect("dir");
    let member = Member::start(&dir).await;
    let other = member.create(100, "other");
    member.put(200, other, b"acknowledged");
    member.close(other).await;
    member.purge_past(300).await;
    assert!(!member.is_open(other));
    let (config, own) = member.stop().await;

    for start in 0..2 {
        let member = Member::again(&config, own).await;
        assert!(holds(&member.engine, other, b"acknowledged"));
        assert!(holds(&member.engine, own, b"last"));
        assert_eq!(holds(&member.engine, other, b"later"), start > 0);
        member.put(1_000 + start, other, b"later");
        member.stop().await;
    }
}

/// A namespace nothing was written to has no trees when the log drops its
/// creation. It opens empty after a restart, as before it. What proved it
/// empty proves nothing once it took a write the log was purged of in turn:
/// with its trees whole the member starts and has the row, with the one that
/// held the row lost it is refused. Bug prevented: a namespace once recorded
/// as empty was taken for empty after it had lost its first row.
#[tokio::test(flavor = "multi_thread")]
async fn a_namespace_never_opened_is_proved_empty_only_until_its_first_write() {
    let dir = tempfile::TempDir::new().expect("dir");
    let member = Member::start(&dir).await;
    let other = member.create(100, "other");
    assert!(!member.is_open(other), "its creation opened it");
    member.purge_past(300).await;
    assert!(
        !member.is_open(other),
        "it was opened before the purge ended"
    );
    let (config, own) = member.stop().await;

    let member = Member::again(&config, own).await;
    let named = member.engine.deployment().namespace_id("other");
    assert_eq!(named.ok(), Some(other));
    assert!(!holds(&member.engine, other, b"first"));
    member.put(1_000, other, b"first");
    member.purge_past(1_100).await;
    let (config, own) = member.stop().await;

    let member = Member::again(&config, own).await;
    assert!(
        holds(&member.engine, other, b"first"),
        "its trees are whole"
    );
    let (config, own) = member.stop().await;
    refused_without_the_tree(&config, own, other).await;
}
