//! A member that was just elected and has not applied what the leader before
//! it committed, for the tests of the calls that write there.

#![allow(clippy::expect_used)]

use std::sync::Arc;
use std::time::Duration;

use coordinode_core::txn::read_concern::ReadConcernLevel;
use coordinode_embed::replication::admission::Requested;
use coordinode_embed::replication::ingress::Statement;
use coordinode_embed::replication::{
    Founding, MemberOptions, PeerTimeouts, Peering, ReplicatedDatabase,
};
use coordinode_raft::read_fence::ReadPreference;
use coordinode_storage::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use coordinode_test_fixtures::{TestPki, alloc_port};

use super::namespace::Databases;

/// A group of two whose member 2 leads with its applies held at an entry of
/// member 1's leadership.
pub(crate) struct JustElected {
    former: ReplicatedDatabase,
    elected: ReplicatedDatabase,
    /// Dropping it lets the applies go on; `None` once they do.
    held: Option<tokio::sync::oneshot::Sender<()>>,
    _dirs: [tempfile::TempDir; 2],
}

impl JustElected {
    pub(crate) async fn open() -> Self {
        let pki = TestPki::new();
        let dirs = [(); 2].map(|()| tempfile::tempdir().expect("dir"));
        let ports = [alloc_port(), alloc_port()];
        let open = |id: u64, founding: Founding| {
            let at = usize::try_from(id - 1).expect("a small id");
            open_member(&pki, id, dirs[at].path(), ports[at], founding)
        };
        let former = open(1, Founding::Form { deployment: None }).await;
        let enrollment = former
            .enrollment(format!("127.0.0.1:{}", ports[0]))
            .expect("enrollment");
        // A joiner's open returns once the group has added it and it serves.
        let (elected, added) = tokio::join!(
            open(2, Founding::Join(enrollment)),
            former.add_learner(2, format!("127.0.0.1:{}", ports[1]), pki.identity(2)),
        );
        added.expect("add learner");
        former.promote(2).await.expect("promote");

        let mut group = Self {
            former,
            elected,
            held: None,
            _dirs: dirs,
        };
        group
            .elect_behind(&["CREATE (:Before {k: 0})", "CREATE (:Before {k: 1})"])
            .await;
        group
    }

    /// Run `writes` at member 1, which leads, with member 2's applies held at
    /// the first entry they make, and hand member 2 the lead.
    async fn elect_behind(&mut self, writes: &[&str]) {
        let node = self.elected.member().node();
        let (reached, held) = node.pause_apply_at(node.applied_index() + 1);
        for write in writes {
            self.former
                .execute(Statement::new(*write))
                .await
                .expect("a write of the first leader");
        }
        tokio::time::timeout(Duration::from_secs(60), reached)
            .await
            .expect("the applies stop in time")
            .expect("the applies stopped");
        self.former
            .transfer_leadership(2)
            .await
            .expect("hand the lead over");
        until("the member leads", || self.elected.leader() == Some(2)).await;
        self.held = Some(held);
    }

    /// Let the elected member apply what it held.
    pub(crate) fn let_apply(&mut self) {
        self.held = None;
    }

    /// Take the lead from the elected member and give it back in a later
    /// term, its applies held again at the first entry `writes` made between.
    pub(crate) async fn elect_again(&mut self, writes: &[&str]) {
        self.lose_the_lead().await;
        self.elect_behind(writes).await;
    }

    /// The elected member's databases, as a server gives them to its
    /// services.
    pub(crate) fn databases(&self) -> Databases {
        Databases::serving(
            Arc::clone(self.elected.member().served_database()),
            Arc::new(crate::client_access::ClientAccess::Trusted),
        )
        .with_node(Arc::clone(self.elected.member().node()))
    }

    /// What runs statements on the elected member, as a server serves them.
    pub(crate) fn executor(&self) -> super::statement::StatementExecutor {
        super::statement::StatementExecutor::new(Arc::clone(self.elected.database()))
            .with_raft_node(Arc::clone(self.elected.member().node()))
    }

    /// The elected member's database.
    pub(crate) fn database(&self) -> &Arc<parking_lot::RwLock<coordinode_embed::Database>> {
        self.elected.database()
    }

    /// Wait until the elected member's database can be locked for writing:
    /// no call keeps it.
    pub(crate) async fn database_is_free(&self) {
        until("the database is free while a call waits", || {
            self.elected.database().try_write().is_some()
        })
        .await;
    }

    /// Take the lead from the elected member, its applies still held.
    pub(crate) async fn lose_the_lead(&self) {
        self.elected
            .member()
            .node()
            .raft()
            .trigger()
            .transfer_leader(1)
            .await
            .expect("hand the lead back");
        until("the first member leads again", || {
            self.elected.leader() == Some(1)
        })
        .await;
    }

    /// Whether the catalog defines `label`, asked of the first member, which
    /// leads, once it has applied every entry committed before the call.
    pub(crate) async fn defines(&self, label: &str) -> bool {
        self.nodes_labelled(label).await;
        self.former
            .database()
            .read()
            .label_schemas()
            .expect("read the catalog")
            .iter()
            .any(|schema| schema.name == label)
    }

    /// Let the applies go on and stop both members once the first holds
    /// `label` on `nodes` nodes.
    pub(crate) async fn close(mut self, label: &str, nodes: usize) {
        self.let_apply();
        let found = self.nodes_labelled(label).await;
        assert_eq!(found, nodes, "nodes labelled {label}");
        self.elected.shutdown().await.expect("shutdown");
        self.former.shutdown().await.expect("shutdown");
    }

    /// How many nodes carry `label` at the first member, which leads.
    async fn nodes_labelled(&self, label: &str) -> usize {
        // Every write answered so far bounds the read. An ordinary one may
        // answer from a complete but older view: it could miss the node a
        // test wrote, and hide one that must not be there.
        let read = Statement {
            requested: Requested {
                read_concern: Some(ReadConcernLevel::Linearizable),
                read_preference: Some(ReadPreference::Primary),
                ..Requested::default()
            },
            ..Statement::new(format!("MATCH (n:{label}) RETURN n"))
        };
        let found = self.former.execute(read).await.expect("read at the leader");
        found.value.rows.len()
    }
}

/// Open member `id` on `port` with its store in `dir`.
pub(crate) fn open_member(
    pki: &TestPki,
    id: u64,
    dir: &std::path::Path,
    port: u16,
    founding: Founding,
) -> impl Future<Output = ReplicatedDatabase> + use<> {
    let mut options = MemberOptions::new(id);
    options.peering = Some(Peering {
        security: pki.context(id),
        advertise: format!("127.0.0.1:{port}"),
        founding,
        timeouts: PeerTimeouts::default(),
    });
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir,
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let listen = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    async move {
        ReplicatedDatabase::open(&config, options, Some(listen))
            .await
            .expect("open member")
    }
}

async fn until(what: &str, cond: impl Fn() -> bool) {
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    while !cond() {
        assert!(std::time::Instant::now() < deadline, "timed out: {what}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}
