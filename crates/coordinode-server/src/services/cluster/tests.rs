use std::time::Duration;

use coordinode_embed::replication::Founding;
use coordinode_test_fixtures::{TestPki, alloc_port};

use super::*;
use crate::services::just_elected::open_member;

/// A leader no quorum has confirmed lately, asked for its own graceful
/// decommission, does not remove itself while it still leads: with no voter
/// to hand over to, it refuses and changes nothing. A member that does not
/// lead names the one that does.
/// Bug prevented: leadership not confirmed at once was taken for none, and
/// the leader removed itself by a direct membership change, with no transfer.
#[tokio::test(flavor = "multi_thread")]
async fn an_unconfirmed_leader_does_not_remove_itself() {
    let decommission = |node_id| {
        Request::new(DecommissionNodeRequest {
            node_id,
            pruning: false,
            force: false,
            skip_confirmation: false,
        })
    };
    let scenario = async {
        let pki = TestPki::new();
        let dirs = [(); 3].map(|()| tempfile::tempdir().expect("dir"));
        let ports = [(); 3].map(|()| alloc_port());
        let first = Founding::Form { deployment: None };
        let leader = open_member(&pki, 1, dirs[0].path(), ports[0], first).await;
        let mut others = Vec::new();
        for (id, at) in [(2, 1), (3, 2)] {
            let enrollment = leader
                .enrollment(format!("127.0.0.1:{}", ports[0]))
                .expect("enrollment");
            let joining = Founding::Join(enrollment);
            let (member, added) = tokio::join!(
                open_member(&pki, id, dirs[at].path(), ports[at], joining),
                leader.add_learner(id, format!("127.0.0.1:{}", ports[at]), pki.identity(id)),
            );
            added.expect("add learner");
            leader.promote(id).await.expect("promote");
            others.push(member);
        }

        let follower = ClusterServiceImpl::new(Arc::clone(others[0].member().node()));
        while others[0].leader() != Some(1) {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let refused = follower
            .decommission_node(decommission(2))
            .await
            .expect_err("a follower makes no membership change");
        assert_eq!(refused.code(), tonic::Code::FailedPrecondition);
        assert!(refused.message().contains("node 1"), "{refused:?}");
        // It holds the node, whose store the shutdown below releases.
        drop(follower);

        // Nobody else stands for election, and no heartbeat renews the
        // leader's acknowledgements: it leads on, unconfirmed.
        for other in &others {
            other.member().node().raft().runtime_config().elect(false);
        }
        let node = leader.member().node();
        node.raft().runtime_config().heartbeat(false);
        while node.is_leader().await || node.find_transfer_target().is_some() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let refused = ClusterServiceImpl::new(Arc::clone(node))
            .decommission_node(decommission(1))
            .await
            .expect_err("a leader that has not handed over stays");
        assert_eq!(refused.code(), tonic::Code::Unavailable, "{refused:?}");
        assert_eq!(leader.leader(), Some(1), "it still leads");
        assert!(node.member_identity(1).is_some(), "it is still a member");

        node.raft().runtime_config().heartbeat(true);
        for other in others {
            other.shutdown().await.expect("shutdown");
        }
        leader.shutdown().await.expect("shutdown");
    };
    tokio::time::timeout(Duration::from_secs(90), scenario)
        .await
        .expect("the test ends in time");
}

fn status(matched_index: Option<u64>, lag_entries: u64) -> NodeReplicationStatus {
    NodeReplicationStatus {
        node_id: 2,
        role: NodeRole::Learner,
        matched_index,
        lag_entries,
        last_heartbeat_ago_ms: None,
    }
}

/// A member that has acknowledged nothing is down, whatever its lag: in a
/// young group the whole log is a few entries, which read as healthy.
#[test]
fn a_member_that_acknowledged_nothing_is_down() {
    assert_eq!(proto_state(&status(None, 3)), ProtoNodeState::Down as i32);
}

/// A member that answers is judged by how far behind it is.
#[test]
fn a_reached_member_is_judged_by_its_lag() {
    assert_eq!(
        proto_state(&status(Some(2), 0)),
        ProtoNodeState::Healthy as i32
    );
    assert_eq!(
        proto_state(&status(Some(2), 1_000)),
        ProtoNodeState::Healthy as i32
    );
    assert_eq!(
        proto_state(&status(Some(2), 1_001)),
        ProtoNodeState::Degraded as i32
    );
    assert_eq!(
        proto_state(&status(Some(2), 50_000)),
        ProtoNodeState::Degraded as i32
    );
    assert_eq!(
        proto_state(&status(Some(2), 50_001)),
        ProtoNodeState::Down as i32
    );
}
