use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use super::*;
use crate::member::MemberNode;
use crate::storage::{CommittedLeaderId, LogId, Vote};

/// Node 1 leading by a committed vote in a group of `configs`, its log ending
/// at 51 and applied through `applied`.
fn leading(configs: &[&[u64]], applied: Option<u64>) -> openraft::RaftMetrics<TypeConfig> {
    let term = CommittedLeaderId {
        term: 3,
        node_id: 1,
    };
    let voters: Vec<BTreeSet<u64>> = configs
        .iter()
        .map(|ids| ids.iter().copied().collect())
        .collect();
    let nodes: BTreeMap<u64, MemberNode> = voters
        .iter()
        .flatten()
        .map(|id| (*id, MemberNode::default()))
        .collect();
    let membership = openraft::Membership::new(voters, nodes).expect("a valid membership");
    let mut metrics = openraft::RaftMetrics::new_initial(1);
    metrics.membership_config = Arc::new(openraft::StoredMembership::new(
        Some(LogId::new(term, 1)),
        membership,
    ));
    metrics.state = openraft::ServerState::Leader;
    metrics.vote = Vote::new_committed(term.term, term.node_id);
    metrics.last_log_index = Some(51);
    metrics.last_applied = applied.map(|index| LogId::new(term, index));
    metrics
}

/// Each thing a group's only voter can lack is told from the others, and it is
/// ready with the last entry applied, not one before.
#[test]
fn what_the_only_voter_lacks_is_told_apart() {
    let missing = openraft::RaftMetrics::new_initial(1);
    assert_eq!(lacks(&missing, 1), Some(NotReady::MembershipMissing));

    let mut follower = leading(&[&[1]], Some(51));
    follower.state = openraft::ServerState::Candidate;
    assert_eq!(lacks(&follower, 1), Some(NotReady::LeadershipUnconfirmed));

    let mut uncommitted = leading(&[&[1]], Some(51));
    uncommitted.vote = Vote::new(3, 1);
    assert_eq!(
        lacks(&uncommitted, 1),
        Some(NotReady::LeadershipUnconfirmed)
    );

    for applied in [None, Some(50)] {
        assert_eq!(
            lacks(&leading(&[&[1]], applied), 1),
            Some(NotReady::LogUnapplied {
                applied,
                last_log: 51
            })
        );
    }
    assert_eq!(lacks(&leading(&[&[1]], Some(51)), 1), None);
}

/// A group with other voters is not waited for, whatever this node has reached
/// in it: its leader is elected without the open.
#[test]
fn a_group_of_several_is_not_waited_for() {
    for configs in [&[&[1, 2, 3][..]][..], &[&[2]], &[&[1, 2], &[1, 2, 3]]] {
        let mut metrics = leading(configs, None);
        metrics.state = openraft::ServerState::Follower;
        assert_eq!(lacks(&metrics, 1), None, "{configs:?}");
        assert!(!is_sole_voter(&metrics, 1), "{configs:?}");
    }
}

/// Members with peers, which form their own groups on real stores.
#[cfg(feature = "test-faults")]
mod forming {
    use coordinode_storage::engine::core::StorageEngine;
    use coordinode_test_fixtures::{TestPki, alloc_port, member_engine_at};

    use openraft::rt::watch::WatchReceiver;

    use super::super::super::{DeploymentId, Enrollment, NodeOptions, RaftNode};
    use super::*;
    use crate::storage::ApplyPause;

    /// Opens member `id` on `engine` as the one its group forms around, or as
    /// what the store already records it to be.
    async fn form(
        (id, engine): (u64, Arc<StorageEngine>),
        pki: &TestPki,
        ready_within: Duration,
    ) -> Result<RaftNode, RaftNodeError> {
        let options = NodeOptions {
            connections: Some(pki.connections(id)),
            sole_voter_ready_timeout: ready_within,
            ..Default::default()
        };
        let address = format!("http://127.0.0.1:{}", alloc_port());
        RaftNode::open_cluster_embedded_with_options(id, engine, address, options)
            .await
            .map(|(node, _handler)| node)
    }

    /// Drops `engine` once the node that ran on it holds it no more, so its
    /// directory opens again.
    async fn close(engine: Arc<StorageEngine>) {
        let alone = async {
            while Arc::strong_count(&engine) > 1 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        };
        tokio::time::timeout(Duration::from_secs(30), alone)
            .await
            .expect("the node lets go of the store");
    }

    /// A member with peers that forms its group is held to the same one time
    /// and tells the same causes as one without: it leads, and its log is not
    /// applied. The next open of its store finds it whole and founds the
    /// deployment.
    #[tokio::test]
    async fn one_out_of_time_tells_what_it_lacked() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pki = TestPki::new();
        let engine = member_engine_at(dir.path());
        let (reached, release) = ApplyPause::at_term_of_next_opened();
        let given = Duration::from_secs(60);
        let opening = form((1, Arc::clone(&engine)), &pki, given);
        tokio::pin!(opening);
        tokio::select! {
            ended = &mut opening => {
                panic!("the open ended before the entry of its term: {:?}", ended.map(|_| ()));
            }
            held = reached => held.expect("the entry that opens its term"),
        }
        // The time runs out only now that the apply is held, however long the
        // host took to get there: a paused clock goes on by itself to the next
        // timer once nothing else is left to do.
        tokio::time::pause();
        let refused = opening.await.map(|_| ());
        tokio::time::resume();
        assert!(
            matches!(
                refused,
                Err(RaftNodeError::NotReady {
                    waited,
                    cause: NotReady::LogUnapplied { .. }
                }) if waited == given
            ),
            "{refused:?}"
        );

        release.send(()).expect("the apply still waits");
        close(engine).await;
        let engine = member_engine_at(dir.path());
        let node = form((1, engine), &pki, DEFAULT_SOLE_VOTER_READY_TIMEOUT)
            .await
            .expect("the store opens again");
        assert!(node.is_leader().await);
        assert!(node.deployment().is_some(), "the deployment is founded");
        node.shutdown().await.expect("shutdown");
    }

    /// The only voter of a group whose deployment is recorded is waited for
    /// when it opens again just as when it formed the group: the open stays
    /// pending while the member is behind its log, and returns it leading, in
    /// the same deployment.
    /// Bug prevented: only an open that had the deployment still to record
    /// waited, and the others returned a member that refused its first writes.
    #[tokio::test(flavor = "multi_thread")]
    async fn one_in_a_recorded_deployment_is_waited_for_too() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pki = TestPki::new();
        let engine = member_engine_at(dir.path());
        let node = form(
            (1, Arc::clone(&engine)),
            &pki,
            DEFAULT_SOLE_VOTER_READY_TIMEOUT,
        )
        .await
        .expect("the group forms");
        let deployment = node.deployment();
        assert!(deployment.is_some(), "the deployment is founded");
        node.shutdown().await.expect("shutdown");
        drop(node);
        close(engine).await;

        assert_waited_for(1, dir.path(), &pki, deployment).await;
    }

    /// A member that joined a group and was left its only voter, the others
    /// removed, is waited for as one that formed it is.
    #[tokio::test(flavor = "multi_thread")]
    async fn one_left_alone_in_the_group_it_joined_is_waited_for_too() {
        let (first, second) = (
            tempfile::tempdir().expect("tempdir"),
            tempfile::tempdir().expect("tempdir"),
        );
        let pki = TestPki::new();
        let (port, joined_port) = (alloc_port(), alloc_port());
        let founder = RaftNode::open_cluster(
            1,
            member_engine_at(first.path()),
            format!("127.0.0.1:{port}").parse().expect("addr"),
            format!("http://127.0.0.1:{port}"),
            pki.connections(1),
        )
        .await
        .expect("the group forms");
        let deployment = founder.deployment();
        let engine = member_engine_at(second.path());
        let member = RaftNode::open_joining(
            2,
            Arc::clone(&engine),
            format!("127.0.0.1:{joined_port}").parse().expect("addr"),
            pki.connections(2),
            Enrollment {
                deployment: deployment.expect("the deployment is founded"),
                authorities: vec![pki.target(1, format!("127.0.0.1:{port}"))],
            },
        )
        .await
        .expect("open the new member");
        let address = format!("http://127.0.0.1:{joined_port}");
        founder
            .add_node(2, address, pki.identity(2))
            .await
            .expect("add it");
        founder.promote_to_voter(2).await.expect("it votes");
        founder.transfer_leadership_to(2).await.expect("it leads");
        member
            .decommission_node(1, false, true)
            .await
            .expect("remove the founder");
        founder.shutdown().await.expect("shutdown the founder");
        member.shutdown().await.expect("shutdown the member");
        drop(member);
        close(engine).await;

        assert_waited_for(2, second.path(), &pki, deployment).await;
    }

    /// Opens member `id` again on the store in `dir`, holds it one entry behind
    /// its log and checks that the open stays pending until it catches up,
    /// then returns it leading in `deployment`.
    async fn assert_waited_for(
        id: u64,
        dir: &std::path::Path,
        pki: &TestPki,
        deployment: Option<DeploymentId>,
    ) {
        let engine = member_engine_at(dir);
        let (reached, release) = ApplyPause::at_term_of_next_opened();
        let opening = form((id, engine), pki, Duration::from_secs(60));
        tokio::pin!(opening);
        let held = async {
            reached.await.expect("the entry that opens its term");
            tokio::time::sleep(Duration::from_millis(300)).await;
        };
        tokio::select! {
            ended = &mut opening => {
                let of = |node: RaftNode| node.raft().metrics().borrow_watched().to_string();
                panic!("the open ended before the member was ready: {:?}", ended.map(of));
            }
            () = held => {}
        }
        release.send(()).expect("the apply still waits");
        let node = opening.await.expect("the member is ready");
        assert!(node.is_leader().await);
        assert_eq!(node.deployment(), deployment);
        node.shutdown().await.expect("shutdown");
    }
}
