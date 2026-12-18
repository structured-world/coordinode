use super::*;
use crate::storage::{LogId, Vote};

/// Node 1's report: leading under `vote`, its last apply an entry of
/// `applied`'s leadership.
fn report(
    vote: CommittedLeaderId,
    applied: CommittedLeaderId,
) -> openraft::RaftMetrics<TypeConfig> {
    let mut metrics = openraft::RaftMetrics::new_initial(1);
    metrics.state = openraft::ServerState::Leader;
    metrics.vote = Vote::new_committed(vote.term, vote.node_id);
    metrics.last_applied = Some(LogId::new(applied, 7));
    metrics
}

fn leader(term: u64, node: u64) -> CommittedLeaderId {
    CommittedLeaderId {
        term,
        node_id: node,
    }
}

/// A leader stamps only once it applied an entry of its own leadership, the
/// whole of it: the term and the node. Two nodes may each lead in one term,
/// one after the other, so an entry of the same term another node appended
/// says nothing of what this leadership's log holds before its own entries.
#[test]
fn a_leader_is_ready_only_after_an_apply_of_its_own_leadership() {
    assert_eq!(
        ready_leadership(&report(leader(3, 1), leader(3, 1))),
        Some(leader(3, 1)),
        "applied its own entry"
    );
    assert_eq!(
        ready_leadership(&report(leader(3, 1), leader(2, 1))),
        None,
        "only an earlier leadership's entry applied"
    );
    assert_eq!(
        ready_leadership(&report(leader(3, 1), leader(3, 2))),
        None,
        "another node's entry of the same term applied"
    );
}

/// The report itself must show this node leading under the vote it names,
/// running: a vote for another node, one not yet granted, or a stopped core
/// stamps nothing.
#[test]
fn a_leader_is_ready_only_while_it_runs_as_the_leader_its_vote_names() {
    let mut other = report(leader(3, 2), leader(3, 2));
    other.vote = Vote::new_committed(3, 2);
    assert_eq!(ready_leadership(&other), None, "the vote names node 2");

    let mut ungranted = report(leader(3, 1), leader(3, 1));
    ungranted.vote = Vote::new(3, 1);
    assert_eq!(ready_leadership(&ungranted), None, "not granted yet");

    let mut follower = report(leader(3, 1), leader(3, 1));
    follower.state = openraft::ServerState::Follower;
    assert_eq!(ready_leadership(&follower), None, "not leading");

    let mut stopped = report(leader(3, 1), leader(3, 1));
    stopped.running_state = Err(openraft::errors::Fatal::Stopped);
    assert_eq!(ready_leadership(&stopped), None, "its core stopped");
}
