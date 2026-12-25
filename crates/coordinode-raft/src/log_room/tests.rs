use std::collections::BTreeSet;

use coordinode_core::txn::proposal::{Mutation, PartitionId, ProposalId, RaftProposal};
use coordinode_core::txn::timestamp::Timestamp;
use coordinode_storage::engine::scope::store_unit;
use openraft::entry::RaftEntry as _;

use super::*;
use crate::storage::{CommittedLeaderId, LogStore, Request};

fn id(index: u64) -> LogId {
    let leader = CommittedLeaderId {
        term: u64::MAX,
        node_id: u64::MAX,
    };
    LogId::new(leader, index)
}

/// A proposal of `mutations` puts of `value` bytes each.
fn proposal(raw: u64, mutations: usize, value: usize) -> RaftProposal {
    RaftProposal {
        id: ProposalId::from_raw(u64::MAX - raw),
        mutations: store_unit((0..mutations).map(|n| Mutation::Put {
            partition: PartitionId::Node,
            key: format!("node:1:{n}").into_bytes(),
            value: vec![7; value],
        })),
        commit_ts: Timestamp::from_raw(u64::MAX),
        start_ts: Timestamp::from_raw(u64::MAX - 1),
        bypass_rate_limiter: false,
    }
}

/// What the record of `entry` takes in a segment.
fn recorded(entry: &Entry) -> u64 {
    let payload = LogStore::entry_to_oplog(entry).unwrap().encode().unwrap();
    // The length before it, at its longest, and the checksum after it.
    payload.len() as u64 + 10 + 4
}

/// The bytes room is reserved by are never fewer than the record takes, with
/// every number at its longest, for one proposal or a batch.
/// Bug prevented: a record larger than its room meets the limit in the
/// append.
#[test]
fn a_record_fits_the_bytes_its_room_is_reserved_by() {
    for (proposals, mutations, value) in [
        (1, 0, 0),
        (1, 1, 0),
        (1, 1, 70_000),
        (1, 300, 10),
        (64, 1, 1),
        (3, 20, 5_000),
    ] {
        let batch: Vec<_> = (0..proposals)
            .map(|raw| proposal(raw, mutations, value))
            .collect();
        let most: u64 = batch.iter().map(|p| proposal_bytes(p).unwrap()).sum();
        let mut request = Request::batch(batch);
        request.closed_below = u64::MAX;
        let taken = recorded(&Entry::new_normal(id(u64::MAX), request));
        assert!(
            taken <= most,
            "{proposals} of {mutations} x {value}: {taken} > {most}"
        );
    }
    let members: BTreeSet<u64> = (0..100).map(|n| u64::MAX - n).collect();
    let membership = openraft::Membership::new_with_defaults(vec![members], []);
    for entry in [
        Entry::new_blank(id(u64::MAX)),
        Entry::new_membership(id(u64::MAX), membership),
        Entry::new_normal(id(u64::MAX), Request::closing(u64::MAX)),
    ] {
        let (taken, most) = (recorded(&entry), bare_entry_bytes(&entry).unwrap());
        assert!(taken <= most, "{entry:?}: {taken} > {most}");
    }
}

/// An entry writes its proposals, or itself when it carries none.
#[test]
fn an_entry_without_proposals_is_named_by_its_index() {
    let batch = Request::batch(vec![proposal(1, 1, 1), proposal(2, 1, 1)]);
    let named: Vec<_> = writes(&Entry::new_normal(id(7), batch)).collect();
    assert_eq!(
        named,
        [1, 2].map(|raw| LogWrite::Proposal(ProposalId::from_raw(u64::MAX - raw)))
    );
    let blank: Vec<_> = writes(&Entry::new_blank(id(7))).collect();
    assert_eq!(blank, [LogWrite::Entry(7)]);
}
