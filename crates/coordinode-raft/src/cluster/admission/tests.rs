#![allow(clippy::expect_used, clippy::unwrap_used)]

use tonic_types::StatusExt;

use super::*;

fn spiffe(path: &str) -> MemberIdentity {
    MemberIdentity::Spiffe(format!("spiffe://cluster.test/{path}"))
}

fn member(node_id: u64, identity: Option<MemberIdentity>, voter: bool) -> ViewMember {
    ViewMember {
        node_id,
        node: MemberNode::new(format!("127.0.0.1:{}", 7000 + node_id), identity),
        voter,
    }
}

fn reason(status: &Status) -> String {
    status
        .get_details_error_info()
        .map(|info| info.reason)
        .unwrap_or_default()
}

/// `named` as a call carries it.
fn naming(named: &[u8]) -> MetadataMap {
    let mut metadata = MetadataMap::new();
    metadata.insert_bin(
        DEPLOYMENT_METADATA_KEY,
        tonic::metadata::MetadataValue::from_bytes(named),
    );
    metadata
}

/// Every operation that carries work between members.
const ORDINARY: [Operation; 6] = [
    Operation::Vote,
    Operation::Append,
    Operation::Snapshot,
    Operation::TransferLeader,
    Operation::Members,
    Operation::Service,
];

/// A member of the caller's layout and deployment is admitted by what it
/// writes, on every call; a deployment of its own is another's, and naming
/// none is naming none of ours.
#[test]
fn a_call_is_admitted_by_the_layout_and_deployment_it_names() {
    let (ours, theirs) = (DeploymentId([9; 16]), DeploymentId([7; 16]));
    let mut exchange = MetadataMap::new();
    write_exchange_deployment(&mut exchange, ours);
    let mut ordinary = MetadataMap::new();
    write_deployment(&mut ordinary, ours);
    let calls = ORDINARY.map(|op| (op, &ordinary)).into_iter();
    for (op, metadata) in calls.chain([(Operation::Exchange, &exchange)]) {
        check_deployment(metadata, ours, op).unwrap();
        for refused in [
            check_deployment(metadata, theirs, op),
            check_deployment(&MetadataMap::new(), ours, op),
        ] {
            let refused = refused.expect_err("another deployment, or none");
            assert_eq!(reason(&refused), OTHER_DEPLOYMENT, "{op:?}");
            assert_eq!(refused.code(), Code::PermissionDenied, "{op:?}");
        }
    }
}

/// What the builds before table rows were part of a commit write before their
/// deployment, at the numeric pair this build runs.
const BEFORE_TABLE_ROWS: &[u8] = b"IMP1";

/// A build naming its deployment alone, or after another layout, is refused
/// for its layout on every call but the version exchange, and by its
/// deployment nowhere: whose member it is changes nothing.
/// Bug prevented: two builds of one numeric pair, one of which records no
/// implication, or reads no table row in a log entry, replicated to each
/// other.
#[test]
fn a_build_of_another_layout_is_refused_whatever_deployment_it_names() {
    let ours = DeploymentId([9; 16]);
    let envelope = layout_and_deployment(ours);
    let before_table_rows = [BEFORE_TABLE_ROWS, ours.as_bytes()].concat();
    for op in ORDINARY {
        for named in [
            ours.as_bytes().as_slice(),
            [7; 16].as_slice(),
            &before_table_rows,
            &envelope[..19],
            &[envelope.as_slice(), &[0]].concat(),
            &ENTRY_LAYOUT,
            &[],
        ] {
            let refused = check_deployment(&naming(named), ours, op).expect_err("another layout");
            assert_eq!(reason(&refused), OTHER_LAYOUT, "{op:?} {named:?}");
            assert_eq!(refused.code(), Code::FailedPrecondition, "{op:?}");
        }
    }
    // The exchange keeps the form every build knows, and takes no other.
    check_deployment(&naming(ours.as_bytes()), ours, Operation::Exchange).unwrap();
    let refused = check_deployment(&naming(&envelope), ours, Operation::Exchange)
        .expect_err("no deployment in it");
    assert_eq!(reason(&refused), OTHER_DEPLOYMENT);
}

/// What the earlier builds do with the calls of this one: the first read the
/// value as a deployment of 16 bytes, the later ones look for their own layout
/// before it. Neither finds a deployment, whatever it is.
#[test]
fn an_earlier_build_finds_no_deployment_in_an_ordinary_call() {
    for id in [[9; 16], [0; 16]] {
        let named = layout_and_deployment(DeploymentId(id));
        assert_eq!(DeploymentId::from_slice(&named), None);
        assert_eq!(named.strip_prefix(BEFORE_TABLE_ROWS), None);
    }
}

/// An identity binds to the member that records it, with that member's
/// role; an identity no member records binds to none, and a member
/// without an identity is never matched.
#[test]
fn a_membership_binds_identities_to_members() {
    let view = MemberView {
        index: Some(4),
        members: vec![
            member(1, Some(spiffe("node/1")), true),
            member(2, Some(spiffe("node/2")), false),
            member(3, None, true),
        ],
    };
    assert_eq!(view.find(&spiffe("node/1")), Some((1, true)));
    assert_eq!(view.find(&spiffe("node/2")), Some((2, false)));
    assert_eq!(view.find(&spiffe("node/3")), None);
    // A prefix of a bound identity is another identity.
    assert_eq!(view.find(&spiffe("node")), None);
}

/// The members of another group are not taken for this group's, though both
/// groups are of one deployment and the answer is otherwise the same. Bug
/// prevented: only the deployment was checked, and a peer that is a member of
/// the other group alone was admitted to this one.
#[tokio::test(flavor = "multi_thread")]
async fn members_are_learnt_only_from_an_answer_of_their_own_group() {
    use coordinode_test_fixtures::TestPki;

    use crate::cluster::answering_peer::asking_one_that_answers;
    use crate::proto::replication::RaftPayload;
    use crate::storage::GroupPairs;

    const PEER: u64 = 2;
    let (own, deployment) = (GroupId::FORMING, DeploymentId([9; 16]));
    let told = MembersReply {
        deployment: Some(deployment),
        view: MemberView {
            index: Some(4),
            members: vec![member(PEER, Some(spiffe("node/2")), true)],
        },
    };
    let asked = async |group: u64| {
        let pki = TestPki::new();
        let answer = RaftPayload {
            data: rmp_serde::to_vec(&told).expect("encode"),
            group,
        };
        asking_one_that_answers(&pki, PEER, vec![answer], async |addr| {
            let (_applied, pairs) = tokio::sync::watch::channel(GroupPairs::from(Vec::new()));
            let pair = coordinode_core::version::VersionPair {
                engine: 1,
                host_epoch: 0,
            };
            let ask = Ask {
                group: own,
                deployment,
                known: None,
                connections: Arc::new(PeerConnections::new(pki.context(1))),
                gate: Arc::new(VersionGate::new(1, own, pair, pairs, Arc::default())),
            };
            let node = MemberNode::new(addr, Some(MemberIdentity::from(&pki.identity(PEER))));
            ask.ask_one(&member_target(&node).expect("an identity"))
                .await
        })
        .await
    };
    let taken = asked(own.raw()).await.expect("taken");
    assert_eq!(taken.index, Some(4));
    assert_eq!(taken.find(&spiffe("node/2")), Some((PEER, true)));

    let refused = asked(own.raw() + 1).await.err();
    assert!(
        refused
            .as_ref()
            .is_some_and(|why| why.contains("answered for group")),
        "{refused:?}"
    );
}

/// A call speaking for another member than the one its caller is bound
/// to is refused, naming why.
#[test]
fn a_call_speaks_only_for_its_own_member() {
    Admission::same_member(2, 2).expect("its own member");
    let refused = Admission::same_member(2, 3).expect_err("another member");
    assert_eq!(refused.code(), Code::PermissionDenied);
    assert_eq!(reason(&refused), WRONG_MEMBER);
}

/// Only a voter campaigns, leads or hands leadership over; any member
/// may exchange versions, ask who the members are, or use another peer
/// service.
#[test]
fn operations_that_need_a_voter() {
    for op in [
        Operation::Vote,
        Operation::Append,
        Operation::Snapshot,
        Operation::TransferLeader,
    ] {
        assert!(op.needs_voter(), "{op:?}");
    }
    for op in [Operation::Exchange, Operation::Members, Operation::Service] {
        assert!(!op.needs_voter(), "{op:?}");
    }
}
