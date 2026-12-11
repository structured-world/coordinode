use std::sync::Arc;

use coordinode_core::access::{AccessRefusal, MissingRight, NamespaceRole, PrincipalId};
use coordinode_core::txn::command::{ActingContext, Principal};
use coordinode_core::txn::operation::{IssuerId, OperationOutcome};
use coordinode_core::txn::proposal::{
    AccessChange, GranteeName, ProposalError, ProposalId, ProposalOutcome, ProposalPipeline,
    RaftProposal,
};
use coordinode_core::txn::timestamp::Timestamp;

use crate::Database;
use crate::db::{DatabaseError, StatementOptions};
use crate::operation::Resolve;

fn open() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    (db, dir)
}

fn id(subject: &str) -> PrincipalId {
    PrincipalId::new(subject, "idp").expect("a valid principal")
}

fn acting(subject: &str) -> ActingContext {
    ActingContext::Principal(Principal {
        subject: Arc::from(subject),
        trust_scope: Arc::from("idp"),
        namespace: Arc::from("default"),
    })
}

/// `result` is the refusal of `subject` for `issuer`, the one answer to a
/// foreign, ownerless or missing issuer alike.
fn refused<T: std::fmt::Debug>(result: Result<T, DatabaseError>, subject: &str, issuer: IssuerId) {
    match result {
        Err(DatabaseError::AccessRefused(AccessRefusal { principal, missing })) => {
            assert_eq!(principal, id(subject));
            assert_eq!(missing, MissingRight::Issuer(issuer));
        }
        other => panic!("expected {subject} refused for the issuer, got {other:?}"),
    }
}

/// An issuer belongs to the principal whose enrollment created it. Another
/// principal in the same process is refused every control action on it,
/// with nothing changed and no outcome told: re-enrollment, resume, lookup,
/// exclusion, acknowledgement, retirement, and a write carrying one of its
/// descriptors. The owner keeps using it throughout.
#[test]
fn a_foreign_principal_reaches_nothing_of_an_issuer() {
    let (db, _dir) = open();
    for subject in ["alice", "bob"] {
        db.change_access(
            &ActingContext::Trusted,
            AccessChange::Grant {
                namespace: "default".into(),
                grantee: GranteeName::Principal(id(subject)),
                role: NamespaceRole::Writer,
            },
        )
        .expect("grant writer");
    }
    let issuer = IssuerId([0x7a; 16]);
    let enrolled = db
        .enroll_issuer_as(&acting("alice"), issuer)
        .expect("alice enrolls");
    let written = enrolled.next().expect("a descriptor");
    db.execute_cypher_shared_with(
        "CREATE (:Owned {k: 1})",
        None,
        None,
        &StatementOptions {
            actor: Some(acting("alice")),
            operation: Some(written),
            ..StatementOptions::default()
        },
    )
    .expect("alice writes under her operation");
    let pending = enrolled.next().expect("a second descriptor");

    let bob = acting("bob");
    refused(db.enroll_issuer_as(&bob, issuer), "bob", issuer);
    refused(
        db.resume_issuer_as(&bob, issuer, enrolled.incarnation(), 1),
        "bob",
        issuer,
    );
    refused(
        db.resolve_operation_as(&bob, &written, Resolve::Lookup),
        "bob",
        issuer,
    );
    refused(
        db.resolve_operation_as(&bob, &pending, Resolve::Exclude),
        "bob",
        issuer,
    );
    refused(db.acknowledge_operation_as(&bob, &written), "bob", issuer);
    refused(db.retire_operations_as(&bob, &pending), "bob", issuer);
    refused(
        db.execute_cypher_shared_with(
            "CREATE (:Stolen {k: 1})",
            None,
            None,
            &StatementOptions {
                actor: Some(bob.clone()),
                operation: Some(pending),
                ..StatementOptions::default()
            },
        ),
        "bob",
        issuer,
    );

    // Nothing of it changed: alice's incarnation stays open, her pending
    // operation stays unresolved and the committed one stays committed.
    let alice = acting("alice");
    assert_eq!(
        db.resolve_operation_as(&alice, &pending, Resolve::Lookup)
            .expect("alice looks it up"),
        OperationOutcome::Unknown,
        "bob's exclusion did not exclude it"
    );
    assert!(matches!(
        db.resolve_operation_as(&alice, &written, Resolve::Lookup)
            .expect("alice looks it up"),
        OperationOutcome::Committed { .. }
    ));
    let resumed = db
        .resume_issuer_as(&alice, issuer, enrolled.incarnation(), 1)
        .expect("alice resumes her open incarnation");
    assert_eq!(resumed.incarnation(), enrolled.incarnation());
    let stolen = db
        .execute_cypher_shared("MATCH (s:Stolen) RETURN s", None, None, None, None)
        .expect("count")
        .rows;
    assert!(
        stolen.is_empty(),
        "bob's write under alice's operation did nothing"
    );
}

/// An issuer the explicitly trusted host enrolled belongs to no principal,
/// whatever its operations' state: a principal, even one holding the rights
/// a write needs, reaches nothing of a committed, an unresolved or a retired
/// operation of it, cannot claim it by enrolling it first, and its attempts
/// change nothing, so an unresolved operation stays unresolved rather than
/// becoming aborted. An issuer never enrolled is refused the same way. The
/// host keeps every outcome and settles them itself.
#[test]
fn an_ownerless_issuer_is_the_hosts_alone() {
    let (db, _dir) = open();
    db.change_access(
        &ActingContext::Trusted,
        AccessChange::Grant {
            namespace: "default".into(),
            grantee: GranteeName::Principal(id("alice")),
            role: NamespaceRole::Writer,
        },
    )
    .expect("grant writer");
    let issuer = IssuerId([0x7b; 16]);
    let enrolled = db.enroll_issuer(issuer).expect("the host enrolls");
    let retired = enrolled.next().expect("a descriptor");
    let committed = enrolled.next().expect("a second");
    let unresolved = enrolled.next().expect("a third");
    db.execute_cypher_shared_with(
        "CREATE (:Hosted {k: 1})",
        None,
        None,
        &StatementOptions {
            operation: Some(committed),
            ..StatementOptions::default()
        },
    )
    .expect("the host writes under its operation");
    db.retire_operations(&committed)
        .expect("the host retires the operation below it");

    let alice = acting("alice");
    refused(db.enroll_issuer_as(&alice, issuer), "alice", issuer);
    for op in [&retired, &committed, &unresolved] {
        refused(
            db.resolve_operation_as(&alice, op, Resolve::Lookup),
            "alice",
            issuer,
        );
    }
    refused(
        db.resolve_operation_as(&alice, &unresolved, Resolve::Exclude),
        "alice",
        issuer,
    );
    refused(
        db.retire_operations_as(&alice, &unresolved),
        "alice",
        issuer,
    );
    refused(
        db.execute_cypher_shared_with(
            "CREATE (:Claimed {k: 1})",
            None,
            None,
            &StatementOptions {
                actor: Some(alice.clone()),
                operation: Some(unresolved),
                ..StatementOptions::default()
            },
        ),
        "alice",
        issuer,
    );
    let never = IssuerId([0x7c; 16]);
    refused(db.resume_issuer_as(&alice, never, 1, 1), "alice", never);

    let lookup = |op| {
        db.resolve_operation(op, Resolve::Lookup)
            .expect("the host looks it up")
    };
    assert_eq!(lookup(&retired), OperationOutcome::Retired);
    assert!(matches!(
        lookup(&committed),
        OperationOutcome::Committed { .. }
    ));
    assert_eq!(
        lookup(&unresolved),
        OperationOutcome::Unknown,
        "alice's exclusion did not settle it"
    );
    assert_eq!(
        db.resolve_operation(&unresolved, Resolve::Exclude)
            .expect("the host excludes it"),
        OperationOutcome::Aborted
    );
    db.enroll_issuer(issuer).expect("the host enrolls it again");
}

/// Grants, a role's holder and an issuer's owner are records of the store,
/// not of the process: after a restart the owner still reaches its issuer,
/// another principal is still refused it, and the grants and the holder are
/// what they were.
#[test]
fn ownership_and_grants_survive_a_restart() {
    let dir = tempfile::tempdir().expect("tempdir");
    let issuer = IssuerId([0x5c; 16]);
    let written = {
        let db = Database::open(dir.path()).expect("open");
        for subject in ["alice", "bob"] {
            db.change_access(
                &ActingContext::Trusted,
                AccessChange::Grant {
                    namespace: "default".into(),
                    grantee: GranteeName::Principal(id(subject)),
                    role: NamespaceRole::Writer,
                },
            )
            .expect("grant writer");
        }
        db.execute_cypher_shared(
            "CREATE ROLE coordinator IN NAMESPACE default \
             EXCLUSIVE AMONG (PRINCIPAL 'alice' IN 'idp', PRINCIPAL 'bob' IN 'idp') \
             HELD BY PRINCIPAL 'alice' IN 'idp'",
            None,
            None,
            None,
            None,
        )
        .expect("the host creates the role");
        let enrolled = db
            .enroll_issuer_as(&acting("alice"), issuer)
            .expect("alice enrolls");
        let written = enrolled.next().expect("a descriptor");
        db.execute_cypher_shared_with(
            "CREATE (:Owned {k: 1})",
            None,
            None,
            &StatementOptions {
                actor: Some(acting("alice")),
                operation: Some(written),
                ..StatementOptions::default()
            },
        )
        .expect("alice writes under her operation");
        written
    };

    let db = Database::open(dir.path()).expect("reopen");
    assert!(matches!(
        db.resolve_operation_as(&acting("alice"), &written, Resolve::Lookup)
            .expect("the owner looks it up"),
        OperationOutcome::Committed { .. }
    ));
    refused(
        db.resolve_operation_as(&acting("bob"), &written, Resolve::Lookup),
        "bob",
        issuer,
    );
    let grants = db
        .namespace_grants(&ActingContext::Trusted, "default")
        .expect("read grants");
    for subject in ["alice", "bob"] {
        assert!(
            grants.iter().any(|g| {
                g.grantee == GranteeName::Principal(id(subject)) && g.role == NamespaceRole::Writer
            }),
            "{subject}'s grant survived: {grants:?}"
        );
    }
    let role = db
        .role(&ActingContext::Trusted, "default", "coordinator")
        .expect("read")
        .expect("the role");
    assert_eq!(role.holders, vec![id("alice")]);
}

/// A pipeline that leaves the next `behind` proposals out, as the log leaves
/// out a catalog change ordered below a later one, and hands the rest to the
/// store's own; it records each proposal's id and commit timestamp.
struct Behind {
    inner: Arc<dyn ProposalPipeline>,
    behind: parking_lot::Mutex<usize>,
    seen: parking_lot::Mutex<Vec<(ProposalId, Timestamp)>>,
}

impl Behind {
    fn install(db: &mut Database, behind: usize) -> Arc<Self> {
        let pipeline = Arc::new(Self {
            inner: Arc::clone(&db.pipeline),
            behind: parking_lot::Mutex::new(behind),
            seen: parking_lot::Mutex::new(Vec::new()),
        });
        db.pipeline = Arc::clone(&pipeline) as Arc<dyn ProposalPipeline>;
        pipeline
    }
}

impl ProposalPipeline for Behind {
    fn propose_and_wait(&self, proposal: &RaftProposal) -> Result<ProposalOutcome, ProposalError> {
        self.seen.lock().push((proposal.id, proposal.commit_ts));
        let mut behind = self.behind.lock();
        if *behind > 0 {
            *behind -= 1;
            return Err(ProposalError::CatalogBehind);
        }
        drop(behind);
        self.inner.propose_and_wait(proposal)
    }
}

/// A catalog change the log left out for its order is proposed again, each
/// time as a new proposal at a later timestamp, until it applies: the drop
/// named by the caller takes effect and the caller is told it did.
#[test]
fn a_catalog_change_left_behind_is_proposed_again_until_it_applies() {
    let (mut db, _dir) = open();
    db.create_namespace("x").expect("create");
    let pipeline = Behind::install(&mut db, 2);
    db.drop_namespace("x").expect("the drop applies at last");
    assert!(
        db.namespaces()
            .expect("list")
            .iter()
            .any(|n| n.name == "x" && n.dropping),
        "x is not dropping"
    );
    let seen = pipeline.seen.lock().clone();
    assert_eq!(seen.len(), 3, "two refusals and the proposal that applied");
    for pair in seen.windows(2) {
        assert_ne!(pair[0].0, pair[1].0, "a proposal id reused");
        assert!(pair[0].1 < pair[1].1, "a timestamp not above the last");
    }
}

/// A catalog change left out for its order is not proposed again once the
/// statement's budget is spent: a cancelled statement's drop stops with the
/// cancellation after the one refusal, and the namespace stays live.
#[test]
fn a_catalog_change_left_behind_stops_with_its_statements_budget() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};

    let (mut db, _dir) = open();
    db.create_namespace("x").expect("create");
    let pipeline = Behind::install(&mut db, usize::MAX);
    let cancel = CancelFlag::new();
    let budget = QueryBudget::new(u64::MAX).with_cancel(cancel.clone());
    cancel.cancel();
    let dropped = db.drop_namespace_as(None, "x", Some(&budget));
    assert!(
        matches!(dropped, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
        "{dropped:?}"
    );
    assert_eq!(
        pipeline.seen.lock().len(),
        1,
        "proposed again past its budget"
    );
    assert!(
        db.namespaces()
            .expect("list")
            .iter()
            .any(|n| n.name == "x" && !n.dropping),
        "x is not live"
    );
}
