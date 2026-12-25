//! MERGE and UPSERT beside commits their view does not hold: what they
//! create stays one node, and what they wait for is that node alone.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};

use coordinode_core::budget::{BudgetStop, CancelFlag};
use coordinode_core::graph::types::Value;
use coordinode_core::txn::proposal::{ProposalOutcome, ProposalPipeline, RaftProposal};
use coordinode_core::txn::read_concern::{ReadConcern, Readiness};
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_storage::engine::pending::EffectOwner;

use super::tests::{LogApplied, hold_in_flight, reader_and_other, sleeps_in_a_wait};
use super::*;

/// `seen` counts the matches of the node it creates.
pub(super) const MERGE: &str =
    "MERGE (u:User {email: 'a@x'}) ON CREATE SET u.seen = 0 ON MATCH SET u.seen = u.seen + 1";
pub(super) const UPSERT: &str = "UPSERT MATCH (u:User {email: 'a@x'}) \
     ON MATCH SET u.seen = u.seen + 1 \
     ON CREATE CREATE (u:User {email: 'a@x', seen: 0})";

/// How often each stored `User` was matched since it was created.
pub(super) fn seen(db: &Database) -> Vec<i64> {
    numbers(db, "MATCH (u:User) RETURN u.seen AS n")
}

/// The integers `query` returns as `n`, sorted.
fn numbers(db: &Database, query: &str) -> Vec<i64> {
    let mut numbers: Vec<i64> = run(db, query)
        .expect(query)
        .rows
        .iter()
        .map(|row| match row.get("n") {
            Some(Value::Int(n)) => Some(*n),
            _ => None,
        })
        .collect::<Option<_>>()
        .expect("a number in each row");
    numbers.sort_unstable();
    numbers
}

fn run(db: &Database, statement: &str) -> Result<CypherResult, DatabaseError> {
    db.execute_cypher_shared(statement, None, None, None, None)
}

fn open() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    (Database::open(dir.path()).expect("open"), dir)
}

fn sleeps() -> usize {
    CAUSAL_WAIT_SLEEPS.load(Ordering::SeqCst)
}

/// Whether `statement` ends within a time no working wait takes.
fn ends<T>(statement: &std::thread::ScopedJoinHandle<'_, T>) -> bool {
    let until = Instant::now() + Duration::from_secs(30);
    while !statement.is_finished() {
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// A statement run again waits for a view holding the node it missed and
/// for nothing later: it matches while a commit stamped above that node is
/// still in flight.
#[test]
fn a_statement_run_again_does_not_wait_for_a_later_commit() {
    for statement in [MERGE, UPSERT] {
        let (db, _dir) = open();
        let (_, below) = hold_in_flight(&db, EffectOwner::Shared);
        let first = run(&db, statement).expect("the first").commit_ts();
        let (later, above) = hold_in_flight(&db, EffectOwner::Shared);
        assert!(first < Some(later), "{first:?} is below {later}");

        let asleep = sleeps();
        let (outcome, waited, ended) = std::thread::scope(|scope| {
            let second = scope.spawn(|| run(&db, statement));
            let waited = sleeps_in_a_wait(&second, asleep);
            drop(below);
            let ended = ends(&second);
            drop(above);
            (second.join().expect("the second's thread"), waited, ended)
        });
        outcome.expect("the second");
        assert!(waited, "it waited for the commit below the node");
        assert!(ended, "it waited for {later}, above the node");
        assert_eq!(seen(&db), [1], "{statement}");
    }
}

/// A commit confined to another namespace holds up neither statement, and
/// the second finds the node of the first.
#[test]
fn a_commit_of_another_namespace_holds_up_no_find_or_create() {
    for statement in [MERGE, UPSERT] {
        let dir = tempfile::tempdir().expect("tempdir");
        let (db, reader, _, other) = reader_and_other(&dir);
        let (in_flight, held) = hold_in_flight(&db, EffectOwner::Namespace(other));
        let asleep = sleeps();
        let first = run(&reader, statement).expect("the first").commit_ts();
        run(&reader, statement).expect("the second");
        assert!(first > Some(in_flight), "{first:?} is above {in_flight}");
        assert_eq!(sleeps(), asleep, "neither waited");
        assert_eq!(seen(&reader), [1], "{statement}");
        drop(held);
    }
}

/// The wait for the missed node ends with the statement's deadline and with
/// its cancellation, each as itself, and leaves nothing behind: no second
/// node and no match counted.
#[test]
fn a_statement_stopped_waiting_for_the_node_it_missed_changes_nothing() {
    for statement in [MERGE, UPSERT] {
        let (db, _dir) = open();
        let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
        run(&db, statement).expect("the first");

        let timed = db.execute_cypher_shared_with(
            statement,
            None,
            None,
            &StatementOptions {
                deadline: Some(Instant::now() + Duration::from_millis(300)),
                ..StatementOptions::default()
            },
        );
        assert!(
            matches!(timed, Err(DatabaseError::Budget(BudgetStop::Deadline))),
            "{timed:?}"
        );

        let cancel = CancelFlag::new();
        let options = StatementOptions {
            cancel: Some(cancel.clone()),
            ..StatementOptions::default()
        };
        let asleep = sleeps();
        let (cancelled, waited) = std::thread::scope(|scope| {
            let second =
                scope.spawn(|| db.execute_cypher_shared_with(statement, None, None, &options));
            let waited = sleeps_in_a_wait(&second, asleep);
            cancel.cancel();
            (second.join().expect("the second's thread"), waited)
        });
        assert!(waited, "it was waiting when it was cancelled");
        assert!(
            matches!(cancelled, Err(DatabaseError::Budget(BudgetStop::Cancelled))),
            "{cancelled:?}"
        );
        drop(held);
        assert_eq!(seen(&db), [0], "{statement}");
        assert_eq!(db.engine().claim_registry().attempts(), 0, "nothing held");
    }
}

/// A statement that waits for nothing is told of the conflict at once.
#[test]
fn an_immediate_statement_missing_the_node_is_refused_without_a_wait() {
    let immediate = ReadConcern {
        readiness: Readiness::Immediate,
        ..ReadConcern::default()
    };
    for statement in [MERGE, UPSERT] {
        let (db, _dir) = open();
        let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
        run(&db, statement).expect("the first");
        let asleep = sleeps();
        let refused = db.execute_cypher_shared(statement, None, None, Some(&immediate), None);
        assert!(
            matches!(
                refused,
                Err(DatabaseError::TransactionConflict {
                    transaction: None,
                    ..
                })
            ),
            "{refused:?}"
        );
        assert_eq!(sleeps(), asleep, "it did not wait");
        drop(held);
        db.execute_cypher_shared(statement, None, None, Some(&immediate), None)
            .expect("run by the caller once the view holds the node");
        assert_eq!(seen(&db), [1], "{statement}");
    }
}

/// On a replicated member the commit missed is in a view only once the log's
/// closed bound passes it: the statement waits for that bound.
#[test]
fn a_member_runs_the_statement_again_once_its_log_covers_the_node() {
    for statement in [MERGE, UPSERT] {
        let (db, _dir) = open();
        db.engine().register_raft_fence(Arc::new(LogApplied));
        let closed = db.oracle.next().as_raw();
        db.engine()
            .raise_closure_frontier(closed, 1)
            .expect("the first closed bound");
        let first = run(&db, statement)
            .expect("the first")
            .commit_ts()
            .expect("its commit time");
        assert!(first >= closed, "{first} is past the closed bound {closed}");

        let asleep = sleeps();
        let (outcome, waited) = std::thread::scope(|scope| {
            let second = scope.spawn(|| run(&db, statement));
            let waited = sleeps_in_a_wait(&second, asleep);
            db.engine()
                .raise_closure_frontier(first + 1, 2)
                .expect("a bound past the node");
            (second.join().expect("the second's thread"), waited)
        });
        outcome.expect("the second");
        assert!(waited, "no view held the node before the bound passed it");
        let closed = db.oracle.next().as_raw();
        db.engine()
            .raise_closure_frontier(closed, 3)
            .expect("a bound past the match");
        assert_eq!(seen(&db), [1], "{statement}");
    }
}

/// Holds the first proposal back until told to go on; later ones pass.
struct HoldsFirst {
    inner: Arc<dyn ProposalPipeline>,
    proposals: AtomicUsize,
    arrived: parking_lot::Mutex<Sender<()>>,
    go_on: parking_lot::Mutex<Receiver<()>>,
}

impl HoldsFirst {
    /// Put in front of `db`'s pipeline: told when the first proposal is
    /// held, and what lets it go on.
    fn install(db: &mut Database) -> (Receiver<()>, Sender<()>) {
        let (arrived, held) = channel();
        let (release, go_on) = channel();
        db.pipeline = Arc::new(Self {
            inner: Arc::clone(&db.pipeline),
            proposals: AtomicUsize::new(0),
            arrived: parking_lot::Mutex::new(arrived),
            go_on: parking_lot::Mutex::new(go_on),
        });
        (held, release)
    }

    fn hold(&self) {
        if self.proposals.fetch_add(1, Ordering::SeqCst) == 0 {
            self.arrived.lock().send(()).expect("told of the proposal");
            self.go_on.lock().recv().expect("let go on");
        }
    }
}

impl ProposalPipeline for HoldsFirst {
    fn propose_and_wait(
        &self,
        proposal: &RaftProposal,
    ) -> Result<ProposalOutcome, coordinode_core::txn::proposal::ProposalError> {
        self.hold();
        self.inner.propose_and_wait(proposal)
    }

    fn propose_with_concern(
        &self,
        proposal: &RaftProposal,
        concern: &WriteConcern,
    ) -> Result<ProposalOutcome, coordinode_core::txn::proposal::ProposalError> {
        self.hold();
        self.inner.propose_with_concern(proposal, concern)
    }
}

/// Two UPSERTs of one key at once: the second reads before the first has
/// landed, waits for it at its commit, and matches its node. The key is the
/// pattern's, whatever order its properties are written in. An UPSERT of
/// another key, and one of the same key in another namespace, land while the
/// first is held.
#[test]
fn two_upserts_of_one_key_at_once_create_one_node_and_match_it() {
    const FIRST: &str = "UPSERT MATCH (u:User {email: 'a@x', tenant: 1}) \
         ON MATCH SET u.seen = u.seen + 1 \
         ON CREATE CREATE (u:User {email: 'a@x', tenant: 1, seen: 0})";
    const SECOND: &str = "UPSERT MATCH (u:User {tenant: 1, email: 'a@x'}) \
         ON MATCH SET u.seen = u.seen + 1 \
         ON CREATE CREATE (u:User {email: 'a@x', tenant: 1, seen: 0})";
    const OTHER_KEY: &str = "UPSERT MATCH (u:User {email: 'a@x', tenant: 2}) \
         ON MATCH SET u.seen = u.seen + 1 \
         ON CREATE CREATE (u:User {email: 'a@x', tenant: 2, seen: 10})";

    let dir = tempfile::tempdir().expect("tempdir");
    let mut db = Database::open(dir.path()).expect("open");
    db.engine().create_namespace("other").expect("create other");
    // Its label and property names are bound before a proposal is held.
    run(&db, "CREATE (:User {email: 'z', tenant: 0, seen: 100})").expect("seed");
    let (held, release) = HoldsFirst::install(&mut db);
    let other = db.session("other").expect("a session of other");
    let registry = Arc::clone(db.engine().claim_registry());

    let outcomes = std::thread::scope(|scope| {
        let first = scope.spawn(|| run(&db, FIRST));
        held.recv_timeout(Duration::from_secs(30))
            .expect("the first is held at its proposal");
        let second = scope.spawn(|| run(&db, SECOND));
        let until = Instant::now() + Duration::from_secs(30);
        while registry.waiting() == 0 && !second.is_finished() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        let waited = registry.waiting();
        let beside = scope.spawn(|| (run(&db, OTHER_KEY), run(&other, FIRST)));
        let passed = ends(&beside);
        release.send(()).expect("let the first go on");
        let (other_key, other_namespace) = beside.join().expect("the others' thread");
        other_key.expect("another key");
        other_namespace.expect("another namespace");
        first.join().expect("the first's thread").expect("first");
        second.join().expect("the second's thread").expect("second");
        (waited, passed)
    });
    assert_eq!(outcomes, (1, true), "(waiting for the key, others passed)");
    assert_eq!(
        seen(&db),
        [1, 10, 100],
        "one node of the key, matched once; the other key's and the seed"
    );
    assert_eq!(seen(&other), [0], "the other namespace's own node");
}

/// A node of the pattern that lands under an interactive transaction which
/// found none refuses its commit, whether it was created or became one of the
/// pattern by a write; a node that is none of it does not.
#[test]
fn a_transaction_that_missed_a_node_is_refused_at_commit() {
    for statement in [MERGE, UPSERT] {
        for (meanwhile, refused) in [
            ("CREATE (:User {email: 'a@x', seen: 0})", true),
            ("MATCH (u:User {email: 'b@x'}) SET u.email = 'a@x'", true),
            ("CREATE (:User {email: 'c@x', seen: 0})", false),
            ("CREATE (:Account {email: 'a@x', seen: 0})", false),
        ] {
            let (db, _dir) = open();
            run(&db, "CREATE (:User {email: 'b@x', seen: 0})").expect("seed");
            let id = db.begin_transaction().expect("begin");
            db.execute_in_transaction(id, statement, None)
                .expect("creates the node it did not find");
            run(&db, meanwhile).expect(meanwhile);
            let committed = db.commit_transaction(id);
            if refused {
                assert!(
                    matches!(
                        &committed,
                        Err(DatabaseError::TransactionConflict { transaction, .. })
                            if *transaction == Some(id)
                    ),
                    "{statement} beside {meanwhile}: {committed:?}"
                );
            } else {
                committed.expect(meanwhile);
            }
            let of_pattern = numbers(&db, "MATCH (u:User {email: 'a@x'}) RETURN u.seen AS n");
            assert_eq!(of_pattern.len(), 1, "{statement} beside {meanwhile}");
        }
    }
}

/// With an index answering the lookup the node missed is found by its entry.
/// A unique one refuses nothing either: the second statement matches the
/// holder of the value instead of reporting it taken.
#[test]
fn an_indexed_lookup_missing_the_node_matches_it_when_run_again() {
    for index in [
        "CREATE INDEX user_email ON :User(email)",
        "CREATE UNIQUE INDEX user_email ON :User(email)",
    ] {
        for statement in [MERGE, UPSERT] {
            let (db, _dir) = open();
            run(&db, index).expect(index);
            let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
            run(&db, statement).expect("the first");
            let asleep = sleeps();
            let (outcome, waited) = std::thread::scope(|scope| {
                let second = scope.spawn(|| run(&db, statement));
                let waited = sleeps_in_a_wait(&second, asleep);
                drop(held);
                (second.join().expect("the second's thread"), waited)
            });
            outcome.expect(index);
            assert!(waited, "{index}");
            assert_eq!(seen(&db), [1], "{statement} with {index}");
        }
    }
}

const UPSERT_LINK: &str = "UPSERT MATCH (a:User {email: 'a@x'})-[:KNOWS]->(b:User {email: 'b@x'}) \
     ON CREATE CREATE (a:User {email: 'a@x'})-[:KNOWS]->(b:User {email: 'b@x'})";

/// How many `User` nodes and `KNOWS` relationships there are.
fn users_and_links(db: &Database) -> (Vec<i64>, Vec<i64>) {
    (
        numbers(db, "MATCH (u:User) RETURN count(u) AS n"),
        numbers(db, "MATCH (:User)-[r:KNOWS]->(:User) RETURN count(r) AS n"),
    )
}

/// A MERGE of a relationship creates each endpoint it did not find, and an
/// UPSERT of one the whole path: missing what another one created, either
/// finds both ends and the relationship when it runs again.
#[test]
fn a_repeated_relationship_pattern_is_created_once() {
    const MERGE_LINK: &str = "MERGE (a:User {email: 'a@x'})-[:KNOWS]->(b:User {email: 'b@x'})";
    for statement in [MERGE_LINK, UPSERT_LINK] {
        let (db, _dir) = open();
        let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
        run(&db, statement).expect("the first");
        let asleep = sleeps();
        let (outcome, waited) = std::thread::scope(|scope| {
            let second = scope.spawn(|| run(&db, statement));
            let waited = sleeps_in_a_wait(&second, asleep);
            drop(held);
            (second.join().expect("the second's thread"), waited)
        });
        outcome.expect("the second");
        assert!(waited, "{statement}");
        assert_eq!(users_and_links(&db), (vec![2], vec![1]), "{statement}");
    }
}

/// An UPSERT of a path whose ends exist without it is refused by a new node
/// at an end, not by a write of the ones it saw there.
#[test]
fn a_write_of_a_known_end_does_not_refuse_an_upsert_of_a_path() {
    for (meanwhile, refused) in [
        ("MATCH (u:User {email: 'a@x'}) SET u.seen = 1", false),
        ("CREATE (:User {email: 'b@x'})", true),
    ] {
        let (db, _dir) = open();
        run(&db, "CREATE (:User {email: 'a@x'}), (:User {email: 'b@x'})").expect("seed");
        let id = db.begin_transaction().expect("begin");
        db.execute_in_transaction(id, UPSERT_LINK, None)
            .expect("creates the path it did not find");
        run(&db, meanwhile).expect(meanwhile);
        let committed = db.commit_transaction(id);
        if refused {
            assert!(
                matches!(
                    &committed,
                    Err(DatabaseError::TransactionConflict { transaction, .. })
                        if *transaction == Some(id)
                ),
                "{meanwhile}: {committed:?}"
            );
        } else {
            committed.expect(meanwhile);
        }
    }
}
