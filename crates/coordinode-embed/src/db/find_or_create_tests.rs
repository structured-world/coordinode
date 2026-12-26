//! MERGE and UPSERT beside commits their view does not hold: what they
//! create stays one node, and what they wait for is that node alone.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::time::{Duration, Instant};

use coordinode_core::budget::{BudgetStop, CancelFlag};
use coordinode_core::graph::types::Value;
use coordinode_core::txn::proposal::{ProposalOutcome, ProposalPipeline, RaftProposal};
use coordinode_core::txn::read_concern::{ReadConcern, Readiness};
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_storage::engine::pending::EffectOwner;

use super::tests::{LogApplied, hold_in_flight, reader_and_other, sleeps_in_a_wait};
use super::{CAUSAL_WAIT_SLEEPS, CypherResult, Database, DatabaseError, StatementOptions};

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

/// As [`run`], ended by its deadline should it never end by itself: a scope
/// joins its threads, whatever the test has concluded.
fn run_in_time(db: &Database, statement: &str) -> Result<CypherResult, DatabaseError> {
    let options = StatementOptions {
        deadline: Some(Instant::now() + Duration::from_secs(60)),
        ..StatementOptions::default()
    };
    db.execute_cypher_shared_with(statement, None, None, &options)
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
    /// held, and what lets it go on, dropped if not used. Whatever else
    /// writes, a session of a namespace opened first among it, comes before.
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
    // Its first open writes the catalog of its namespace.
    let other = db.session("other").expect("a session of other");
    let (held, release) = HoldsFirst::install(&mut db);
    let registry = Arc::clone(db.engine().claim_registry());

    let outcomes = std::thread::scope(|scope| {
        // Dropped with a failed expectation, before the threads are joined.
        let release = release;
        let first = scope.spawn(|| run_in_time(&db, FIRST));
        held.recv_timeout(Duration::from_secs(30))
            .expect("the first is held at its proposal");
        let second = scope.spawn(|| run_in_time(&db, SECOND));
        let until = Instant::now() + Duration::from_secs(30);
        while registry.waiting() == 0 && !second.is_finished() && Instant::now() < until {
            std::thread::sleep(Duration::from_millis(1));
        }
        let waited = registry.waiting();
        let beside = scope.spawn(|| (run_in_time(&db, OTHER_KEY), run_in_time(&other, FIRST)));
        let passed = ends(&beside);
        release.send(()).expect("let the first go on");
        let (other_key, other_namespace) = beside.join().expect("the others' thread");
        other_key.expect("another key");
        other_namespace.expect("another namespace");
        first.join().expect("the first's thread").expect("first");
        second.join().expect("the second's thread").expect("second");
        (waited, passed)
    });
    assert_eq!(
        seen(&db),
        [1, 10, 100],
        "one node of the key, matched once; the other key's and the seed"
    );
    assert_eq!(seen(&other), [0], "the other namespace's own node");
    assert_eq!(outcomes, (1, true), "(waiting for the key, others passed)");
}

/// Two UPSERTs run side by side wait for each other exactly when they ask for
/// the same: a list in another order is another value, while a MAP is one
/// whatever order its fields are written in, and a path is one from
/// whichever end it is written. The one that waited matches what the first
/// created.
#[test]
fn upserts_side_by_side_wait_only_for_an_equal_pattern() {
    const TAGS: [&str; 2] = [
        "UPSERT MATCH (u:User {tags: [1, 2]}) ON MATCH SET u.seen = u.seen + 1 \
         ON CREATE CREATE (u:User {tags: [1, 2], seen: 0})",
        "UPSERT MATCH (u:User {tags: [2, 1]}) ON MATCH SET u.seen = u.seen + 1 \
         ON CREATE CREATE (u:User {tags: [2, 1], seen: 0})",
    ];
    const PLACE: [&str; 2] = [
        "UPSERT MATCH (u:User {place: {city: 'x', zip: 1}}) ON MATCH SET u.seen = u.seen + 1 \
         ON CREATE CREATE (u:User {place: {city: 'x', zip: 1}, seen: 0})",
        "UPSERT MATCH (u:User {place: {zip: 1, city: 'x'}}) ON MATCH SET u.seen = u.seen + 1 \
         ON CREATE CREATE (u:User {place: {zip: 1, city: 'x'}, seen: 0})",
    ];
    const PATH: [&str; 2] = [
        "UPSERT MATCH (u:User)-[:KNOWS]->(g:Group) ON MATCH SET u.seen = u.seen + 1 \
         ON CREATE CREATE (u:User {seen: 0})-[:KNOWS]->(g:Group)",
        "UPSERT MATCH (g:Group)<-[:KNOWS]-(u:User) ON MATCH SET u.seen = u.seen + 1 \
         ON CREATE CREATE (u:User {seen: 0})-[:KNOWS]->(g:Group)",
    ];
    for ([first, second], waits, stored) in [
        (TAGS, 0, vec![0, 0]),
        (PLACE, 1, vec![1]),
        (PATH, 1, vec![1]),
    ] {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut db = Database::open(dir.path()).expect("open");
        // Every name is bound before a proposal is held.
        run(
            &db,
            "CREATE (:User {tags: [0], place: {city: 'z'}, seen: 0})-[:KNOWS]->(:Group)",
        )
        .expect("seed");
        run(&db, "MATCH (n) DETACH DELETE n").expect("only the names stay");
        let (held, release) = HoldsFirst::install(&mut db);
        let registry = Arc::clone(db.engine().claim_registry());
        let waited = std::thread::scope(|scope| {
            let release = release;
            let one = scope.spawn(|| run_in_time(&db, first));
            held.recv_timeout(Duration::from_secs(30))
                .expect("the first is held at its proposal");
            let other = scope.spawn(|| run_in_time(&db, second));
            let until = Instant::now() + Duration::from_secs(30);
            while registry.waiting() == 0 && !other.is_finished() && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(1));
            }
            let waited = registry.waiting();
            release.send(()).expect("let the first go on");
            one.join().expect("the first's thread").expect(first);
            other.join().expect("the second's thread").expect(second);
            waited
        });
        assert_eq!(seen(&db), stored, "{second} beside {first}");
        assert_eq!(waited, waits, "{second} beside {first}");
    }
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

/// Run `statement` once more while a commit below what it has to find is in
/// flight: it waits for that commit and then succeeds.
fn run_again_beside(
    db: &Database,
    statement: &str,
    held: coordinode_storage::engine::pending::Admission<'_>,
) {
    let asleep = sleeps();
    let (outcome, waited) = std::thread::scope(|scope| {
        let again = scope.spawn(|| run(db, statement));
        let waited = sleeps_in_a_wait(&again, asleep);
        drop(held);
        (again.join().expect("the statement's thread"), waited)
    });
    outcome.expect(statement);
    assert!(waited, "no view held the match before: {statement}");
}

const UPSERT_PATH: &str = "UPSERT MATCH (a:A)-[:R]->(b:B) \
     ON MATCH SET a.seen = a.seen + 1 \
     ON CREATE CREATE (a:A {seen: 0})-[:R]->(b:B)";

/// The `seen` of each `A`, and how many `B` and `R` there are.
fn path_stored(db: &Database) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    (
        numbers(db, "MATCH (a:A) RETURN a.seen AS n"),
        numbers(db, "MATCH (b:B) RETURN count(b) AS n"),
        numbers(db, "MATCH (:A)-[r:R]->(:B) RETURN count(r) AS n"),
    )
}

/// A path whose ends ask for nothing but a label is found again as one: the
/// second UPSERT creates no other ends and no other relationship.
#[test]
fn a_repeated_upsert_of_a_path_without_properties_creates_it_once() {
    let (db, _dir) = open();
    let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
    run(&db, UPSERT_PATH).expect("the first");
    run_again_beside(&db, UPSERT_PATH, held);
    assert_eq!(path_stored(&db), (vec![1], vec![1], vec![1]));
}

/// Both ends stand in the view and only the relationship between them is
/// past it: the UPSERT matches the path, once, and creates no ends.
#[test]
fn an_upsert_of_a_path_finds_a_relationship_past_its_view() {
    let (db, _dir) = open();
    run(&db, "CREATE (:A {seen: 0}), (:B)").expect("the ends");
    let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
    run(&db, "MATCH (a:A), (b:B) CREATE (a)-[:R]->(b)").expect("the relationship");
    run_again_beside(&db, UPSERT_PATH, held);
    assert_eq!(path_stored(&db), (vec![1], vec![1], vec![1]));
}

/// A MERGE between nodes it has in hand creates their relationship once.
/// Adding it twice leaves one all the same, so what tells is the trigger of
/// its creation, which runs once, and the branch the second MERGE takes.
#[test]
fn a_repeated_merge_between_bound_nodes_creates_the_relationship_once() {
    const MERGE_BOUND: &str = "MATCH (a:A), (b:B) MERGE (a)-[r:R]->(b) \
         ON CREATE SET r.branch = 1 ON MATCH SET r.branch = 2";
    let (db, _dir) = open();
    run(
        &db,
        "CREATE TRIGGER made ON [:R] CREATE BEFORE COMMIT EXECUTE CREATE (l:Made {n: 1})",
    )
    .expect("the trigger");
    run(&db, "CREATE (:A), (:B)").expect("the ends");
    let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
    run(&db, MERGE_BOUND).expect("the first");
    run_again_beside(&db, MERGE_BOUND, held);
    assert_eq!(numbers(&db, "MATCH (l:Made) RETURN l.n AS n"), [1]);
    assert_eq!(
        numbers(&db, "MATCH (:A)-[r:R]->(:B) RETURN r.branch AS n"),
        [2]
    );
}

/// A value that is another one each time it is computed is computed once: the
/// node MERGE creates is the one it looked for and returns.
#[test]
fn a_merge_by_a_computed_value_stores_the_value_it_returns() {
    let (db, _dir) = open();
    let of = |statement: &str| {
        let result = run(&db, statement).expect(statement);
        assert_eq!(result.rows.len(), 1, "{statement}");
        result.rows[0].get("key").cloned()
    };
    let returned = of("MERGE (u:User {key: randomUUID()}) RETURN u.key AS key");
    assert!(matches!(returned, Some(Value::String(_))), "{returned:?}");
    assert_eq!(of("MATCH (u:User) RETURN u.key AS key"), returned);
}

/// While a unique index is being built, the value of the node an UPSERT
/// missed is held by that very node: the statement runs again and matches
/// it. A value held by a node that is none of its pattern is a violation and
/// is reported as one, with no wait.
#[test]
fn an_upsert_during_a_unique_build_matches_the_node_it_missed() {
    const OTHER: &str = "UPSERT MATCH (u:User {name: 'n'}) \
         ON CREATE CREATE (u:User {name: 'n', email: 'a@x', seen: 0})";
    let (db, _dir) = open();
    let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
    run(&db, UPSERT).expect("the first");
    let older = db.begin_transaction().expect("begin");
    std::thread::scope(|scope| {
        let built = scope.spawn(|| run(&db, "CREATE UNIQUE INDEX user_email ON :User(email)"));
        let until = Instant::now() + Duration::from_secs(30);
        while !db.index_build_status().expect("inspect").iter().any(|s| {
            s.phase == Some(coordinode_query::index::BuildPhase::AwaitingOlderTransactions)
        }) {
            assert!(!built.is_finished(), "the build waits for `older`");
            assert!(Instant::now() < until, "the build never waited");
            std::thread::sleep(Duration::from_millis(1));
        }
        run_again_beside(&db, UPSERT, held);
        let asleep = sleeps();
        let refused = run(&db, OTHER);
        assert!(
            matches!(refused, Err(DatabaseError::UniqueViolation { .. })),
            "{refused:?}"
        );
        assert_eq!(sleeps(), asleep, "it did not wait");
        db.rollback_transaction(older).expect("end it");
        built.join().expect("the build's thread").expect("built");
    });
    assert_eq!(seen(&db), [1]);
}

/// A row of a columnar table lands as it is made, so a statement that wrote
/// one is not run again by the server: it would write the row once more. The
/// conflict goes to the caller, and does not say that nothing was applied.
#[test]
fn a_statement_that_landed_columnar_rows_is_not_run_again() {
    const WITH_TRADE: &str = "UPSERT MATCH (u:User {email: 'a@x'}) \
         ON CREATE CREATE (u:User {email: 'a@x', seen: 0}), (t:Trade {qty: 1})";
    let (db, _dir) = open();
    run(&db, "CREATE TABLE Trade (qty INT) STORAGE COLUMNAR").expect("the table");
    let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
    run(&db, WITH_TRADE).expect("the first");
    let asleep = sleeps();
    let refused = run(&db, WITH_TRADE).expect_err("refused");
    assert!(
        matches!(
            refused,
            DatabaseError::TransactionConflict {
                transaction: None,
                ..
            }
        ),
        "{refused:?}"
    );
    let told = refused.to_string();
    assert!(!told.to_lowercase().contains("nothing"), "{told}");
    assert!(told.contains("STORAGE COLUMNAR tables stay"), "{told}");
    assert_eq!(sleeps(), asleep, "it did not wait to run again");
    drop(held);
    assert_eq!(seen(&db), [0], "one node, matched by nobody");
    assert_eq!(
        numbers(&db, "MATCH (t:Trade) RETURN t.qty AS n"),
        [1, 1],
        "the row of each run"
    );
}

/// A conflict over a key says the same of the rows that landed, of a
/// statement by itself and of a transaction refused at its commit, and gives
/// no advice that goes against it. Without such rows it says nothing of them.
#[test]
fn a_conflict_over_a_key_tells_of_the_columnar_rows_that_stay() {
    const COUNT: &str = "MATCH (u:User) SET u.seen = u.seen + 1";
    const COUNT_AND_TRADE: &str =
        "MATCH (u:User) SET u.seen = u.seen + 1 CREATE (t:Trade {qty: 1})";
    let assert_told = |refused: &DatabaseError, stay: bool| {
        assert!(
            matches!(refused, DatabaseError::TransactionConflict { message, .. }
                if message.contains("was also written by")),
            "{refused:?}"
        );
        let told = refused.to_string();
        assert!(!told.to_lowercase().contains("nothing"), "{told}");
        assert!(!told.contains("retry"), "{told}");
        assert_eq!(
            told.contains("STORAGE COLUMNAR tables stay"),
            stay,
            "{told}"
        );
    };
    let open = || {
        let (db, dir) = open();
        run(&db, "CREATE TABLE Trade (qty INT) STORAGE COLUMNAR").expect("the table");
        run(&db, "CREATE (:User {email: 'a@x', seen: 0})").expect("the node");
        (Arc::new(db), dir)
    };

    for (statement, trades) in [(COUNT_AND_TRADE, &[1][..]), (COUNT, &[])] {
        let (db, _dir) = open();
        let id = db.begin_transaction().expect("begin");
        db.execute_in_transaction(id, statement, None)
            .expect("the statement");
        run(&db, COUNT).expect("the one beside it");
        let refused = db.commit_transaction(id).expect_err("refused");
        assert_told(&refused, !trades.is_empty());
        assert_eq!(seen(&db), [1], "the one beside it alone");
        assert_eq!(numbers(&db, "MATCH (t:Trade) RETURN t.qty AS n"), trades);
    }

    // By itself, with the other commit between its view and its reads.
    let (db, _dir) = open();
    let beside = Arc::downgrade(&db);
    db.engine().set_snapshot_pinned_hook(Some(Box::new(move || {
        let db = beside.upgrade().expect("open");
        std::thread::scope(|scope| {
            let other = scope.spawn(|| run(&db, COUNT));
            other
                .join()
                .expect("its thread")
                .expect("the one beside it");
        });
    })));
    let refused = run(&db, COUNT_AND_TRADE).expect_err("not run again");
    assert_told(&refused, true);
    assert_eq!(seen(&db), [1]);
    assert_eq!(numbers(&db, "MATCH (t:Trade) RETURN t.qty AS n"), [1]);
}

/// An UPSERT that found no path is refused exactly when a MATCH of the same
/// pattern, run after the commit beside it, finds one: a way there and back
/// over one relationship is no path of two, a relationship to another node is
/// no loop, and the rest of the pattern goes by the same rules.
#[test]
fn an_upsert_of_a_path_is_refused_by_what_a_match_finds() {
    const LINK: &str = "MATCH (a:A {n: 1}), (b:A {n: 2}) CREATE (a)-[:R]->(b)";
    const TOUCH: &str = "MATCH (a:A {n: 1}), (b:A {n: 2}) CREATE (a)-[:R]->(b) SET a.seen = 1";
    const BACK: &str = "MATCH (a:A {n: 1}), (b:A {n: 2}) CREATE (a)-[:R]->(b), (b)-[:R]->(a)";
    const LOOP: &str = "MATCH (a:A {n: 1}) CREATE (a)-[:R]->(a)";
    const ONWARD: &str = "MATCH (a:A {n: 1}), (b:A {n: 2}) \
         CREATE (a)-[:R]->(b), (b)-[:R]->(:A {n: 3})";
    for (pattern, finds) in [
        ("(a:A)-[:R*2..2]-(b:A)", [false, false, true, false, true]),
        ("(a:A)-[:R*1..2]-(b:A)", [true, true, true, true, true]),
        (
            "(a:A)-[:R]-(b:A)-[:R]-(c:A)",
            [false, false, true, false, true],
        ),
        ("(a:A)-[:R]->(a)", [false, false, false, true, false]),
        ("(a:A)-[:R*2..3]->(a)", [false, false, true, false, false]),
        (
            "(a:A)-[:R]->(b:A {n: 2})-[:R]->(a)",
            [false, false, true, false, false],
        ),
    ] {
        for (meanwhile, found) in [LINK, TOUCH, BACK, LOOP, ONWARD].into_iter().zip(finds) {
            let (db, _dir) = open();
            run(&db, "CREATE (:A {n: 1}), (:A {n: 2})").expect("the ends");
            let id = db.begin_transaction().expect("begin");
            let upsert = format!("UPSERT MATCH {pattern} ON CREATE CREATE (:Made {{n: 1}})");
            db.execute_in_transaction(id, &upsert, None).expect(&upsert);
            run(&db, meanwhile).expect(meanwhile);
            let matches = numbers(&db, &format!("MATCH {pattern} RETURN count(*) AS n"));
            assert_eq!(matches != [0], found, "MATCH {pattern} after {meanwhile}");
            let rows = numbers(&db, &format!("MATCH {pattern} RETURN a.n AS n"));
            assert_eq!(matches, [rows.len() as i64], "MATCH {pattern}, its rows");
            let committed = db.commit_transaction(id);
            assert_eq!(
                matches!(&committed, Err(DatabaseError::TransactionConflict { .. })),
                found,
                "{pattern} beside {meanwhile}: {committed:?}"
            );
            assert_eq!(committed.is_err(), found, "{pattern}: {committed:?}");
        }
    }
}

/// A property a pattern asks for by another value of the match, or for being
/// NULL, goes by the values of the match committed beside: one that holds
/// others refuses nothing.
#[test]
fn an_upsert_asking_by_the_match_itself_goes_by_its_values() {
    const SEED: &str = "CREATE (:A {n: 1, m: 2}), (:B {n: 1}), (:B {n: 2, k: 0})";
    const LINK: &str = "MATCH (a:A), (b:B {n: 1}) CREATE (a)-[:R {w: 1}]->(b)";
    const LINK_OTHER: &str = "MATCH (a:A), (b:B {n: 2}) CREATE (a)-[:R {w: 1}]->(b)";
    const LINK_BOTH: &str = "MATCH (a:A), (b:B) CREATE (a)-[:R {w: 2}]->(b)";
    const TOUCH: &str = "MATCH (a:A) SET a.m = 3";
    const EVEN: &str = "MATCH (a:A) SET a.m = 1";
    for (pattern, finds) in [
        (
            "(a:A)-[:R]->(b:B {n: a.n})",
            [true, false, true, false, false],
        ),
        (
            "(a:A)-[:R]->(b:B {n: a.n + 1})",
            [false, true, true, false, false],
        ),
        (
            "(a:A)-[r:R]->(b:B {n: r.w})",
            [true, false, true, false, false],
        ),
        (
            "(a:A)-[:R {w: a.m}]->(b:B {n: a.n})",
            [false, false, true, false, false],
        ),
        (
            "(a:A)-[:R]->(b:B {k: null})",
            [true, false, true, false, false],
        ),
        (
            "(a:A)-[:R {w: null}]->(b:B)",
            [false, false, false, false, false],
        ),
        ("(a:A {n: a.m})", [false, false, false, false, true]),
        // A name with a dot of its own is not the property of another.
        (
            "(`a.b`:A)-[:R]->(c:B {n: `a.b`.n})",
            [true, false, true, false, false],
        ),
        (
            "(a:A)-[:R]->(b:B {n: size(labels(a))})",
            [true, false, true, false, false],
        ),
        (
            "(a:A)-[:R]->(b:B {n: size(labels(a)) + 1})",
            [false, true, true, false, false],
        ),
        (
            "(a:A)-[r:R]->(b:B {n: size(type(r)) + 1})",
            [false, true, true, false, false],
        ),
        // A walk binds its variable to the last relationship crossed.
        (
            "(a:A)-[r:R*1..2]->(b:B {n: r.w})",
            [true, false, true, false, false],
        ),
    ] {
        let writes = [LINK, LINK_OTHER, LINK_BOTH, TOUCH, EVEN];
        for (meanwhile, found) in writes.into_iter().zip(finds) {
            let (db, _dir) = open();
            run(&db, SEED).expect("the nodes");
            let id = db.begin_transaction().expect("begin");
            let upsert = format!("UPSERT MATCH {pattern} ON CREATE CREATE (:Made {{n: 1}})");
            db.execute_in_transaction(id, &upsert, None).expect(&upsert);
            run(&db, meanwhile).expect(meanwhile);
            let matches = numbers(&db, &format!("MATCH {pattern} RETURN count(*) AS n"));
            assert_eq!(matches != [0], found, "MATCH {pattern} after {meanwhile}");
            let committed = db.commit_transaction(id);
            assert_eq!(
                matches!(&committed, Err(DatabaseError::TransactionConflict { .. })),
                found,
                "{pattern} beside {meanwhile}: {committed:?}"
            );
            assert_eq!(committed.is_err(), found, "{pattern}: {committed:?}");
        }
    }
}

/// An UPSERT of a path whose ends exist without it is refused by the
/// relationship between them alone, or by a whole other path of the pattern;
/// not by a write of an end it saw, by another node that could be an end, nor
/// by a relationship of another type or the other way round.
#[test]
fn only_a_match_of_the_path_refuses_an_upsert_of_it() {
    // Neither type is known before: a first use is no match of the path.
    const SEED: &str = "CREATE (:User {email: 'a@x'}), (:User {email: 'b@x'})";
    const ENDS: &str = "MATCH (a:User {email: 'a@x'}), (b:User {email: 'b@x'})";
    for (meanwhile, refused) in [
        ("MATCH (u:User {email: 'a@x'}) SET u.seen = 1", false),
        ("CREATE (:User {email: 'b@x'})", false),
        (&*format!("{ENDS} CREATE (a)-[:LIKES]->(b)"), false),
        (&*format!("{ENDS} CREATE (b)-[:KNOWS]->(a)"), false),
        (&*format!("{ENDS} CREATE (a)-[:KNOWS]->(b)"), true),
        (
            "CREATE (:User {email: 'a@x'})-[:KNOWS]->(:User {email: 'b@x'})",
            true,
        ),
    ] {
        let (db, _dir) = open();
        run(&db, SEED).expect("seed");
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
