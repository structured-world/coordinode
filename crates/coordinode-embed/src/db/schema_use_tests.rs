//! A definition and what comes after it, beside a commit still in flight
//! below: the view a statement reads stays under that commit, so an answer
//! that the definition is in force is given once a view holds it.

use std::sync::atomic::Ordering;
use std::thread::ScopedJoinHandle;
use std::time::{Duration, Instant};

use coordinode_core::budget::{BudgetStop, CancelFlag};
use coordinode_core::schema::definition::{EdgeTypeSchema, PropertyDef, PropertyType};
use coordinode_core::txn::read_concern::ReadConcern;
use coordinode_query::executor::runner::CatalogObject;
use coordinode_storage::engine::pending::EffectOwner;

use super::package::{EdgeTypeDeclaration, Intent, Readiness, SchemaPackage};
use super::tests::{hold_in_flight, reader_and_other, sleeps_in_a_wait};
use super::{
    CAUSAL_WAIT_SLEEPS, CommitOptions, CypherResult, Database, DatabaseError, StatementOptions,
};

fn open() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    (Database::open(dir.path()).expect("open"), dir)
}

fn run(db: &Database, statement: &str) -> Result<CypherResult, DatabaseError> {
    db.execute_cypher_shared(statement, None, None, None, None)
}

fn sleeps() -> usize {
    CAUSAL_WAIT_SLEEPS.load(Ordering::SeqCst)
}

fn cites(property: &str) -> EdgeTypeSchema {
    let mut schema = EdgeTypeSchema::new("CITES");
    schema.add_property(PropertyDef::new(property, PropertyType::Int));
    schema
}

/// What `define` answers, begun while a commit is in flight. It must sleep
/// until that commit lands: an answer before that is reported as a failure
/// of `what`.
fn answered_once_it_lands<T: Send>(
    db: &Database,
    what: &str,
    define: impl FnOnce() -> T + Send,
) -> T {
    let (_, held) = hold_in_flight(db, EffectOwner::Shared);
    let asleep = sleeps();
    std::thread::scope(|scope| {
        let defining: ScopedJoinHandle<'_, T> = scope.spawn(define);
        let waits = sleeps_in_a_wait(&defining, asleep);
        drop(held);
        let answer = defining.join().expect("the caller's thread");
        assert!(waits, "{what} answered before the commit landed");
        answer
    })
}

/// The next statement of a caller told of a definition writes under it, by
/// itself or in a transaction, for a label and for an edge type. The wait is
/// the definition's: the write after it waits for nothing.
/// Bug prevented: the write read the catalog as it was before the definition
/// and was refused for it at its commit, with nobody else changing anything.
#[test]
fn a_definition_answered_is_there_for_the_next_statement() {
    for (define, write, count) in [
        (
            "CREATE NODE TYPE Note WITH (text: STRING)",
            "CREATE (:Note {text: 'a'})",
            "MATCH (n:Note) RETURN count(n) AS n",
        ),
        (
            "CREATE EDGE TYPE CITES WITH (page: INT)",
            "CREATE (:A)-[:CITES {page: 1}]->(:B)",
            "MATCH ()-[r:CITES]->() RETURN count(r) AS n",
        ),
    ] {
        for in_transaction in [false, true] {
            let (db, _dir) = open();
            answered_once_it_lands(&db, define, || run(&db, define)).expect(define);

            let asleep = sleeps();
            if in_transaction {
                let tx = db.begin_transaction().expect("begin");
                db.execute_in_transaction(tx, write, None).expect(write);
                db.commit_transaction(tx).expect(write);
            } else {
                run(&db, write).expect(write);
            }
            assert_eq!(sleeps(), asleep, "{write} waited");
            let stored = run(&db, count).expect(count).rows;
            assert_eq!(
                stored[0].get("n"),
                Some(&coordinode_core::graph::types::Value::Int(1)),
                "{write}, in a transaction: {in_transaction}"
            );
        }
    }
}

/// A second definition of an edge type, made while no view shows the first,
/// is answered that the type exists, and a replacement made after the first
/// was answered takes the next revision.
/// Bug prevented: the second read the type as undefined and was answered a
/// write conflict, which tells its caller to try again.
#[test]
fn an_edge_type_is_changed_from_its_latest_definition() {
    let (db, _dir) = open();
    let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
    let (first, again) = std::thread::scope(|scope| {
        let asleep = sleeps();
        let first = scope.spawn(|| db.define_edge_type(cites("page")));
        // Published, and not answered while the other is in flight.
        let waits = sleeps_in_a_wait(&first, asleep);
        let asleep = sleeps();
        let again = scope.spawn(|| db.define_edge_type(cites("line")));
        let again_waits = sleeps_in_a_wait(&again, asleep);
        drop(held);
        let answers = (
            first.join().expect("the first's thread"),
            again.join().expect("the second's thread"),
        );
        assert!(waits, "the first answered before the commit landed");
        assert!(!again_waits, "a refusal waits for no view");
        answers
    });
    assert_eq!(first.expect("the first"), 1);
    assert!(
        matches!(
            &again,
            Err(DatabaseError::CatalogObjectExists {
                object: CatalogObject::EdgeType,
                ..
            })
        ),
        "{again:?}"
    );

    let replaced = db.create_edge_type_schema(cites("line"));
    assert_eq!(replaced.expect("the replacement"), 2);
    let stored = db.edge_type_schemas().expect("the definitions");
    assert_eq!(stored.len(), 1);
    assert_eq!(stored[0].schema_revision, 2);
    assert!(stored[0].get_property("line").is_some(), "{stored:?}");
}

/// A commit confined to another namespace holds up no definition and no
/// statement after it.
#[test]
fn a_commit_of_another_namespace_holds_up_no_definition() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (db, here, _, other) = reader_and_other(&dir);
    let (_, held) = hold_in_flight(&db, EffectOwner::Namespace(other));
    let asleep = sleeps();
    run(&here, "CREATE NODE TYPE Note WITH (text: STRING)").expect("the definition");
    run(&here, "CREATE (:Note {text: 'a'})").expect("the write");
    assert_eq!(sleeps(), asleep, "neither waited");
    drop(held);
}

/// A statement whose time ends, or that is cancelled, while its published
/// definition waits for a view says so and leaves the definition.
#[test]
fn a_definition_outlasts_the_caller_that_stopped_waiting_for_it() {
    for ends in [BudgetStop::Cancelled, BudgetStop::Deadline] {
        let (db, _dir) = open();
        let cancel = CancelFlag::new();
        let options = StatementOptions {
            cancel: Some(cancel.clone()),
            deadline: (ends == BudgetStop::Deadline)
                .then(|| Instant::now() + Duration::from_secs(2)),
            ..Default::default()
        };
        let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
        let answered = std::thread::scope(|scope| {
            let asleep = sleeps();
            let defining = scope.spawn(|| {
                let define = "CREATE EDGE TYPE CITES WITH (page: INT)";
                db.execute_cypher_shared_with(define, None, None, &options)
            });
            sleeps_in_a_wait(&defining, asleep);
            if ends == BudgetStop::Cancelled {
                cancel.cancel();
            }
            // Ended by its own budget: the other commit is still in flight.
            defining.join().expect("the caller's thread")
        });
        assert!(
            matches!(&answered, Err(DatabaseError::Budget(stop)) if *stop == ends),
            "{ends:?}: {answered:?}"
        );
        drop(held);
        let stored = db.edge_type_schemas().expect("the definitions");
        assert_eq!(stored.len(), 1, "{ends:?}: the definition stands");
    }
}

/// A statement that waits for nothing answers beside the commit in flight,
/// and its receipt tells that the definition is not to be read yet.
#[test]
fn an_immediate_definition_is_answered_with_its_receipt() {
    let (db, _dir) = open();
    let immediate = |after_ts, level| StatementOptions {
        read_concern: Some(ReadConcern {
            level,
            after_ts,
            readiness: coordinode_core::txn::read_concern::Readiness::Immediate,
            ..Default::default()
        }),
        ..Default::default()
    };
    let level = coordinode_core::txn::read_concern::ReadConcernLevel::Majority;
    let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
    let asleep = sleeps();
    let define = "CREATE NODE TYPE Note WITH (text: STRING)";
    let answered = db
        .execute_cypher_shared_with(define, None, None, &immediate(None, level))
        .expect(define);
    let commit_ts = answered.write_stats.commit_ts.expect("it committed");
    let read = "MATCH (n:Note) RETURN n";
    let bounded = immediate(Some(commit_ts), level);
    let refused = db.execute_cypher_shared_with(read, None, None, &bounded);
    assert_eq!(sleeps(), asleep, "neither waited");
    drop(held);
    assert!(
        matches!(&refused, Err(DatabaseError::ReadNotReady { requested, .. }) if *requested == commit_ts),
        "{refused:?}"
    );
}

/// A constraint its proof puts in force above a commit in flight, admitted
/// after the constraint's own: the statement names the activation and is
/// answered once a view holds it, with a receipt that covers it. One that
/// waits for nothing is answered at once, and its receipt does not cover the
/// activation, which nobody told the caller it can use. Asked for again beside another commit in flight, the
/// constraint is read in the statement's own view and nothing is waited for.
#[test]
fn a_constraint_activated_later_is_answered_by_its_activation() {
    use std::sync::mpsc::channel;

    let define =
        "CREATE CONSTRAINT note_text IF NOT EXISTS FOR (n:Note) REQUIRE n.text IS NOT NULL";
    for waits_for in [
        coordinode_core::txn::read_concern::Readiness::Await,
        coordinode_core::txn::read_concern::Readiness::Immediate,
    ] {
        let (db, _dir) = open();
        let options = StatementOptions {
            read_concern: Some(ReadConcern {
                readiness: waits_for,
                ..Default::default()
            }),
            ..Default::default()
        };
        let engine = db.engine_shared();
        let (admitted, admission) = channel::<(u64, u64)>();
        let (end, ended) = channel::<()>();
        *coordinode_query::index::lifecycle::AFTER_PROOF.lock() = Some(Box::new(move || {
            // Read before the proof goes on: its activation changes the label
            // again.
            let published = coordinode_modality::LocalSchemaStore::new(&engine)
                .label_changed_at("Note")
                .expect("read")
                .expect("published before its proof");
            let (up, is_up) = channel::<()>();
            std::thread::spawn(move || {
                let oracle = engine.oracle().expect("oracle");
                let (at, held) = engine
                    .pending_commits()
                    .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
                    .expect("hold a commit in flight");
                admitted.send((published, at)).expect("the test takes it");
                up.send(()).expect("the proof waits for it");
                // A test that failed ends it too.
                ended.recv().unwrap_or_default();
                drop(held);
            });
            is_up.recv().expect("the commit is admitted");
        }));

        let asleep = sleeps();
        let ((published, held_at), waited, answered) = std::thread::scope(|scope| {
            let defining =
                scope.spawn(|| db.execute_cypher_shared_with(define, None, None, &options));
            let times = admission.recv().expect("the proof ran");
            let waited = sleeps_in_a_wait(&defining, asleep);
            end.send(()).expect("the holder waits");
            (times, waited, defining.join().expect("the caller's thread"))
        });
        let stats = answered.expect(define).write_stats;
        let awaits = waits_for == coordinode_core::txn::read_concern::Readiness::Await;
        assert_eq!(waited, awaits, "{waits_for:?}");
        let activated = stats.in_force_ts.expect("in force");
        assert!(
            0 < published && published < held_at && held_at < activated,
            "published at {published}, held at {held_at}: {stats:?}"
        );
        assert_eq!(
            stats.commit_ts, None,
            "the catalog commits the constraint, the statement nothing"
        );
        let covered = stats.read_ts.expect("its view");
        if awaits {
            assert!(covered >= activated, "covered: {stats:?}");
        } else {
            assert!(covered < held_at, "not covered: {stats:?}");
        }

        let settled = db.causal_receipt();
        let bounded = ReadConcern {
            level: coordinode_core::txn::read_concern::ReadConcernLevel::Majority,
            after_ts: Some(settled),
            ..Default::default()
        };
        db.execute_cypher_shared("MATCH (n:Note) RETURN n", None, None, Some(&bounded), None)
            .expect("the activation is in view");
        let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
        let asleep = sleeps();
        let again = run(&db, define).expect(define);
        assert_eq!(sleeps(), asleep, "nothing to wait for");
        assert_eq!(again.write_stats.commit_ts, None);
        assert_eq!(again.write_stats.in_force_ts, None);
        assert!(
            again.write_stats.read_ts >= Some(activated),
            "its view holds it"
        );
        drop(held);
    }
}

/// A package is answered at its commit; its objects are pending until a view
/// holds them, an edge type too, and a package changing nothing says the
/// same. Waiting for the publication is all it takes, with no operation to
/// name.
#[test]
fn a_published_object_is_pending_until_a_view_holds_it() {
    let (db, _dir) = open();
    let package = || SchemaPackage {
        edge_types: vec![EdgeTypeDeclaration {
            schema: cites("page"),
            intent: Intent::Ensure,
        }],
        ..Default::default()
    };
    let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
    let asleep = sleeps();
    let published = db.publish_schema(package()).expect("published");
    let again = db.publish_schema(package()).expect("nothing to change");
    assert_eq!(sleeps(), asleep, "a publication waits for no view");
    assert_eq!((published.committed, again.committed), (true, false));
    for publication in [&published, &again] {
        assert_eq!(publication.objects[0].awaited_operation(), None);
        let now = db.await_schema(publication, Duration::ZERO).expect("look");
        assert_eq!(
            now.of(CatalogObject::EdgeType, "CITES"),
            Some(&Readiness::Pending),
            "{now:?}"
        );
    }
    let ready = std::thread::scope(|scope| {
        let asleep = sleeps();
        let waiting = scope.spawn(|| db.await_schema(&published, Duration::from_secs(30)));
        sleeps_in_a_wait(&waiting, asleep);
        drop(held);
        waiting.join().expect("the caller's thread")
    });
    assert!(ready.expect("ready").all_ready());
}

/// A transaction that publishes a definition is answered once a view holds
/// it, and with its receipt even when its caller's time ends first.
#[test]
fn a_transaction_that_defines_is_answered_with_its_receipt() {
    let define = "CREATE EDGE TYPE CITES WITH (page: INT)";
    let (db, _dir) = open();
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, define, None).expect(define);
    answered_once_it_lands(&db, "the commit", || db.commit_transaction(tx)).expect("committed");

    let (db, _dir) = open();
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, define, None).expect(define);
    let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
    let options = CommitOptions {
        deadline: Some(Duration::from_secs(2)),
        ..Default::default()
    };
    let committed = db.commit_transaction_with(tx, &options);
    drop(held);
    committed.expect("a commit that took effect is reported so");
    assert_eq!(db.edge_type_schemas().expect("the definitions").len(), 1);
}
