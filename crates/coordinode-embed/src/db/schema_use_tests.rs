//! A definition and what comes after it, beside a commit still in flight
//! below: the view a statement reads stays under that commit, and so did the
//! definition its caller had been told of.

use std::sync::atomic::Ordering;
use std::thread::ScopedJoinHandle;

use coordinode_core::schema::definition::{EdgeTypeSchema, PropertyDef, PropertyType};
use coordinode_query::executor::runner::CatalogObject;
use coordinode_storage::engine::pending::EffectOwner;

use super::tests::{hold_in_flight, reader_and_other, sleeps_in_a_wait};
use super::*;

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

/// What `work` answers, begun while a commit is in flight that lands once
/// `work` waits for it, if it ever does.
fn beside_a_commit_in_flight<T: Send>(db: &Database, work: impl FnOnce() -> T + Send) -> T {
    let (_, held) = hold_in_flight(db, EffectOwner::Shared);
    let asleep = sleeps();
    std::thread::scope(|scope| {
        let working: ScopedJoinHandle<'_, T> = scope.spawn(work);
        sleeps_in_a_wait(&working, asleep);
        drop(held);
        working.join().expect("the caller's thread")
    })
}

/// The next statement of a caller told of a definition writes under it, by
/// itself or in a transaction, for a label and for an edge type.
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
            beside_a_commit_in_flight(&db, || {
                run(&db, define).expect(define);
                if in_transaction {
                    let tx = db.begin_transaction().expect("begin");
                    db.execute_in_transaction(tx, write, None).expect(write);
                    db.commit_transaction(tx).expect(write);
                } else {
                    run(&db, write).expect(write);
                }
            });
            let stored = run(&db, count).expect(count).rows;
            assert_eq!(
                stored[0].get("n"),
                Some(&coordinode_core::graph::types::Value::Int(1)),
                "{write}, in a transaction: {in_transaction}"
            );
        }
    }
}

/// A second definition of an edge type is judged by the first, which no view
/// shows yet: it is refused, or replaces it at the next revision.
/// Bug prevented: the change was conditioned on the first definition while
/// reading none, and published another under the same revision over it.
#[test]
fn an_edge_type_is_changed_from_its_latest_definition() {
    let cites = |property: &str| {
        let mut schema = EdgeTypeSchema::new("CITES");
        schema.add_property(PropertyDef::new(property, PropertyType::Int));
        schema
    };
    let (db, _dir) = open();
    let (_, held) = hold_in_flight(&db, EffectOwner::Shared);
    std::thread::scope(|scope| {
        let asleep = sleeps();
        let first = scope.spawn(|| db.define_edge_type(cites("page")));
        // Committed, whether or not its caller is told before the other lands.
        sleeps_in_a_wait(&first, asleep);

        let again = db.define_edge_type(cites("line"));
        let asleep = sleeps();
        let replacing = scope.spawn(|| db.create_edge_type_schema(cites("line")));
        sleeps_in_a_wait(&replacing, asleep);
        drop(held);

        assert_eq!(first.join().expect("the first's thread").expect("first"), 1);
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
        let replaced = replacing.join().expect("the replacement's thread");
        assert_eq!(replaced.expect("the replacement"), 2);
    });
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
