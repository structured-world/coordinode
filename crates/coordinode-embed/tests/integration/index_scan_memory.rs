//! What a statement answered by a search index, and one that changes a node,
//! pays for a property far larger than the rest of the node: once, and
//! before the property is copied.

#![allow(clippy::expect_used, clippy::panic)]

use std::collections::HashMap;
use std::time::{Duration, Instant};

use coordinode_core::budget::{BudgetStop, DEFAULT_QUERY_MEMORY_LIMIT};
use coordinode_core::graph::types::Value;
use coordinode_embed::db::TransactionId;
use coordinode_embed::{Database, DatabaseError};

/// The large property.
const LARGE: usize = 1 << 20;
/// Room for it once, not twice.
const ONCE: u64 = LARGE as u64 * 3 / 2;
/// Room for it twice, not three times.
const TWICE: u64 = LARGE as u64 * 5 / 2;
/// Room for everything else a statement here holds, and not for it.
const WITHOUT: u64 = LARGE as u64 / 2;

const BY_TEXT: &str = "MATCH (n:Doc) WHERE text_match(n.body, 'needle') RETURN size(n.large) AS a";
const BY_VECTOR: &str = "MATCH (n:Doc) WITH n, vector_distance(n.vec, [1.0, 0.0]) AS d \
                         ORDER BY d LIMIT 1 RETURN size(n.large) AS a";

fn run(db: &mut Database, tx: Option<TransactionId>, query: &str) -> Result<Value, DatabaseError> {
    let rows = match tx {
        Some(tx) => db.execute_in_transaction(tx, query, None),
        None => db.execute_cypher(query),
    }?;
    let [row] = &rows[..] else {
        panic!("{query}: {} rows", rows.len());
    };
    Ok(row.get("a").expect("the answer").clone())
}

fn give_room(db: &mut Database, bytes: u64) {
    db.set_query_memory_limit(bytes).expect("a limit");
}

/// [`documents_with`] a [`LARGE`] property.
fn documents() -> (Database, tempfile::TempDir) {
    documents_with(LARGE)
}

/// Documents under a text and a vector index, of which one, the only one
/// about a needle and the nearest to `[1, 0]`, has a property of `large`
/// bytes. The text index holds them all: a search reads what it does not hold
/// yet from the store, into a segment made for that search.
fn documents_with(large: usize) -> (Database, tempfile::TempDir) {
    // A text index keeps files.
    let dir = tempfile::tempdir().expect("a directory");
    let mut db = Database::open(dir.path()).expect("open");
    for statement in [
        "CREATE TEXT INDEX doc_body ON :Doc(body)",
        r#"CREATE VECTOR INDEX doc_vec ON :Doc(vec) OPTIONS {metric: "l2"}"#,
        "CREATE (:Doc {body: 'hay stack', vec: [0.0, 1.0]})",
        "CREATE (:Doc {body: 'more hay', vec: [0.0, 2.0]})",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    let large = Value::String("x".repeat(large));
    db.execute_cypher_with_params(
        "CREATE (:Doc {body: 'a needle', vec: [1.0, 0.0], large: $large})",
        HashMap::from([("large".to_string(), large)]),
    )
    .expect("the large document");
    await_text_index(&db);
    (db, dir)
}

/// Wait until the text index holds every write: a search before that pays for
/// the segment it makes of the rest, more than the limits here.
fn await_text_index(db: &Database) {
    let held = db
        .text_index_registry()
        .coverage()
        .expect("what the index holds");
    let deadline = Instant::now() + Duration::from_secs(60);
    while !held.delta(1).is_empty() {
        assert!(Instant::now() < deadline, "the index never took the writes");
        std::thread::yield_now();
    }
}

fn assert_refused_for_room(outcome: Result<Value, DatabaseError>, query: &str) {
    assert!(
        matches!(
            outcome,
            Err(DatabaseError::Budget(BudgetStop::Memory { .. }))
        ),
        "{query}: {outcome:?}"
    );
}

/// A scan of an index pays for the node it gives once. Bugs prevented: the
/// rows of a vector search were charged by the search and again as they were
/// returned; those of a text search only after they were copied.
#[test]
fn an_index_scan_pays_for_a_large_property_once() {
    let (mut db, _dir) = documents();
    let plan = db.explain_cypher(BY_TEXT).expect("explain");
    assert!(plan.contains("TextIndexScan"), "{plan}");
    let plan = db.explain_cypher(BY_VECTOR).expect("explain");
    assert!(plan.contains("HnswScan"), "{plan}");

    for query in [BY_TEXT, BY_VECTOR] {
        give_room(&mut db, ONCE);
        let size = run(&mut db, None, query).expect(query);
        assert_eq!(size, Value::Int(LARGE as i64), "{query}");
        give_room(&mut db, WITHOUT);
        assert_refused_for_room(run(&mut db, None, query), query);
    }
}

/// Found by what [`changed`] writes and by nothing stored before it.
const OWN_TEXT: &str =
    "MATCH (n:Doc) WHERE text_match(n.body, 'thimble') RETURN size(n.large) AS a";
/// The nearest is the document [`changed`] moves; before that, one without the
/// large property.
const OWN_VECTOR: &str = "MATCH (n:Doc) WITH n, vector_distance(n.vec, [5.0, 5.0]) AS d \
                          ORDER BY d LIMIT 1 RETURN size(n.large) AS a";

/// A transaction that has changed the text and the vector of the document
/// about a needle, to be found by the new ones alone.
fn changed(db: &mut Database) -> TransactionId {
    give_room(db, DEFAULT_QUERY_MEMORY_LIMIT);
    let tx = db.begin_transaction().expect("begin");
    let change = "MATCH (n:Doc) WHERE text_match(n.body, 'needle') \
                  SET n.body = 'a thimble', n.vec = [5.0, 5.0]";
    db.execute_in_transaction(tx, change, None)
        .expect("a write");
    tx
}

/// So does a scan that finds the node among the writes of its own
/// transaction, which no index holds.
#[test]
fn a_scan_of_own_writes_pays_for_a_large_property_once() {
    let (mut db, _dir) = documents();
    let before = run(&mut db, None, OWN_VECTOR).expect(OWN_VECTOR);
    assert_eq!(before, Value::Null, "nearest before the change");
    let tx = changed(&mut db);
    // The record as stored, with the change applied to it.
    for room in [DEFAULT_QUERY_MEMORY_LIMIT, ONCE] {
        give_room(&mut db, room);
        let size = run(&mut db, Some(tx), OWN_VECTOR).expect(OWN_VECTOR);
        assert_eq!(size, Value::Int(LARGE as i64), "in {room}");
    }
    give_room(&mut db, WITHOUT);
    assert_refused_for_room(run(&mut db, Some(tx), OWN_VECTOR), OWN_VECTOR);
}

/// A text search of a transaction's own writes makes a segment of them first,
/// in memory of its own. The property here is larger than all of that: the
/// segment and one copy fit together, and two copies do not even without it.
#[test]
fn a_text_search_of_own_writes_holds_a_large_property_once() {
    /// The property, larger than what a segment is made in.
    const PROPERTY: usize = 16 << 20;
    /// Room to make a segment.
    const SEGMENT: u64 = 12 << 20;
    const ONE_COPY: u64 = PROPERTY as u64 + SEGMENT;
    const { assert!(SEGMENT < PROPERTY as u64 && ONE_COPY < 2 * PROPERTY as u64) };

    // Room for the segment is enough where the property is small.
    for (property, room) in [(1, SEGMENT), (PROPERTY, ONE_COPY)] {
        let (mut db, _dir) = documents_with(property);
        let tx = changed(&mut db);
        give_room(&mut db, room);
        let size = run(&mut db, Some(tx), OWN_TEXT).expect(OWN_TEXT);
        assert_eq!(size, Value::Int(property as i64), "in {room}");
        let replaced = db.execute_in_transaction(tx, BY_TEXT, None);
        assert!(replaced.expect(BY_TEXT).is_empty(), "the replaced text");
        if property == PROPERTY {
            give_room(&mut db, SEGMENT);
            assert_refused_for_room(run(&mut db, Some(tx), OWN_TEXT), OWN_TEXT);
        }
    }
}

/// SET hands the properties of a node to the triggers of its labels, and
/// copies none of them without such a trigger. Bug prevented: every property
/// was copied, unpaid, before the triggers were looked up.
#[test]
fn a_change_copies_the_node_for_a_trigger_only() {
    // Runs the change within `limit`, then tells how many audits there are.
    let change = |db: &mut Database, limit: u64| {
        // The change before this one too.
        await_text_index(db);
        give_room(db, limit);
        let changed = run(
            db,
            None,
            "MATCH (n:Doc) WHERE text_match(n.body, 'needle') SET n.seen = 1 RETURN n.seen AS a",
        );
        give_room(db, DEFAULT_QUERY_MEMORY_LIMIT);
        let audits = run(db, None, "MATCH (x:Audit) RETURN count(x) AS a").expect("audits");
        (changed, audits)
    };
    let (mut db, _dir) = documents();
    // A trigger of another label is none of the node's.
    db.execute_cypher(
        "CREATE TRIGGER other ON :Other UPDATE BEFORE COMMIT EXECUTE CREATE (x:Audit)",
    )
    .expect("a trigger");
    // The row, and the record the change is made to.
    let (changed, audits) = change(&mut db, TWICE);
    assert_eq!(changed.expect("room for the two"), Value::Int(1));
    assert_eq!(audits, Value::Int(0));

    db.execute_cypher("CREATE TRIGGER own ON :Doc UPDATE BEFORE COMMIT EXECUTE CREATE (x:Audit)")
        .expect("a trigger");
    let (changed, audits) = change(&mut db, TWICE);
    assert_refused_for_room(changed, "a change with a trigger");
    assert_eq!(audits, Value::Int(0));
    // The row, the node before and after the change, and the record the
    // transaction holds of it.
    let (changed, audits) = change(&mut db, 8 * LARGE as u64);
    assert_eq!(changed.expect("room for them all"), Value::Int(1));
    assert_eq!(audits, Value::Int(1));
}

/// The text of `property` below `n.doc` of the one document, and its count.
fn stored(db: &mut Database, property: &str) -> Value {
    run(
        db,
        None,
        &format!("MATCH (n:Doc) RETURN n.doc.{property} AS a"),
    )
    .expect(property)
}

/// A change below a large document pays for it before it is read, and one
/// refused changes nothing.
#[test]
fn a_change_below_a_large_document_is_refused_whole() {
    let mut db = Database::open_in_memory().expect("open");
    let large = rmpv::Value::from("x".repeat(LARGE));
    let doc = rmpv::Value::Map(vec![
        ("large".into(), large),
        ("small".into(), 1.into()),
        ("tags".into(), rmpv::Value::Array(vec!["y".into()])),
    ]);
    db.execute_cypher_with_params(
        "CREATE (:Doc {name: 'one', doc: $doc})",
        HashMap::from([("doc".to_string(), Value::Document(doc))]),
    )
    .expect("the document");
    let tags = stored(&mut db, "tags");
    for (change, property, changed) in [
        ("SET n.doc.small = 2", "small", Value::Int(2)),
        ("SET doc_push(n.doc.tags, 'z')", "tags", {
            let both = vec!["y".into(), "z".into()];
            Value::Document(rmpv::Value::Array(both))
        }),
        ("REMOVE n.doc.small", "small", Value::Null),
    ] {
        let before = stored(&mut db, property);
        let change = format!("MATCH (n:Doc) {change} RETURN n.name AS a");
        give_room(&mut db, WITHOUT);
        assert_refused_for_room(run(&mut db, None, &change), &change);
        give_room(&mut db, DEFAULT_QUERY_MEMORY_LIMIT);
        assert_eq!(stored(&mut db, property), before, "{change}");
        run(&mut db, None, &change).expect(&change);
        assert_eq!(stored(&mut db, property), changed, "{change}");
    }
    assert_ne!(stored(&mut db, "tags"), tags);
    let whole = run(&mut db, None, "MATCH (n:Doc) RETURN size(n.doc.large) AS a").expect("whole");
    assert_eq!(whole, Value::Int(LARGE as i64));
}

/// An ATTACH without room for the source, or for the change it makes of it,
/// leaves the source, the relationship and what the target held; of a
/// temporal target no new version is written.
#[test]
fn a_refused_attach_changes_nothing() {
    for temporal in [false, true] {
        let mut db = Database::open_in_memory().expect("open");
        let person = if temporal {
            "CREATE NODE TYPE Person TEMPORAL"
        } else {
            "CREATE NODE TYPE Person"
        };
        for statement in [
            person,
            "ALTER LABEL Person SET SCHEMA FLEXIBLE",
            "CREATE (:Person {name: 'Ann', valid_from: 100, address: {city: 'old'}})",
        ] {
            db.execute_cypher(statement).expect(statement);
        }
        db.execute_cypher_with_params(
            "CREATE (:Address {city: 'new', large: $large})",
            HashMap::from([("large".to_string(), Value::String("x".repeat(LARGE)))]),
        )
        .expect("the source");
        db.execute_cypher("MATCH (p:Person), (a:Address) CREATE (a)-[:HAS_ADDRESS]->(p)")
            .expect("the relationship");
        let attach = "ATTACH (a:Address)-[:HAS_ADDRESS]->(p:Person) INTO p.address \
                      ON CONFLICT REPLACE";
        let versions = |db: &Database| super::helpers::temporal_versions(db, "Person").len();

        for room in [WITHOUT, ONCE] {
            give_room(&mut db, room);
            let refused = db.execute_cypher(attach).map(|_| Value::Null);
            assert_refused_for_room(refused, attach);
            give_room(&mut db, DEFAULT_QUERY_MEMORY_LIMIT);
            for (query, expected) in [
                (
                    "MATCH (a:Address) RETURN size(a.large) AS a",
                    Value::Int(LARGE as i64),
                ),
                (
                    "MATCH (:Address)-[r:HAS_ADDRESS]->(:Person) RETURN count(r) AS a",
                    Value::Int(1),
                ),
                (
                    "MATCH (p:Person) RETURN p.address.city AS a",
                    Value::String("old".into()),
                ),
            ] {
                let found = run(&mut db, None, query).expect(query);
                assert_eq!(found, expected, "{query} after {room}, temporal {temporal}");
            }
            if temporal {
                assert_eq!(versions(&db), 1, "after {room}");
            }
        }

        db.execute_cypher(attach).expect("room for it");
        let gone = run(&mut db, None, "MATCH (a:Address) RETURN count(a) AS a").expect("count");
        assert_eq!(gone, Value::Int(0));
        if temporal {
            assert_eq!(versions(&db), 2);
        } else {
            let city = run(&mut db, None, "MATCH (p:Person) RETURN p.address.city AS a");
            assert_eq!(city.expect("the target"), Value::String("new".into()));
        }
    }
}

/// A limit counts the rows a further condition keeps, not the nodes the
/// index gives, and a refusal while the condition is told is the statement's.
#[test]
fn a_limit_counts_what_the_condition_keeps() {
    let (mut db, _dir) = documents();
    for k in 0..20 {
        db.execute_cypher(&format!("CREATE (:Doc {{body: 'a needle', k: {k}}})"))
            .expect("a document");
    }
    let large = Value::String("x".repeat(LARGE));
    db.execute_cypher_with_params(
        "CREATE (:Doc {body: 'a needle', k: 20, large: $large})",
        HashMap::from([("large".to_string(), large)]),
    )
    .expect("the last document");
    await_text_index(&db);
    let last = "MATCH (n:Doc) WHERE text_match(n.body, 'needle') AND n.k = 19 \
                RETURN n.k AS a LIMIT 1";
    let sized = "MATCH (n:Doc) WHERE text_match(n.body, 'needle') AND n.k = 20 \
                 RETURN size(n.large) AS a LIMIT 1";
    for query in [last, sized] {
        let plan = db.explain_cypher(query).expect(query);
        let place = |operator: &str| {
            plan.find(operator)
                .unwrap_or_else(|| panic!("{query}: no {operator} in {plan}"))
        };
        // From the last operator to the first.
        assert!(place("Limit(") < place("Filter("), "{plan}");
        assert!(
            place("Filter(") < place("TextIndexScan(n:Doc(body)"),
            "{plan}"
        );
        assert!(!plan.contains("NodeScan"), "{plan}");
    }
    // The scan's first document is one that neither condition keeps.
    let first = "MATCH (n:Doc) WHERE text_match(n.body, 'needle') RETURN n.k AS a LIMIT 1";
    let first = run(&mut db, None, first).expect(first);
    assert!(
        first != Value::Int(19) && first != Value::Int(20),
        "{first:?}"
    );
    assert_eq!(run(&mut db, None, last).expect(last), Value::Int(19));

    let size = run(&mut db, None, sized).expect(sized);
    assert_eq!(size, Value::Int(LARGE as i64));
    give_room(&mut db, WITHOUT);
    assert_refused_for_room(run(&mut db, None, sized), sized);
}

/// A lookup reads the records it finds and no others, whatever the
/// transaction has pending for those: a small node is found in memory that
/// does not hold the large one it changed, and with room for that one the
/// change is in it exactly once. Bug prevented: every node with a change
/// pending was decoded, changed and staged whole before any lookup.
#[test]
fn a_lookup_pays_for_no_pending_change_but_of_what_it_finds() {
    let mut db = Database::open_in_memory().expect("open");
    db.execute_cypher("CREATE INDEX by_key ON :Doc(key)")
        .expect("an index");
    db.execute_cypher_with_params(
        "CREATE (:Doc {key: 'a', body: {count: 1}, large: $large})",
        HashMap::from([("large".to_string(), Value::String("x".repeat(LARGE)))]),
    )
    .expect("the large node");
    db.execute_cypher("CREATE (:Doc {key: 'b', body: {count: 5}})")
        .expect("the small node");
    let count = |key: &str| format!("MATCH (n:Doc {{key: '{key}'}}) RETURN n.body.count AS a");
    let joined = "UNWIND ['b', 'none'] AS k MATCH (n:Doc {key: k}) RETURN n.body.count AS a";
    let plan = db.explain_cypher(&count("b")).expect("explain");
    assert!(plan.contains("IndexScan"), "{plan}");

    for small in [count("b").as_str(), joined] {
        give_room(&mut db, DEFAULT_QUERY_MEMORY_LIMIT);
        let tx = db.begin_transaction().expect("begin");
        let change = "MATCH (n:Doc {key: 'a'}) SET doc_inc(n.body.count, 1)";
        db.execute_in_transaction(tx, change, None).expect(change);
        give_room(&mut db, WITHOUT);
        let found = run(&mut db, Some(tx), small).expect(small);
        assert_eq!(found, Value::Int(5), "{small}");
        give_room(&mut db, DEFAULT_QUERY_MEMORY_LIMIT);
        for read in ["once", "again"] {
            let found = run(&mut db, Some(tx), &count("a")).expect(read);
            assert_eq!(found, Value::Int(2), "{read}, after {small}");
        }
        // The large one itself does not fit: the refusal ends the transaction.
        give_room(&mut db, WITHOUT);
        let large = "MATCH (n:Doc {key: 'a'}) RETURN size(n.large) AS a";
        assert_refused_for_room(run(&mut db, Some(tx), large), large);
    }
    give_room(&mut db, DEFAULT_QUERY_MEMORY_LIMIT);
    let stored = run(&mut db, None, &count("a")).expect("the stored count");
    assert_eq!(stored, Value::Int(1), "nothing was committed");
}
