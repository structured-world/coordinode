//! Traversals into a temporal node find it whether or not the pattern names
//! its label: a temporal node is stored under per-version keys, so a target
//! the pattern leaves unlabelled has to be resolved the same way a labelled
//! one is, never read as absent.

#![allow(clippy::expect_used)]

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;

/// A store with one plain source, one temporal target, and one edge between
/// them; `temporal_edge` makes the edge type temporal as well.
fn seeded(temporal_edge: bool) -> Database {
    let mut db = Database::open_in_memory().expect("open");
    for statement in [
        "CREATE NODE TYPE T TEMPORAL",
        "ALTER LABEL T SET SCHEMA FLEXIBLE",
        "CREATE (:Src {k: 1})",
        "CREATE (:T {name: 'one', valid_from: 1})",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    if temporal_edge {
        db.execute_cypher("CREATE EDGE TYPE E TEMPORAL WITH (valid_from: INT, valid_to: INT)")
            .expect("temporal edge type");
        db.execute_cypher("MATCH (s:Src), (t:T) CREATE (s)-[:E {valid_from: 5}]->(t)")
            .expect("edge");
    } else {
        db.execute_cypher("MATCH (s:Src), (t:T) CREATE (s)-[:E]->(t)")
            .expect("edge");
    }
    db
}

/// How many rows `query` returns.
fn rows(db: &mut Database, query: &str) -> usize {
    db.execute_cypher(query).expect(query).len()
}

fn assert_every_form_finds_the_edge(temporal_edge: bool) {
    let mut db = seeded(temporal_edge);
    for query in [
        "MATCH (s:Src)-[r:E]->(t:T) RETURN t.name",
        "MATCH (s:Src)-[r:E]->(t) RETURN t.name",
        "MATCH ()-[r:E]->() RETURN r",
        "MATCH (s)-[r]->(t) RETURN type(r)",
        "MATCH (s:Src)-[:E*1..2]->(t) RETURN t.name",
        "MATCH (t)<-[:E]-(s:Src) RETURN t.name",
        "MATCH (t {name: 'one'})<-[:E]-(s) RETURN s.k",
    ] {
        assert_eq!(
            rows(&mut db, query),
            1,
            "{query} (temporal edge: {temporal_edge})"
        );
    }
    let named = db
        .execute_cypher("MATCH (s:Src)-[r:E]->(t) RETURN t.name AS name")
        .expect("unlabelled target");
    assert_eq!(
        named[0].get("name"),
        Some(&Value::String("one".into())),
        "the unlabelled target reads the temporal node's current version"
    );
}

/// A plain edge into a temporal node is found by every pattern form.
#[test]
fn an_unlabelled_temporal_target_is_found() {
    assert_every_form_finds_the_edge(false);
}

/// The same with a temporal edge type.
#[test]
fn an_unlabelled_temporal_target_is_found_over_a_temporal_edge() {
    assert_every_form_finds_the_edge(true);
}

/// A property map on a variable-length relationship of a temporal type holds
/// on every hop by some version of it: a first hop none of whose versions has
/// the value leads nowhere. The last hop gives a row for each version that
/// has it.
#[test]
fn a_filtered_path_needs_a_matching_version_on_every_hop() {
    let mut db = Database::open_in_memory().expect("open");
    for statement in [
        "CREATE EDGE TYPE E TEMPORAL WITH (valid_from: INT, valid_to: INT, w: INT)",
        "CREATE (:N {n: 's'}), (:N {n: 'l'}), (:N {n: 'r'}), (:N {n: 'z'})",
        "MATCH (s:N {n: 's'}), (l:N {n: 'l'}) CREATE (s)-[:E {valid_from: 1, w: 1}]->(l)",
        "MATCH (s:N {n: 's'}), (r:N {n: 'r'}) CREATE (s)-[:E {valid_from: 1, valid_to: 5, w: 1}]->(r)",
        "MATCH (s:N {n: 's'}), (r:N {n: 'r'}) CREATE (s)-[:E {valid_from: 5, w: 2}]->(r)",
        "MATCH (l:N {n: 'l'}), (z:N {n: 'z'}) CREATE (l)-[:E {valid_from: 1, w: 2}]->(z)",
        "MATCH (r:N {n: 'r'}), (z:N {n: 'z'}) CREATE (r)-[:E {valid_from: 1, valid_to: 5, w: 2}]->(z)",
        "MATCH (r:N {n: 'r'}), (z:N {n: 'z'}) CREATE (r)-[:E {valid_from: 5, w: 2}]->(z)",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    for name in ["", "r"] {
        for hops in ["*2..2", "*1..3"] {
            // Two versions of the last hop over `r`, and none over `l`.
            for (w, expected) in [(2, 2), (1, 0)] {
                let query = format!(
                    "MATCH (:N {{n: 's'}})-[{name}:E{hops} {{w: {w}}}]->(z:N {{n: 'z'}}) RETURN z.n"
                );
                assert_eq!(rows(&mut db, &query), expected, "{query}");
            }
        }
    }
}

/// Each version of a temporal relationship is one to group by and to count:
/// two of one pair are two, and one matched twice is one.
#[test]
fn versions_are_grouped_and_counted_apart() {
    let mut db = Database::open_in_memory().expect("open");
    for statement in [
        "CREATE EDGE TYPE E TEMPORAL WITH (valid_from: INT, valid_to: INT)",
        "CREATE (:N {n: 'a'}), (:N {n: 'b'})",
        "MATCH (a:N {n: 'a'}), (b:N {n: 'b'}) CREATE (a)-[:E {valid_from: 1, valid_to: 5}]->(b)",
        "MATCH (a:N {n: 'a'}), (b:N {n: 'b'}) CREATE (a)-[:E {valid_from: 5}]->(b)",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    let twice = "UNWIND [1, 2] AS i MATCH (:N)-[r:E]->(:N)";
    let counted = db
        .execute_cypher(&format!("{twice} RETURN count(DISTINCT r) AS c"))
        .expect("count");
    assert_eq!(counted[0].get("c"), Some(&Value::Int(2)));
    let grouped = db
        .execute_cypher(&format!(
            "{twice} WITH r, count(*) AS n RETURN r.valid_from AS start, n ORDER BY start"
        ))
        .expect("group");
    let grouped: Vec<_> = grouped
        .iter()
        .map(|row| (row.get("start"), row.get("n")))
        .collect();
    let two = Value::Int(2);
    assert_eq!(
        grouped,
        [
            (Some(&Value::Int(1)), Some(&two)),
            (Some(&Value::Int(5)), Some(&two)),
        ]
    );
}

/// A fan-out large enough for the parallel target path finds unlabelled
/// temporal targets too: the parallel reader hands the targets it finds no
/// plain record for to the sequential one, which reads their versions.
#[test]
fn an_unlabelled_temporal_target_is_found_on_the_parallel_path() {
    let mut db = Database::open_in_memory().expect("open");
    for statement in [
        "CREATE NODE TYPE T TEMPORAL",
        "ALTER LABEL T SET SCHEMA FLEXIBLE",
        "CREATE (:Src {k: 1})",
        "UNWIND range(1, 40) AS i CREATE (:T {i: i, valid_from: 1})",
        "UNWIND range(1, 40) AS i CREATE (:P {i: i})",
        "MATCH (s:Src), (t:T) CREATE (s)-[:E]->(t)",
        "MATCH (s:Src), (p:P) CREATE (s)-[:E]->(p)",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    db.set_adaptive_parallel_threshold(8);
    assert_eq!(
        rows(&mut db, "MATCH (s:Src)-[:E]->(t) RETURN t"),
        80,
        "the 40 temporal and the 40 plain targets"
    );
    assert_eq!(rows(&mut db, "MATCH (s:Src)-[:E*1..1]->(t) RETURN t"), 80);
}
