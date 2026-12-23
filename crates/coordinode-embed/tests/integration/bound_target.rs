//! A relationship pattern whose far node is already bound matches only the
//! relationships that end at that node, one row for each of them. Matching any
//! other gives a wrong answer to a read, and makes a DELETE or a SET change
//! relationships the statement did not name.

#![allow(clippy::expect_used, clippy::panic)]

use std::collections::HashMap;

use coordinode_core::graph::types::{PathValue, Value};
use coordinode_embed::Database;
use coordinode_query::executor::Row;

fn params(given: &[(&str, Value)]) -> HashMap<String, Value> {
    given
        .iter()
        .map(|(name, value)| ((*name).to_string(), value.clone()))
        .collect()
}

fn run(db: &mut Database, statement: &str, given: &[(&str, Value)]) -> Vec<Row> {
    db.execute_cypher_with_params(statement, params(given))
        .unwrap_or_else(|e| panic!("{statement}: {e}"))
}

/// The values of `columns` in each row, in the order of the rows' values.
fn table(rows: &[Row], columns: &[&str]) -> Vec<Vec<Value>> {
    let mut table: Vec<Vec<Value>> = rows
        .iter()
        .map(|row| {
            columns
                .iter()
                .map(|c| row.get(*c).cloned().unwrap_or(Value::Null))
                .collect()
        })
        .collect();
    table.sort_by_key(|row| format!("{row:?}"));
    table
}

/// Create a node and return its id.
fn node(db: &mut Database, pattern: &str) -> Value {
    let rows = run(db, &format!("CREATE {pattern} RETURN id(n) AS id"), &[]);
    match rows.first().and_then(|row| row.get("id")) {
        Some(id @ Value::Int(_)) => id.clone(),
        other => panic!("{pattern}: node id {other:?}"),
    }
}

/// Relate the node `from` to the node `to` by the relationship `edge`.
fn relate(db: &mut Database, from: &Value, edge: &str, to: &Value) {
    let created = run(
        db,
        &format!(
            "MATCH (x), (y) WHERE id(x) = $from AND id(y) = $to \
             CREATE (x)-[:{edge}]->(y) RETURN id(x) AS id"
        ),
        &[("from", from.clone()), ("to", to.clone())],
    );
    assert_eq!(created.len(), 1, "{edge}");
}

fn ints(values: &[i64]) -> Vec<Vec<Value>> {
    values.iter().map(|v| vec![Value::Int(*v)]).collect()
}

/// An information object with three representations, and a representation of
/// something else.
struct Represented {
    db: Database,
    object: Value,
    representations: [Value; 3],
    unrelated: Value,
}

const REPRESENTATIONS: [(i64, &str); 3] = [(1, "scan"), (2, "text"), (3, "audio")];

fn represented() -> Represented {
    let mut db = Database::open_in_memory().expect("open");
    let object = node(&mut db, "(n:InformationObject {name: 'report'})");
    let representations = REPRESENTATIONS.map(|(ordinal, media)| {
        let to = node(&mut db, "(n:Representation)");
        let edge = format!("REPRESENTED_BY {{ordinal: {ordinal}, media: '{media}'}}");
        relate(&mut db, &object, &edge, &to);
        to
    });
    let unrelated = node(&mut db, "(n:Representation)");
    Represented {
        db,
        object,
        representations,
        unrelated,
    }
}

impl Represented {
    /// Every relationship of the object, with its properties, read by a
    /// statement of its own from either end.
    fn stored(&mut self) -> Vec<Vec<Value>> {
        let columns = ["to", "ordinal", "media"];
        let returned = "RETURN id(y) AS to, r.ordinal AS ordinal, r.media AS media";
        let [forward, backward] = [
            "(x:InformationObject)-[r:REPRESENTED_BY]->(y)",
            "(y:Representation)<-[r:REPRESENTED_BY]-(x)",
        ]
        .map(|pattern| {
            let rows = run(&mut self.db, &format!("MATCH {pattern} {returned}"), &[]);
            table(&rows, &columns)
        });
        assert_eq!(forward, backward, "both ends name the same relationships");
        forward
    }

    /// What [`Self::stored`] gives for the relationships at `places`.
    fn expected(&self, places: &[usize]) -> Vec<Vec<Value>> {
        let mut rows: Vec<Vec<Value>> = places
            .iter()
            .map(|&at| {
                let (ordinal, media) = REPRESENTATIONS[at];
                let to = self.representations[at].clone();
                vec![to, Value::Int(ordinal), Value::String(media.into())]
            })
            .collect();
        rows.sort_by_key(|row| format!("{row:?}"));
        rows
    }

    /// Delete the relationship from the object to `to` in a transaction, and
    /// return the rows the statement gave.
    fn unlink(&mut self, to: &Value) -> Vec<Vec<Value>> {
        let given = params(&[("a", self.object.clone()), ("b", to.clone())]);
        let tx = self.db.begin_transaction().expect("begin");
        let deleted = self
            .db
            .execute_in_transaction(
                tx,
                "MATCH (a:InformationObject), (b:Representation) \
                 WHERE id(a) = $a AND id(b) = $b \
                 MATCH (a)-[r:REPRESENTED_BY]->(b) \
                 DELETE r RETURN id(b) AS target",
                Some(given),
            )
            .expect("delete");
        self.db.commit_transaction(tx).expect("commit");
        table(&deleted, &["target"])
    }
}

/// Deleting the relationship between two bound nodes leaves the other
/// relationships of the first one as they were.
#[test]
fn deleting_between_two_bound_nodes_leaves_the_other_relationships() {
    let mut graph = represented();
    assert_eq!(graph.stored(), graph.expected(&[0, 1, 2]), "before");

    let target = graph.representations[0].clone();
    let deleted = graph.unlink(&target);

    assert_eq!(graph.stored(), graph.expected(&[1, 2]), "after the commit");
    assert_eq!(deleted, [[target]], "one relationship was matched");
}

/// Between two bound nodes that no relationship joins there is nothing to
/// delete, whatever relationships the first one has.
#[test]
fn deleting_between_unrelated_bound_nodes_deletes_nothing() {
    let mut graph = represented();
    let unrelated = graph.unrelated.clone();

    let deleted = graph.unlink(&unrelated);

    assert_eq!(graph.stored(), graph.expected(&[0, 1, 2]));
    assert!(deleted.is_empty(), "nothing was matched: {deleted:?}");
}

/// Closing the version of a temporal relationship between two bound nodes
/// leaves the versions that lead to other nodes open. A pair has a row for
/// each version it holds.
#[test]
fn closing_a_version_between_two_bound_nodes_leaves_the_others_open() {
    let mut db = Database::open_in_memory().expect("open");
    let declared = "CREATE EDGE TYPE HOLDS TEMPORAL WITH (valid_from: INT, valid_to: INT)";
    run(&mut db, declared, &[]);
    let a = node(&mut db, "(n:Owner)");
    let [b, c] = ["(n:Item)", "(n:Item)"].map(|pattern| node(&mut db, pattern));
    relate(&mut db, &a, "HOLDS {valid_from: 1, valid_to: 5}", &b);
    relate(&mut db, &a, "HOLDS {valid_from: 5}", &b);
    relate(&mut db, &a, "HOLDS {valid_from: 7}", &c);

    let given = [("a", a), ("b", b.clone())];
    let bound = "MATCH (a:Owner), (b:Item) WHERE id(a) = $a AND id(b) = $b \
                 MATCH (a)-[r:HOLDS]->(b)";
    let versions = run(
        &mut db,
        &format!("{bound} RETURN r.valid_from AS start"),
        &given,
    );
    let changed = run(
        &mut db,
        &format!("{bound} WHERE r.valid_to IS NULL SET r.valid_to = 9 RETURN id(b) AS id"),
        &given,
    );

    let stored = run(
        &mut db,
        "MATCH (:Owner)-[r:HOLDS]->(y) \
         RETURN id(y) AS to, r.valid_from AS opened, r.valid_to AS closed",
        &[],
    );
    let mut expected = vec![
        vec![b.clone(), Value::Int(1), Value::Int(5)],
        vec![b.clone(), Value::Int(5), Value::Int(9)],
        vec![c, Value::Int(7), Value::Null],
    ];
    expected.sort_by_key(|row| format!("{row:?}"));
    assert_eq!(table(&stored, &["to", "opened", "closed"]), expected);
    assert_eq!(table(&versions, &["start"]), ints(&[1, 5]));
    assert_eq!(table(&changed, &["id"]), [[b]]);
}

/// Two hubs `a` and `other`, and the nodes `a` is related to: `a` to each of
/// `to` by its place from 1, `other` to the first by 4. `apart` is related to
/// none of them.
struct Hubs {
    db: Database,
    a: Value,
    to: [Value; 3],
    apart: Value,
}

fn hubs() -> Hubs {
    let mut db = Database::open_in_memory().expect("open");
    let [a, other] = ["(n:Hub)", "(n:Hub)"].map(|pattern| node(&mut db, pattern));
    let to = [1, 2, 3].map(|n| {
        let to = node(&mut db, "(n:Spoke)");
        relate(&mut db, &a, &format!("R {{n: {n}}}"), &to);
        to
    });
    relate(&mut db, &other, "R {n: 4}", &to[0]);
    let apart = node(&mut db, "(n:Spoke)");
    relate(&mut db, &apart, "S {n: 5}", &to[1]);
    Hubs { db, a, to, apart }
}

const BOTH: &str = "MATCH (a:Hub), (b:Spoke) WHERE id(a) = $a AND id(b) = $b";

impl Hubs {
    /// What `statement` returns as `n` with `a` and `b` bound to the hub and
    /// to `to`.
    fn matched(&mut self, statement: &str, to: &Value) -> Vec<Vec<Value>> {
        let given = [("a", self.a.clone()), ("b", to.clone())];
        table(&run(&mut self.db, statement, &given), &["n"])
    }
}

/// The far node is honoured from either end, whichever way the relationship is
/// walked, and through a row a WITH passes on.
#[test]
fn a_bound_far_node_is_honoured_in_every_direction() {
    let mut graph = hubs();
    let ([first, ..], apart) = (graph.to.clone(), graph.apart.clone());
    for pattern in [
        "(a)-[r:R]->(b)",
        "(b)<-[r:R]-(a)",
        "(a)-[r:R]-(b)",
        "(b)-[r:R]-(a)",
        "(a)-[r]->(b)",
    ] {
        for passed_on in ["", " WITH a, b"] {
            let statement = format!("{BOTH}{passed_on} MATCH {pattern} RETURN r.n AS n");
            assert_eq!(graph.matched(&statement, &first), ints(&[1]), "{statement}");
            assert!(graph.matched(&statement, &apart).is_empty(), "{statement}");
        }
    }
}

/// A later node of the pattern is held to its binding as the first far node
/// is, and the nodes before it are not.
#[test]
fn a_later_node_of_the_pattern_is_held_to_its_binding() {
    let mut graph = hubs();
    let [first, second, _] = graph.to.clone();
    let statement = format!("{BOTH} MATCH (a)-[r:R]->(m)<-[:S]-(b) RETURN r.n AS n");
    let apart = graph.apart.clone();
    assert_eq!(graph.matched(&statement, &apart), ints(&[2]));
    assert!(graph.matched(&statement, &second).is_empty());

    // The hub in the middle is bound: the other one that leads to `first`
    // is not it.
    let through = format!("{BOTH} MATCH (b)<-[r:R]-(a)-[:R]->(m)<-[:S]-(x) RETURN r.n AS n");
    assert_eq!(graph.matched(&through, &first), ints(&[1]));
}

/// A node named twice in one pattern is one node: only a relationship that
/// returns to it closes the cycle.
#[test]
fn a_pattern_that_names_a_node_twice_returns_to_it() {
    let mut db = Database::open_in_memory().expect("open");
    let [x, y, z] = ["(n:C)", "(n:C)", "(n:C)"].map(|pattern| node(&mut db, pattern));
    relate(&mut db, &x, "R {n: 1}", &y);
    relate(&mut db, &y, "R {n: 2}", &z);
    relate(&mut db, &y, "R {n: 3}", &x);
    relate(&mut db, &z, "R {n: 4}", &z);

    let own = run(&mut db, "MATCH (c:C)-[r:R]->(c) RETURN r.n AS n", &[]);
    assert_eq!(table(&own, &["n"]), ints(&[4]));
    let back = run(
        &mut db,
        "MATCH (c:C)-[:R]->(m)-[r:R]->(c) WHERE id(c) = $x RETURN r.n AS n",
        &[("x", x)],
    );
    assert_eq!(table(&back, &["n"]), ints(&[3]));
}

/// The start of a pair of paths, `direct` one hop away and also two hops away
/// over `middle`, and nodes the same hops lead to instead.
struct Paths {
    db: Database,
    start: Value,
    middle: Value,
    direct: Value,
}

fn paths() -> Paths {
    let mut db = Database::open_in_memory().expect("open");
    let start = node(&mut db, "(n:P {w: 1})");
    // The neighbours before and after the middle lead elsewhere: a place in
    // the paths that end at the start is not a place in all paths.
    let before = node(&mut db, "(n:P)");
    let middle = node(&mut db, "(n:P)");
    let after = node(&mut db, "(n:P)");
    let direct = node(&mut db, "(n:P)");
    let elsewhere = node(&mut db, "(n:P)");
    for to in [&before, &middle, &after, &direct] {
        relate(&mut db, &start, "R {w: 1}", to);
    }
    relate(&mut db, &before, "R {w: 1}", &elsewhere);
    relate(&mut db, &middle, "R {w: 1}", &direct);
    relate(&mut db, &middle, "R {w: 1}", &start);
    relate(&mut db, &after, "R {w: 1}", &elsewhere);
    Paths {
        db,
        start,
        middle,
        direct,
    }
}

/// The nodes a path runs over before the bound one are free: a path of two
/// relationships reaches it over a node that is not it. Each path gives a row,
/// and the target alone is counted once.
#[test]
fn a_variable_length_path_reaches_a_bound_node_over_others() {
    let mut graph = paths();
    let lonely = node(&mut graph.db, "(n:P)");
    let bound = "MATCH (a:P), (b:P) WHERE id(a) = $a AND id(b) = $b MATCH (a)";
    for (to, rows) in [(&graph.direct, [1, 2, 1]), (&lonely, [0, 0, 0])] {
        let given = [("a", graph.start.clone()), ("b", to.clone())];
        for (hops, rows) in ["*1..1", "*1..2", "*2..2"].into_iter().zip(rows) {
            let pattern = format!("{bound}-[:R{hops}]->(b)");
            let each = run(
                &mut graph.db,
                &format!("{pattern} RETURN id(b) AS id"),
                &given,
            );
            assert_eq!(
                table(&each, &["id"]),
                vec![vec![to.clone()]; rows],
                "{hops}"
            );

            let once = rows.min(1);
            let counted = format!("{pattern} RETURN count(DISTINCT b) AS n");
            let counted = run(&mut graph.db, &counted, &given);
            assert_eq!(table(&counted, &["n"]), ints(&[once as i64]), "{hops}");
            let distinct = format!("{pattern} RETURN DISTINCT b");
            let distinct = run(&mut graph.db, &distinct, &given);
            assert_eq!(
                table(&distinct, &["b"]),
                vec![vec![to.clone()]; once],
                "{hops}"
            );
        }
    }
}

/// A named path that returns to its start is the route that did, not the
/// route of a path that ended elsewhere. The second pattern compares its
/// relationships with the node the path ends at.
#[test]
fn a_path_back_to_a_bound_node_names_the_route_it_took() {
    let mut graph = paths();
    let Value::Int(start) = graph.start else {
        panic!("node id: {:?}", graph.start);
    };
    let Value::Int(middle) = graph.middle else {
        panic!("node id: {:?}", graph.middle);
    };
    for map in ["", " {w: a.w}"] {
        let statement = format!("MATCH p = (a:P {{w: 1}})-[:R*1..2{map}]->(a) RETURN p");
        let rows = run(&mut graph.db, &statement, &[]);
        let routes: Vec<&[u64]> = rows
            .iter()
            .map(|row| match row.get("p") {
                Some(Value::Path(PathValue { nodes, .. })) => nodes.as_slice(),
                other => panic!("{statement}: {other:?}"),
            })
            .collect();
        let route = [start as u64, middle as u64, start as u64];
        assert_eq!(routes, [route.as_slice()], "{statement}");
    }
}

/// The parallel and the sequential way to build the rows hold the far node to
/// its binding alike, whether the source has many neighbours or many paths
/// lead to the one node.
#[test]
fn a_bound_far_node_is_honoured_at_any_fan_out() {
    const FAN_OUT: usize = 30;
    let mut db = Database::open_in_memory().expect("open");
    let a = node(&mut db, "(n:Hub)");
    let b = node(&mut db, "(n:End)");
    let other = node(&mut db, "(n:End)");
    for statement in [
        "UNWIND range(1, 30) AS i CREATE (:Mid {i: i})",
        "MATCH (h:Hub), (m:Mid) CREATE (h)-[:R]->(m)",
        "MATCH (m:Mid), (e:End) CREATE (m)-[:R]->(e)",
    ] {
        run(&mut db, statement, &[]);
    }
    relate(&mut db, &a, "R", &b);
    relate(&mut db, &a, "R", &other);

    let bound = "MATCH (a:Hub), (b:End) WHERE id(a) = $a AND id(b) = $b MATCH (a)";
    let given = [("a", a), ("b", b.clone())];
    for threshold in [4, usize::MAX] {
        db.set_adaptive_parallel_threshold(threshold);
        for (hops, rows) in [("", 1), ("*1..1", 1), ("*2..2", FAN_OUT)] {
            let found = run(
                &mut db,
                &format!("{bound}-[:R{hops}]->(b) RETURN id(b) AS id"),
                &given,
            );
            let expected = vec![vec![b.clone()]; rows];
            assert_eq!(table(&found, &["id"]), expected, "{hops} at {threshold}");
        }
    }
}

/// Several relationships of one type between the bound nodes give a row each,
/// and those to another node none.
#[test]
fn each_relationship_between_two_bound_nodes_gives_a_row() {
    let mut db = Database::open_in_memory().expect("open");
    let declared = "CREATE EDGE TYPE CITES WITH (n: INT NOT NULL) DISCRIMINATED BY (n)";
    run(&mut db, declared, &[]);
    let a = node(&mut db, "(n:Hub)");
    let [b, c] = ["(n:Spoke)", "(n:Spoke)"].map(|pattern| node(&mut db, pattern));
    for (n, to) in [(1, &b), (2, &c), (3, &b), (4, &c)] {
        relate(&mut db, &a, &format!("CITES {{n: {n}}}"), to);
    }
    let given = [("a", a), ("b", b)];
    for (pattern, column) in [("[r:CITES]", "r.n"), ("[:CITES]", "0")] {
        let statement = format!("{BOTH} MATCH (a)-{pattern}->(b) RETURN {column} AS n");
        let expected = if column == "0" { [0, 0] } else { [1, 3] };
        let found = run(&mut db, &statement, &given);
        assert_eq!(table(&found, &["n"]), ints(&expected), "{statement}");
    }
}

/// OPTIONAL MATCH between two bound nodes gives their relationship or NULL,
/// and a node it left NULL stays bound: no relationship ends at it.
#[test]
fn an_optional_far_node_stays_bound() {
    let mut graph = hubs();
    let ([first, ..], apart) = (graph.to.clone(), graph.apart.clone());
    let optional = format!("{BOTH} OPTIONAL MATCH (a)-[r:R]->(b) RETURN r.n AS n");
    assert_eq!(graph.matched(&optional, &first), ints(&[1]));
    assert_eq!(graph.matched(&optional, &apart), [[Value::Null]]);

    let missing = "MATCH (a:Hub) WHERE id(a) = $a OPTIONAL MATCH (a)-[:S]->(b)";
    let read = format!("{missing} MATCH (a)-[r:R]->(b) RETURN r.n AS n");
    assert!(graph.matched(&read, &apart).is_empty());
    let delete = format!("{missing} MATCH (a)-[r:R]->(b) DELETE r");
    graph.matched(&delete, &apart);
    let stored = run(&mut graph.db, "MATCH ()-[r:R]->() RETURN r.n AS n", &[]);
    assert_eq!(table(&stored, &["n"]), ints(&[1, 2, 3, 4]));
}

/// A name a WITH dropped is free again, and nodes without a name are never
/// taken for one another.
#[test]
fn an_unbound_far_node_matches_every_relationship() {
    let mut graph = hubs();
    let first = graph.to[0].clone();
    let again = format!("{BOTH} WITH a MATCH (a)-[r:R]->(b) RETURN r.n AS n");
    assert_eq!(graph.matched(&again, &first), ints(&[1, 2, 3]));
    let unnamed = format!("{BOTH} MATCH (a)-[r:R]->()<-[:S]-() RETURN r.n AS n");
    assert_eq!(graph.matched(&unnamed, &first), ints(&[2]));
}
