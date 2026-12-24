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

/// The values of `columns` in each row, in the order of the rows' values. A
/// column a row does not have is a failure, not a NULL.
fn table(rows: &[Row], columns: &[&str]) -> Vec<Vec<Value>> {
    let mut table: Vec<Vec<Value>> = rows
        .iter()
        .map(|row| {
            columns
                .iter()
                .map(|c| match row.get(*c) {
                    Some(value) => value.clone(),
                    None => panic!("no column {c}: {row:?}"),
                })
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
    let b = node(&mut db, "(n:Far)");
    let other = node(&mut db, "(n:Far)");
    for statement in [
        "UNWIND range(1, 30) AS i CREATE (:Mid {i: i})",
        "MATCH (h:Hub), (m:Mid) CREATE (h)-[:R]->(m)",
        "MATCH (m:Mid), (f:Far) CREATE (m)-[:R]->(f)",
    ] {
        run(&mut db, statement, &[]);
    }
    relate(&mut db, &a, "R", &b);
    relate(&mut db, &a, "R", &other);

    let bound = "MATCH (a:Hub), (b:Far) WHERE id(a) = $a AND id(b) = $b MATCH (a)";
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

/// A relationship from `a` to `b`, by 1, and one that shares a single end
/// with it on either side: from another source to `b`, by 2, and from `a` to
/// another target, by 3. Nothing leads to `apart`.
struct Crossed {
    db: Database,
    a: Value,
    b: Value,
    apart: Value,
    /// The ends and the number of each relationship, by its number from 1.
    edges: [Vec<Value>; 3],
}

fn crossed() -> Crossed {
    let mut db = Database::open_in_memory().expect("open");
    let [a, other_a] = ["(n:A)", "(n:A)"].map(|pattern| node(&mut db, pattern));
    let [b, other_b, apart] = ["(n:B)", "(n:B)", "(n:B)"].map(|pattern| node(&mut db, pattern));
    let edges = [(1, &a, &b), (2, &other_a, &b), (3, &a, &other_b)].map(|(n, from, to)| {
        relate(&mut db, from, &format!("R {{n: {n}}}"), to);
        vec![from.clone(), to.clone(), Value::Int(n)]
    });
    Crossed {
        db,
        a,
        b,
        apart,
        edges,
    }
}

impl Crossed {
    fn run(&mut self, statement: &str, to: &Value) -> Vec<Row> {
        let given = [("a", self.a.clone()), ("b", to.clone())];
        run(&mut self.db, statement, &given)
    }

    /// The ends and the number of every relationship, read by a statement of
    /// its own from either end.
    fn stored(&mut self) -> Vec<Vec<Value>> {
        let columns = ["source", "target", "n"];
        let [forward, backward] = ["(x:A)-[r:R]->(y)", "(y:B)<-[r:R]-(x)"].map(|pattern| {
            let read = format!("MATCH {pattern} RETURN id(x) AS source, id(y) AS target, r.n AS n");
            table(&run(&mut self.db, &read, &[]), &columns)
        });
        assert_eq!(forward, backward, "both ends name the same relationships");
        forward
    }

    /// What [`Self::stored`] gives for the relationships numbered `kept`.
    fn expected(&self, kept: &[usize]) -> Vec<Vec<Value>> {
        let mut rows: Vec<Vec<Value>> = kept.iter().map(|n| self.edges[n - 1].clone()).collect();
        rows.sort_by_key(|row| format!("{row:?}"));
        rows
    }
}

const PAIR: &str = "MATCH (a:A), (b:B) WHERE id(a) = $a AND id(b) = $b";

/// The ways a later MATCH can name the bound pair again: with their labels, as
/// a named path, from the other end, as a pattern among others, and as a WITH
/// passed the pair on.
const NAMED_AGAIN: [&str; 7] = [
    "MATCH (a:A)-[r:R]->(b)",
    "MATCH (a:A)-[r:R]->(b:B)",
    "MATCH p = (a)-[r:R]->(b)",
    "MATCH p = (b)<-[r:R]-(a)",
    "MATCH (b:B)<-[r:R]-(a)",
    "MATCH (a), (a)-[r:R]->(b)",
    "WITH a, b MATCH (a:A)-[r:R]->(b)",
];

/// A name bound by an earlier MATCH keeps its node however a later one spells
/// the pattern: both ends of the relationship are the bound ones, neither
/// another source of the chosen target nor another target of the chosen
/// source.
#[test]
fn naming_the_bound_pair_again_matches_only_between_them() {
    let mut graph = crossed();
    let (b, apart) = (graph.b.clone(), graph.apart.clone());
    let columns = ["source", "target", "n"];
    let returned = "RETURN id(a) AS source, id(b) AS target, r.n AS n";
    for again in NAMED_AGAIN {
        let statement = format!("{PAIR} {again} {returned}");
        let found = graph.run(&statement, &b);
        assert_eq!(table(&found, &columns), graph.expected(&[1]), "{again}");
        assert!(graph.run(&statement, &apart).is_empty(), "{again}");
    }
}

/// The relationships of other pairs survive a DELETE that names the bound pair
/// again, and a pair without a relationship loses none.
#[test]
fn deleting_between_a_pair_named_again_leaves_the_others() {
    for again in NAMED_AGAIN {
        let mut graph = crossed();
        assert_eq!(graph.stored(), graph.expected(&[1, 2, 3]), "before");
        let (b, apart) = (graph.b.clone(), graph.apart.clone());
        let delete = format!("{PAIR} {again} DELETE r");

        graph.run(&delete, &apart);
        assert_eq!(graph.stored(), graph.expected(&[1, 2, 3]), "apart: {again}");
        graph.run(&delete, &b);
        assert_eq!(graph.stored(), graph.expected(&[2, 3]), "{again}");
    }
}

/// Every row is held to its own binding: with no node chosen, each
/// relationship finds itself and not one that shares an end with it.
#[test]
fn each_row_is_held_to_the_nodes_it_binds() {
    let mut graph = crossed();
    let both_ends: &[(i64, i64)] = &[(1, 1), (2, 2), (3, 3)];
    let the_source: &[(i64, i64)] = &[(1, 1), (1, 3), (2, 2), (3, 1), (3, 3)];
    for (again, pairs) in [
        ("(a:A)-[s:R]->(b)", both_ends),
        ("(a:A)-[s:R]->(x)", the_source),
    ] {
        let statement = format!("MATCH (a:A)-[r:R]->(b) MATCH {again} RETURN r.n AS n, s.n AS m");
        let found = run(&mut graph.db, &statement, &[]);
        let expected: Vec<Vec<Value>> = pairs
            .iter()
            .map(|(n, m)| vec![Value::Int(*n), Value::Int(*m)])
            .collect();
        assert_eq!(table(&found, &["n", "m"]), expected, "{again}");
    }
}

/// The patterns of one MATCH meet at the node they both name, and patterns
/// that name none in common give every pair.
#[test]
fn patterns_of_one_match_meet_at_the_node_they_name() {
    let mut graph = hubs();
    let joined = "MATCH (h:Hub)-[r:R]->(m), (x:Spoke)-[:S]->(m) RETURN r.n AS n";
    let found = run(&mut graph.db, joined, &[]);
    assert_eq!(table(&found, &["n"]), ints(&[2]));

    let apart = "MATCH (h:Hub)-[r:R]->(m), (x:Spoke)-[:S]->(y) RETURN r.n AS n";
    let found = run(&mut graph.db, apart, &[]);
    assert_eq!(table(&found, &["n"]), ints(&[1, 2, 3, 4]));
}

/// Nodes without a name are never taken for one another, whichever way two
/// patterns are joined.
#[test]
fn patterns_with_nameless_nodes_join_freely() {
    let mut graph = hubs();
    let first = graph.to[0].clone();
    for join in ["MATCH", "OPTIONAL MATCH"] {
        let statement = format!(
            "MATCH (a:Hub)-[:R]->() WHERE id(a) = $a {join} (:Spoke)-[s:S]->() RETURN s.n AS n"
        );
        assert_eq!(graph.matched(&statement, &first), ints(&[5; 3]), "{join}");
    }
}

/// A node looked up by a key of the row, through an index or a scan, is still
/// the node the row already binds, not another one with the same key.
#[test]
fn a_lookup_by_key_keeps_the_bound_node() {
    for indexed in [true, false] {
        let mut db = Database::open_in_memory().expect("open");
        if indexed {
            run(&mut db, "CREATE INDEX keyed_k ON :Keyed(k)", &[]);
        }
        let by = node(&mut db, "(n:Seeker {k: 7})");
        let [same, twin, other] =
            [7, 7, 8].map(|k| node(&mut db, &format!("(n:Keyed {{k: {k}}})")));
        for lookup in ["(b:Keyed) WHERE b.k = e.k", "(b:Keyed {k: e.k})"] {
            let bound = "MATCH (e:Seeker), (b:Keyed) WHERE id(e) = $e AND id(b) = $b MATCH";
            let statement = format!("{bound} {lookup} RETURN id(b) AS id");
            let plan = db.explain_cypher(&statement).expect("explain");
            assert_eq!(plan.contains("IndexScan"), indexed, "{plan}");
            for (to, found) in [(&same, true), (&twin, true), (&other, false)] {
                let given = [("e", by.clone()), ("b", to.clone())];
                let rows = run(&mut db, &statement, &given);
                let expected = vec![vec![to.clone()]; usize::from(found)];
                assert_eq!(table(&rows, &["id"]), expected, "{lookup}, {indexed}");
            }
        }

        let delete = "MATCH (e:Seeker), (b:Keyed) WHERE id(e) = $e AND id(b) = $b \
                      MATCH (b:Keyed) WHERE b.k = e.k DETACH DELETE b";
        for (to, left) in [
            (&other, vec![&same, &twin, &other]),
            (&same, vec![&twin, &other]),
        ] {
            run(&mut db, delete, &[("e", by.clone()), ("b", to.clone())]);
            let rows = run(&mut db, "MATCH (n:Keyed) RETURN id(n) AS id", &[]);
            let mut expected: Vec<Vec<Value>> = left.into_iter().map(|v| vec![v.clone()]).collect();
            expected.sort_by_key(|row| format!("{row:?}"));
            assert_eq!(table(&rows, &["id"]), expected, "{indexed}");
        }
    }
}

/// A node an OPTIONAL MATCH did not find is NULL, however it was looked for,
/// and NULL is no node: a later pattern that names it matches nothing, and a
/// later OPTIONAL MATCH keeps the row.
#[test]
fn a_node_not_found_matches_no_later_pattern() {
    for indexed in [true, false] {
        let mut graph = hubs();
        if indexed {
            run(&mut graph.db, "CREATE INDEX spoke_k ON :Spoke(k)", &[]);
        }
        let apart = graph.apart.clone();
        let missing = "MATCH (a:Hub) WHERE id(a) = $a OPTIONAL MATCH (b:Spoke {k: 99})";
        let plan = graph.db.explain_cypher(&format!("{missing} RETURN b"));
        let plan = plan.expect("explain");
        assert_eq!(plan.contains("IndexScan"), indexed, "{plan}");

        for again in [
            "(a)-[r:R]->(b)",
            "(a:Hub)-[r:R]->(b)",
            "(b:Spoke)<-[r:R]-(a)",
        ] {
            let read = format!("{missing} MATCH {again} RETURN r.n AS n");
            assert!(
                graph.matched(&read, &apart).is_empty(),
                "{again}, {indexed}"
            );
            let optional = format!("{missing} OPTIONAL MATCH {again} RETURN r.n AS n");
            let kept = graph.matched(&optional, &apart);
            assert_eq!(kept, [[Value::Null]], "{again}, {indexed}");
            let delete = format!("{missing} MATCH {again} DELETE r");
            graph.matched(&delete, &apart);
            let stored = run(&mut graph.db, "MATCH ()-[r:R]->() RETURN r.n AS n", &[]);
            assert_eq!(
                table(&stored, &["n"]),
                ints(&[1, 2, 3, 4]),
                "{again}, {indexed}"
            );
        }
    }
}

/// A relationship named again is that relationship, not another one between
/// the same two nodes.
#[test]
fn a_relationship_named_again_is_not_a_parallel_one() {
    let declared = [
        (
            "CREATE EDGE TYPE CITES WITH (n: INT NOT NULL) DISCRIMINATED BY (n)",
            "CITES {n:",
            "n",
        ),
        (
            "CREATE EDGE TYPE HOLDS TEMPORAL WITH (valid_from: INT, valid_to: INT)",
            "HOLDS {valid_from:",
            "valid_from",
        ),
    ];
    for (ddl, edge, column) in declared {
        let mut db = Database::open_in_memory().expect("open");
        run(&mut db, ddl, &[]);
        let [a, other] = ["(n:Hub)", "(n:Hub)"].map(|pattern| node(&mut db, pattern));
        let [b, c] = ["(n:Spoke)", "(n:Spoke)"].map(|pattern| node(&mut db, pattern));
        // What tells the relationships of a pair apart is the same for a
        // relationship of another pair, on either side.
        for (from, n, to) in [(&a, 1, &b), (&a, 3, &b), (&a, 1, &c), (&other, 1, &b)] {
            relate(&mut db, from, &format!("{edge} {n}}}"), to);
        }
        let given = [("a", a.clone()), ("b", b.clone())];
        let chosen =
            format!("MATCH (a:Hub)-[r]->(b) WHERE id(a) = $a AND id(b) = $b AND r.{column} = 1");
        for (again, source, target) in [
            ("MATCH (a)-[r]->(b)", "a", "b"),
            ("MATCH (a:Hub)-[r]->(b)", "a", "b"),
            ("MATCH (a:Hub)-[r]->(x)", "a", "x"),
            ("MATCH (x:Hub)-[r]->(y)", "x", "y"),
            ("OPTIONAL MATCH (a)-[r]->(b)", "a", "b"),
            ("OPTIONAL MATCH (x:Hub)-[r]->(y)", "x", "y"),
        ] {
            let statement = format!(
                "{chosen} {again} \
                 RETURN id({source}) AS source, id({target}) AS target, r.{column} AS n"
            );
            let found = run(&mut db, &statement, &given);
            assert_eq!(
                table(&found, &["source", "target", "n"]),
                [[a.clone(), b.clone(), Value::Int(1)]],
                "{edge} {again}"
            );
        }
    }
}

/// Rows that do not meet take no memory: a node set joined to itself by name
/// is as large as the set, though its product would not fit the statement's
/// limit.
#[test]
fn a_join_by_name_does_not_reserve_the_product() {
    // The product's list alone, at 24 bytes a row, is over 6 MB; the rows of
    // both sides and of the join are a kilobyte or so each.
    const NODES: i64 = 512;
    let mut db = Database::open_in_memory().expect("open");
    run(
        &mut db,
        "UNWIND range(1, 512) AS i CREATE (:Many {i: i})",
        &[],
    );
    db.set_query_memory_limit(4 << 20).expect("limit");
    let joined = "MATCH (x:Many) MATCH (x:Many) RETURN count(x) AS n";
    let rows = run(&mut db, joined, &[]);
    assert_eq!(table(&rows, &["n"]), ints(&[NODES]));
}

/// Two patterns of one MATCH that end at a node they both name give the pairs
/// that meet there and no others, whichever is written first and whichever of
/// them says what the node is.
#[test]
fn patterns_meet_in_either_order() {
    let mut db = Database::open_in_memory().expect("open");
    let a = node(&mut db, "(n:A {k: 0})");
    let [near, far] = [1, 2].map(|k| node(&mut db, &format!("(n:B {{k: {k}}})")));
    let [hub, other] = [5, 6].map(|k| node(&mut db, &format!("(n:H {{k: {k}}})")));
    for (from, to) in [(&a, &hub), (&near, &hub), (&far, &other)] {
        relate(&mut db, from, "R", to);
    }
    // Of the three nodes `b` may be, one meets `a`, one ends elsewhere, and
    // one does not exist.
    for (k, met) in [(1, 1), (2, 0), (3, 0)] {
        for (here, there) in [
            ("h:H", "h"),
            ("h", "h:H"),
            ("h", "h"),
            ("h:H {k: 5}", "h"),
            ("h", "h {k: 5}"),
        ] {
            let first = format!("(a:A {{k: 0}})-[:R]->({here})");
            let second = format!("(b:B {{k: {k}}})-[:R]->({there})");
            for statement in [
                format!("MATCH {first}, {second} RETURN count(b) AS n"),
                format!("MATCH {second}, {first} RETURN count(b) AS n"),
                format!("MATCH {first} MATCH {second} RETURN count(b) AS n"),
                format!("MATCH {second} MATCH {first} RETURN count(b) AS n"),
            ] {
                let rows = run(&mut db, &statement, &[]);
                assert_eq!(table(&rows, &["n"]), ints(&[met]), "{statement}");
            }
        }
    }
    // What the second pattern says of the node holds for the first as well.
    let refused = "MATCH (a:A)-[:R]->(h), (b:B)-[:R]->(h:H {k: 6}) RETURN count(b) AS n";
    let rows = run(&mut db, refused, &[]);
    assert_eq!(table(&rows, &["n"]), ints(&[0]));
}

/// A node with relationships both ways: `x1` and `x2` are related to it by `S`
/// (1 and 3), it is related to `y` by `R` (2), and `x2` to another node (4).
fn crossing() -> (Database, Value) {
    let mut db = Database::open_in_memory().expect("open");
    let middle = node(&mut db, "(n:H {k: 1})");
    let other = node(&mut db, "(n:Other)");
    let y = node(&mut db, "(n:Y)");
    let [x1, x2] = [1, 2].map(|k| node(&mut db, &format!("(n:X {{k: {k}}})")));
    for (from, edge, to) in [
        (&x1, "S {n: 1}", &middle),
        (&middle, "R {n: 2}", &y),
        (&x2, "S {n: 3}", &middle),
        (&x2, "S {n: 4}", &other),
    ] {
        relate(&mut db, from, edge, to);
    }
    (db, middle)
}

/// Wherever in a later pattern the bound node stands, the pattern matches
/// what it says and in the direction it says it.
#[test]
fn a_pattern_matches_alike_wherever_the_bound_node_stands() {
    let (mut db, middle) = crossing();
    let given = [("h", middle)];
    for (again, expected) in [
        ("(x)-[r:S]->(h)", &[1, 3][..]),
        ("(x:X)-[r:S]->(h:H {k: 1})", &[1, 3]),
        ("(x {k: 2})-[r:S]->(h:H)", &[3]),
        ("(x:X)-[r:S]->(h) WHERE x.k = 2", &[3]),
        ("(x)<-[r:S]-(h)", &[]),
        ("(x)-[r]-(h)", &[1, 2, 3]),
        ("(x)-[r:S]->(h:Other)", &[]),
        ("(x)-[r:S]->(h:H {k: 2})", &[]),
        ("(x:X)-[r:S]->(h)-[:R]->(y:Y)", &[1, 3]),
        ("(y:Y)<-[:R]-(h:H)<-[r:S]-(x)", &[1, 3]),
        ("(x:X)-[r:S]->(h)-[:R]->(y:X)", &[]),
        ("p = (x)-[r:S]->(h)", &[1, 3]),
        ("(x)-[:S]->(h), (x)-[r:S]->(o)", &[1, 3, 4]),
        ("(x)-[:S]->(h), (x)-[r:S]->(o:Other)", &[4]),
    ] {
        let statement = format!("MATCH (h:H) WHERE id(h) = $h MATCH {again} RETURN r.n AS n");
        let rows = run(&mut db, &statement, &given);
        assert_eq!(table(&rows, &["n"]), ints(expected), "{again}");

        let optional =
            format!("MATCH (h:H) WHERE id(h) = $h OPTIONAL MATCH {again} RETURN r.n AS n");
        let rows = run(&mut db, &optional, &given);
        let kept = match expected {
            [] => vec![vec![Value::Null]],
            found => ints(found),
        };
        assert_eq!(table(&rows, &["n"]), kept, "optional {again}");
    }
}

/// A path is given from the end it is written from, not from the bound one.
#[test]
fn a_named_path_runs_as_written() {
    let (mut db, middle) = crossing();
    let statement = "MATCH (h:H) WHERE id(h) = $h MATCH p = (x {k: 1})-[:S]->(h) \
                     RETURN nodes(p) AS walked, id(x) AS x";
    let rows = run(&mut db, statement, &[("h", middle.clone())]);
    let [row] = rows.as_slice() else {
        panic!("one path: {rows:?}");
    };
    let start = row.get("x").expect("x").clone();
    assert_eq!(row.get("walked"), Some(&Value::Array(vec![start, middle])));
}

/// What a later pattern says of a bound node is asked of the node as it is
/// then, after the writes of the clauses before.
#[test]
fn a_bound_node_is_checked_as_the_clause_finds_it() {
    let (mut db, middle) = crossing();
    let given = [("h", middle)];
    for (k, expected) in [(9, &[2][..]), (1, &[])] {
        let statement = format!(
            "MATCH (h:H) WHERE id(h) = $h SET h.k = 9 \
             WITH h MATCH (h:H {{k: {k}}})-[r:R]->(y) RETURN r.n AS n"
        );
        let rows = run(&mut db, &statement, &given);
        assert_eq!(table(&rows, &["n"]), ints(expected), "{k}");
    }
}

/// A later pattern that names a bound node starts from that node: it does not
/// read the others of its label, which would not fit the statement's limit.
#[test]
fn a_later_pattern_reads_only_the_bound_node() {
    let mut db = Database::open_in_memory().expect("open");
    // Related while they are alone: relating them reads every node there is.
    let a = node(&mut db, "(n:Hub {k: 1})");
    let b = node(&mut db, "(n:Spoke {k: 2})");
    relate(&mut db, &a, "R {n: 7}", &b);
    let filler = ("fill", Value::String("x".repeat(8 << 10)));
    // 2 MB of nodes of each label under a limit of 1 MB.
    for label in ["Hub", "Spoke"] {
        let fill = format!("UNWIND range(1, 256) AS i CREATE (:{label} {{fill: $fill}})");
        run(&mut db, &fill, std::slice::from_ref(&filler));
    }
    db.set_query_memory_limit(1 << 20).expect("limit");

    let given = [("a", a), ("b", b)];
    for bound in [
        "MATCH (a:Hub) WHERE id(a) = $a",
        "MATCH (a:Hub) WHERE id(a) = $a MATCH (b:Spoke) WHERE id(b) = $b",
    ] {
        for join in ["MATCH", "OPTIONAL MATCH"] {
            for again in [
                "(a:Hub)-[r:R]->(b:Spoke)",
                "p = (a)-[r:R]->(b)",
                "(b:Spoke)<-[r:R]-(a)",
                "(a:Hub), (a)-[r:R]->(b)",
            ] {
                let statement = format!("{bound} {join} {again} RETURN r.n AS n");
                let rows = run(&mut db, &statement, &given);
                assert_eq!(table(&rows, &["n"]), ints(&[7]), "{statement}");
            }
        }
    }
    let shortest = "MATCH (a:Hub) WHERE id(a) = $a MATCH (b:Spoke) WHERE id(b) = $b \
                    MATCH p = shortestPath((a)-[:R*]->(b)) RETURN length(p) AS n";
    let rows = run(&mut db, shortest, &given);
    assert_eq!(table(&rows, &["n"]), ints(&[1]));
}

/// A later pattern finds a bound node wherever it is kept: in a table's
/// columns, and in the stored state of an earlier moment, which the node has
/// left since.
#[test]
fn a_bound_node_is_found_where_it_is_kept() {
    let mut db = Database::open_in_memory().expect("open");
    let table_of = "CREATE TABLE Trade (id BIGINT PRIMARY KEY, qty INT) STORAGE COLUMNAR";
    run(&mut db, table_of, &[]);
    for (id, qty) in [(1, 10), (2, 20)] {
        let row = format!("CREATE (:Trade {{id: {id}, qty: {qty}}})");
        run(&mut db, &row, &[]);
    }
    for (later, expected) in [
        ("MATCH (t:Trade) MATCH (t:Trade {qty: 20})", &[2][..]),
        ("MATCH (t:Trade {id: 1}) MATCH (t:Trade)", &[1]),
        ("MATCH (t:Trade {id: 1}) MATCH (t:Trade {qty: 20})", &[]),
    ] {
        let rows = run(&mut db, &format!("{later} RETURN t.id AS id"), &[]);
        assert_eq!(table(&rows, &["id"]), ints(expected), "{later}");
    }

    let a = node(&mut db, "(n:A {k: 1})");
    let b = node(&mut db, "(n:B)");
    relate(&mut db, &a, "R {n: 1}", &b);
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(tx, "CREATE (:Mark)", None)
        .expect("mark");
    let committed = db.commit_transaction(tx).expect("commit");
    let before = committed.commit_ts.as_raw();
    run(&mut db, "MATCH (a:A) SET a.k = 2", &[]);
    let then = format!(" AS OF TIMESTAMP {before}");
    for (k, moment, expected) in [
        (1, then.as_str(), &[1][..]),
        (2, &then, &[]),
        (1, "", &[]),
        (2, "", &[1]),
    ] {
        let statement =
            format!("MATCH (a:A) MATCH (a:A {{k: {k}}})-[r:R]->(b) RETURN r.n AS n{moment}");
        let rows = run(&mut db, &statement, &[]);
        assert_eq!(table(&rows, &["n"]), ints(expected), "{statement}");
    }
}

/// One pattern crosses a relationship once, so a name given to two of its
/// relationships is an error, found before anything is written: taken for the
/// last of them it would delete a relationship the statement does not single
/// out.
#[test]
fn a_name_given_twice_in_one_pattern_is_refused() {
    let (mut db, middle) = crossing();
    let stored = "MATCH ()-[r]->() RETURN r.n AS n";
    for statement in [
        "MATCH (x)-[r]->(h)-[r]->(y) DELETE r",
        "MATCH (h:H) WHERE id(h) = $h MATCH (x)-[r]->(h)-[r]->(y) DELETE r",
        "MATCH (h:H) WHERE id(h) = $h OPTIONAL MATCH (x)-[r]->(h)-[r]->(y) DELETE r",
        "MATCH (x)-[r:S]->(h)-[q:R]->(y)<-[r]-(z) DELETE r",
        "CREATE (:X)-[r:S {n: 8}]->(:H)-[r:R {n: 9}]->(:Y)",
    ] {
        let given = params(&[("h", middle.clone())]);
        let refused = db
            .execute_cypher_with_params(statement, given)
            .expect_err(statement)
            .to_string();
        assert!(refused.contains("relationship variable `r`"), "{refused}");
        let left = run(&mut db, stored, &[]);
        assert_eq!(table(&left, &["n"]), ints(&[1, 2, 3, 4]), "{statement}");
    }
}
