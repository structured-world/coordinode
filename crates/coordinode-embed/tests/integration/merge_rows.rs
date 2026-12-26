//! Integration tests: a MERGE of one node after other clauses. It runs for each
//! of their rows, and finds, makes and sets by what that row binds.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;

struct Graph {
    db: Database,
    _dir: tempfile::TempDir,
}

impl Graph {
    /// Three nodes `Step` of `i` 1 to 3, and with `indexed` an index over
    /// `Plain.k`, by which a pattern of that label and property is looked up.
    fn of_steps(indexed: bool) -> Self {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = Database::open(dir.path()).expect("open db");
        let mut graph = Self { db, _dir: dir };
        graph.run("CREATE (:Step {i: 1}), (:Step {i: 2}), (:Step {i: 3})");
        if indexed {
            graph.run("CREATE INDEX plain_k ON :Plain(k)");
            let plan = graph
                .db
                .explain_cypher("UNWIND [1] AS x MERGE (n:Plain {k: x})")
                .expect("explain");
            assert!(plan.contains("IndexScan("), "{plan}");
        }
        graph
    }

    fn run(&mut self, statement: &str) {
        self.db.execute_cypher(statement).expect(statement);
    }

    /// The columns `names` of what `query` returns, NULL as `None`.
    fn read<const N: usize>(&mut self, query: &str, names: [&str; N]) -> Vec<[Option<i64>; N]> {
        let rows = self.db.execute_cypher(query).expect(query);
        rows.iter()
            .map(|row| {
                names.map(|name| match row.get(name) {
                    Some(Value::Int(n)) => Some(*n),
                    Some(Value::Null) => None,
                    other => panic!("{query}: {name} is {other:?}"),
                })
            })
            .collect()
    }

    /// `k` of every node `Plain`, as a later statement reads it.
    fn kept(&mut self) -> Vec<[Option<i64>; 1]> {
        self.read("MATCH (n:Plain) RETURN n.k AS k ORDER BY k", ["k"])
    }
}

/// Each row gets the node of its own value, made where there is none and found
/// where there is. Bug prevented: the MERGE ran once with nothing bound, and
/// wrote one node whose property was NULL.
#[test]
fn a_node_is_merged_for_each_row() {
    for indexed in [false, true] {
        for source in ["UNWIND [1, 2, 3] AS x", "MATCH (s:Step) WITH s.i AS x"] {
            let mut graph = Graph::of_steps(indexed);
            let merge =
                format!("{source} MERGE (n:Plain {{k: x}}) RETURN x AS i, n.k AS k ORDER BY i");
            // The second run finds what the first one made.
            for _ in 0..2 {
                let rows = graph.read(&merge, ["i", "k"]);
                assert_eq!(rows, [1, 2, 3].map(|n| [Some(n); 2]), "{merge}");
                assert_eq!(graph.kept(), [1, 2, 3].map(|n| [Some(n)]), "{merge}");
            }
        }
    }
}

/// A row finds the node an earlier row of the statement made, and each of them
/// takes its own of the two SETs. Bug prevented: neither saw the row, so what
/// they set from it was NULL.
#[test]
fn a_repeated_value_finds_the_node_made_for_it() {
    for indexed in [false, true] {
        let mut graph = Graph::of_steps(indexed);
        let merge = "UNWIND [1, 1, 2] AS x MERGE (n:Plain {k: x}) \
                     ON CREATE SET n.made = x ON MATCH SET n.found = x * 10";
        let each = "MATCH (n:Plain) RETURN n.k AS k, n.made AS made, n.found AS found ORDER BY k";
        let columns = ["k", "made", "found"];
        graph.run(merge);
        assert_eq!(
            graph.read(each, columns),
            [[Some(1), Some(1), Some(10)], [Some(2), Some(2), None]]
        );
        graph.run(merge);
        assert_eq!(
            graph.read(each, columns),
            [[Some(1), Some(1), Some(10)], [Some(2), Some(2), Some(20)]]
        );
    }
}

/// The SETs read a node of the row, and what they return is beside it.
#[test]
fn a_merge_sets_from_the_node_of_its_row() {
    let mut graph = Graph::of_steps(false);
    let merge = "MATCH (s:Step) MERGE (n:Marked {step: s.i}) \
                 ON CREATE SET n.k = s.i ON MATCH SET n.k = s.i * 10 \
                 RETURN s.i AS i, n.k AS k ORDER BY i";
    for times in [1, 10] {
        let rows = graph.read(merge, ["i", "k"]);
        assert_eq!(rows, [1, 2, 3].map(|n| [Some(n), Some(n * times)]));
    }
}

/// A pattern that reads nothing of the rows is one node all the same: made for
/// the first and found for the others. Bug prevented: it was looked for once,
/// so the rows after the first did not find it.
#[test]
fn a_merge_of_one_node_finds_it_for_every_later_row() {
    let mut graph = Graph::of_steps(true);
    graph.run(
        "UNWIND [1, 2, 3] AS x MERGE (n:Plain {k: 5}) \
         ON CREATE SET n.times = 1 ON MATCH SET n.times = n.times + 1",
    );
    let rows = graph.read(
        "MATCH (n:Plain) RETURN n.k AS k, n.times AS times",
        ["k", "times"],
    );
    assert_eq!(rows, [[Some(5), Some(3)]]);
}

/// For no row there is no MERGE. Bug prevented: it ran all the same and made a
/// node.
#[test]
fn a_merge_after_no_rows_makes_nothing() {
    for indexed in [false, true] {
        let mut graph = Graph::of_steps(indexed);
        for merge in [
            "MATCH (s:Step {i: 9}) MERGE (n:Plain {k: 1}) RETURN n.k AS k",
            "MATCH (s:Step {i: 9}) MERGE (n:Plain {k: s.i}) RETURN n.k AS k",
            "UNWIND [] AS x MERGE (n:Plain {k: x}) RETURN n.k AS k",
        ] {
            assert_eq!(graph.read(merge, ["k"]), [[None; 1]; 0], "{merge}");
            assert_eq!(graph.kept(), [[None; 1]; 0], "{merge}");
        }
    }
}
