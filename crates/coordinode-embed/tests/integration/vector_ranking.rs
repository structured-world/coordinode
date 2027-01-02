//! Integration tests: the first rows by a vector score are the ones the full
//! order has first. Each ranking is asked with its limit written in the
//! statement, which the top-k plans answer, and given as a parameter, which
//! sorts every row, and both are held to the order worked out by hand.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;

use super::text_index::open_db;

fn floats(values: &[f64]) -> Value {
    Value::Array(values.iter().map(|v| Value::Float(*v)).collect())
}

/// The `column` of the rows `query` answers.
fn column(
    db: &mut Database,
    query: &str,
    params: &[(&str, Value)],
    column: &str,
) -> Vec<Option<Value>> {
    let params: HashMap<_, _> = params
        .iter()
        .map(|(name, value)| ((*name).to_string(), value.clone()))
        .collect();
    db.execute_cypher_with_params(query, params)
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .iter()
        .map(|row| row.get(column).cloned())
        .collect()
}

/// Ask `query` for its first `limit` rows both ways and hold `name` of them
/// to `expected`.
fn first_rows(
    db: &mut Database,
    query: &str,
    params: &[(&str, Value)],
    limit: i64,
    name: &str,
    expected: &[Value],
) {
    let expected: Vec<_> = expected.iter().cloned().map(Some).collect();
    let bound = [params, &[("k", Value::Int(limit))]].concat();
    let sorted = column(db, &format!("{query} LIMIT $k"), &bound, name);
    assert_eq!(sorted, expected, "bound limit: {query}");
    let ranked = column(db, &format!("{query} LIMIT {limit}"), params, name);
    assert_eq!(ranked, expected, "written limit {limit}: {query}");
}

/// A limit over distinct distances counts distances, not the nodes at them.
/// Before, a written limit took the nearest nodes first and left fewer
/// distances than asked for.
#[test]
fn a_limit_over_distinct_distances_counts_distances() {
    let (mut db, _dir) = open_db();
    for emb in ["[0.0, 0.0]", "[0.0, 0.0]", "[1.0, 0.0]", "[2.0, 0.0]"] {
        db.execute_cypher(&format!("CREATE (:Pair {{emb: {emb}}})"))
            .expect("create");
    }
    let query = [("q", floats(&[0.0, 0.0]))];
    for statement in [
        "MATCH (n:Pair) RETURN DISTINCT vector_distance(n.emb, $q) AS d ORDER BY d",
        "MATCH (n:Pair) WITH DISTINCT vector_distance(n.emb, $q) AS d RETURN d ORDER BY d",
    ] {
        for (limit, expected) in [
            (1, vec![0.0]),
            (2, vec![0.0, 1.0]),
            (3, vec![0.0, 1.0, 2.0]),
        ] {
            let expected: Vec<_> = expected.into_iter().map(Value::Float).collect();
            first_rows(&mut db, statement, &query, limit, "d", &expected);
        }
    }
}

/// A ranking whose second vector is the row's own compares each row with its
/// own. Before, a written limit compared every row with the first one's, and
/// a multi-vector ranking with none at all.
#[test]
fn a_ranking_by_two_vectors_of_the_row_compares_them_row_by_row() {
    let (mut db, _dir) = open_db();
    for statement in [
        "CREATE (:Pair {name: 'A', emb: [1.0, 0.0], q: [0.0, 1.0], own: [0.5, 0.0], \
         tokens: [[1.0, 0.0]], probe: [[3.0, 0.0]]})",
        "CREATE (:Pair {name: 'B', emb: [0.0, 1.0], q: [2.0, 0.0], own: [0.0, 3.0], \
         tokens: [[0.0, 1.0]], probe: [[0.0, 5.0]]})",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    for (score, order, expected) in [
        ("vector_distance(n.emb, n.q)", "", ["A", "B"]),
        ("vector_manhattan(n.emb, n.q)", "", ["A", "B"]),
        ("vector_dot(n.emb, n.own)", " DESC", ["B", "A"]),
        ("maxsim_score(n.tokens, n.probe)", " DESC", ["B", "A"]),
    ] {
        for statement in [
            format!("MATCH (n:Pair) RETURN n.name AS name, {score} AS d ORDER BY d{order}"),
            format!("MATCH (n:Pair) RETURN n.name AS name ORDER BY {score}{order}"),
            format!("MATCH (n:Pair) RETURN n, n.name AS name ORDER BY {score}{order}"),
        ] {
            for limit in 1..=2 {
                let expected = expected.map(|name| Value::String(name.into()));
                first_rows(
                    &mut db,
                    &statement,
                    &[],
                    limit,
                    "name",
                    &expected[..limit as usize],
                );
            }
        }
    }
}

/// A vector an earlier clause bound ranks the rows as the same vector written
/// in the call does.
#[test]
fn a_ranking_reads_a_vector_bound_by_an_earlier_clause() {
    let (mut db, _dir) = open_db();
    for (name, emb) in [("near", "[1.0, 0.0]"), ("far", "[5.0, 0.0]")] {
        db.execute_cypher(&format!(
            "CREATE (:Pair {{name: '{name}', emb: {emb}, tokens: [{emb}]}})"
        ))
        .expect("create");
    }
    let params = [
        ("q", floats(&[1.0, 0.0])),
        ("t", Value::Array(vec![floats(&[1.0, 0.0])])),
    ];
    for (bound, score, first) in [
        ("$q", "vector_distance(n.emb, q)", "near"),
        ("$t", "maxsim_score(n.tokens, q) DESC", "far"),
    ] {
        let statement =
            format!("WITH {bound} AS q MATCH (n:Pair) RETURN n.name AS name ORDER BY {score}");
        let expected = [Value::String(first.into())];
        first_rows(&mut db, &statement, &params, 1, "name", &expected);
    }
}

/// A row without tokens, or every row when the query has none, scores NULL
/// and comes first descending, as in any other order. Before, a written limit
/// left such rows out.
#[test]
fn a_multi_vector_ranking_orders_rows_without_a_score() {
    let (mut db, _dir) = open_db();
    for statement in [
        "CREATE (:Pair {name: 'low', tokens: [[1.0, 0.0]]})",
        "CREATE (:Pair {name: 'none'})",
        "CREATE (:Pair {name: 'high', tokens: [[2.0, 0.0]]})",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    let statement = "MATCH (n:Pair) RETURN n.name AS name ORDER BY maxsim_score(n.tokens, $q) DESC";
    let names =
        |names: &[&str]| -> Vec<_> { names.iter().map(|n| Value::String((*n).into())).collect() };
    let query = [("q", Value::Array(vec![floats(&[1.0, 0.0])]))];
    for (limit, expected) in [
        (1, names(&["none"])),
        (2, names(&["none", "high"])),
        (3, names(&["none", "high", "low"])),
    ] {
        first_rows(&mut db, statement, &query, limit, "name", &expected);
    }
    let absent = [("q", Value::Null)];
    first_rows(
        &mut db,
        statement,
        &absent,
        2,
        "name",
        &names(&["low", "none"]),
    );
}

/// Vectors written as lists, under no index, are fused by cosine on a node
/// and on a relationship, as the vector functions read them. Before, the
/// statement was refused for holding no vectors.
#[test]
fn a_fusion_reads_vectors_written_as_lists() {
    let (mut db, _dir) = open_db();
    for (name, emb) in [("far", "[0.0, 1.0]"), ("near", "[2.0, 0.0]")] {
        db.execute_cypher(&format!(
            "CREATE (:From)-[:TO {{name: '{name}', emb: {emb}}}]->\
             (:Spot {{name: '{name}', emb: {emb}}})"
        ))
        .expect("create");
    }
    for pattern in ["(x:Spot)", "(:From)-[x:TO]->(:Spot)"] {
        let statement = format!(
            "MATCH {pattern} RETURN x.name AS name \
             ORDER BY rrf_score([x.emb], {{vector: $q}}) DESC"
        );
        let found = column(&mut db, &statement, &[("q", floats(&[1.0, 0.0]))], "name");
        let expected = ["near", "far"].map(|n| Some(Value::String(n.into())));
        assert_eq!(found, expected, "{pattern}");
    }
}

const PAPER_EMB: &str = "CREATE VECTOR INDEX paper_emb ON :Paper(emb) \
                         OPTIONS { metric: \"cosine\", dimensions: 2 }";

/// A fusion query given whole as a parameter names its vector and its text
/// as the map written in the call does. Before, each method was given the
/// whole map and the statement was refused.
#[test]
fn a_fusion_query_bound_whole_ranks_as_the_written_map() {
    let (mut db, _dir) = open_db();
    for statement in [
        "CREATE TEXT INDEX paper_text ON :Paper(title) LANGUAGE \"en\"",
        PAPER_EMB,
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    for (name, title, emb) in [
        ("both", "hybrid search", "[1.0, 0.0]"),
        ("vector", "graph storage", "[0.9, 0.1]"),
        ("neither", "query planner", "[0.0, 1.0]"),
    ] {
        db.execute_cypher(&format!(
            "CREATE (:Paper {{name: '{name}', title: '{title}', emb: {emb}}})"
        ))
        .expect("create");
    }
    let (vector, text) = (floats(&[1.0, 0.0]), Value::String("hybrid".into()));
    let whole = Value::Map(
        [
            ("vector".to_string(), vector.clone()),
            ("text".to_string(), text.clone()),
        ]
        .into(),
    );
    let weights = ", {vector: 0.5, text: 0.5}";
    for (function, weights) in [
        ("rrf_score", ""),
        ("cc_score", weights),
        ("dbsf_score", weights),
    ] {
        let statement = |query: &str| {
            format!(
                "MATCH (n:Paper) RETURN n.name AS name, \
                 {function}([n.emb, n.title], {query}{weights}) AS score ORDER BY score DESC"
            )
        };
        let (written, bound) = (statement("{vector: $v, text: $t}"), statement("$q"));
        let parts = [("v", vector.clone()), ("t", text.clone())];
        let given = [("q", whole.clone())];
        for name in ["name", "score"] {
            assert_eq!(
                column(&mut db, &bound, &given, name),
                column(&mut db, &written, &parts, name),
                "{function} {name}"
            );
        }
        let names = column(&mut db, &bound, &given, "name");
        let expected = ["both", "vector", "neither"].map(|n| Some(Value::String(n.into())));
        assert_eq!(names, expected, "{function}");
    }
}

/// A method whose part the bound query does not hold is refused by name, as
/// when the written map leaves it out.
#[test]
fn a_fusion_query_without_a_methods_part_is_refused() {
    let (mut db, _dir) = open_db();
    for statement in [PAPER_EMB, "CREATE (:Paper {emb: [1.0, 0.0]})"] {
        db.execute_cypher(statement).expect(statement);
    }
    for query in [
        Value::Map([("text".to_string(), Value::String("hybrid".into()))].into()),
        Value::Null,
    ] {
        let refused = db
            .execute_cypher_with_params(
                "MATCH (n:Paper) RETURN rrf_score([n.emb], $q) AS score",
                HashMap::from([("q".to_string(), query)]),
            )
            .expect_err("no vector to rank by")
            .to_string();
        assert!(refused.contains("no `vector` key"), "{refused}");
    }
}
