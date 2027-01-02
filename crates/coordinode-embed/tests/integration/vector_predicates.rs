//! Integration tests: a vector condition in WHERE means what it says,
//! whichever plan evaluates it. Each condition is asked with its threshold
//! written in the statement and given as a parameter, and both are held to
//! the exact score.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::collections::HashMap;

use coordinode_core::graph::types::Value;
use coordinode_embed::Database;
use coordinode_query::executor::row::Row;

use super::text_index::{open_db, write_in_view};

fn floats(values: &[f64]) -> Value {
    Value::Array(values.iter().map(|v| Value::Float(*v)).collect())
}

fn asked(db: &mut Database, query: &str, params: &[(&str, Value)]) -> Vec<Row> {
    let params: HashMap<_, _> = params
        .iter()
        .map(|(name, value)| ((*name).to_string(), value.clone()))
        .collect();
    db.execute_cypher_with_params(query, params)
        .unwrap_or_else(|e| panic!("{query}: {e}"))
}

/// The `name` column of the rows `query` answers.
fn names(db: &mut Database, query: &str, params: &[(&str, Value)]) -> Vec<String> {
    asked(db, query, params)
        .iter()
        .map(|row| match row.get("name") {
            Some(Value::String(name)) => name.clone(),
            other => panic!("{query}: name is {other:?}"),
        })
        .collect()
}

/// Every vector function against a threshold its score is exactly at, and one
/// on either side of it: `<=` and `>=` take the equal score, `<` and `>` do
/// not, on a node and on a relationship, the threshold written or bound, one
/// statement answering for one bound threshold after another. Before, a
/// written `<=` was taken for `<` and a written `>=` for `>`.
#[test]
fn a_threshold_takes_an_equal_score_only_when_the_comparison_does() {
    let (mut db, _dir) = open_db();
    write_in_view(
        &mut db,
        [
            "CREATE (:From {name: 'f'})-[:TO {name: 'e', emb: [1.0, 0.0]}]->\
          (:Spot {name: 'n', emb: [1.0, 0.0]})",
        ],
    );
    let query = ("q", floats(&[1.0, 0.0]));
    for (pattern, held) in [("(x:Spot)", "n"), ("(:From)-[x:TO]->(:Spot)", "e")] {
        for (function, score) in [
            ("vector_distance", 0.0),
            ("vector_manhattan", 0.0),
            ("vector_similarity", 1.0),
            ("vector_dot", 1.0),
        ] {
            for (comparison, below, equal, above) in [
                ("<", false, false, true),
                ("<=", false, true, true),
                (">", true, false, false),
                (">=", true, true, false),
            ] {
                let statement = |threshold: &str| {
                    format!(
                        "MATCH {pattern} WHERE {function}(x.emb, $q) {comparison} {threshold} \
                         RETURN x.name AS name"
                    )
                };
                for (threshold, passes) in
                    [(score - 0.5, below), (score, equal), (score + 0.5, above)]
                {
                    let expected = if passes { vec![held] } else { Vec::new() };
                    let case = format!("{pattern} {function} {comparison} {threshold}");
                    let written = statement(&format!("{threshold:?}"));
                    assert_eq!(
                        names(&mut db, &written, std::slice::from_ref(&query)),
                        expected,
                        "written: {case}"
                    );
                    let bound = [query.clone(), ("t", Value::Float(threshold))];
                    assert_eq!(
                        names(&mut db, &statement("$t"), &bound),
                        expected,
                        "bound: {case}"
                    );
                }
            }
        }
    }
}

/// A threshold that is no number compares with no score: no row passes, as
/// under any other comparison.
#[test]
fn a_threshold_that_is_no_number_passes_no_row() {
    let (mut db, _dir) = open_db();
    write_in_view(&mut db, ["CREATE (:Spot {name: 'n', emb: [1.0, 0.0]})"]);
    let statement = "MATCH (x:Spot) WHERE vector_dot(x.emb, $q) >= $t RETURN x.name AS name";
    for (threshold, expected) in [
        (Value::Null, Vec::new()),
        (Value::String("0".into()), Vec::new()),
        (Value::Int(1), vec!["n"]),
    ] {
        let params = [("q", floats(&[1.0, 0.0])), ("t", threshold.clone())];
        assert_eq!(
            names(&mut db, statement, &params),
            expected,
            "{threshold:?}"
        );
    }
}

/// A property weighing the score weighs it on a relationship as on a node,
/// the threshold written or bound. Before, the weight of a relationship was
/// dropped and the bare score compared.
#[test]
fn a_weight_on_the_score_counts_on_a_relationship() {
    let (mut db, _dir) = open_db();
    write_in_view(
        &mut db,
        [("light", "0.25"), ("full", "1.0"), ("whole", "1")].map(|(name, weight)| {
            format!(
                "CREATE (:From)-[:TO {{name: '{name}', emb: [1.0, 0.0], weight: {weight}}}]->\
                 (:Spot {{name: '{name}', emb: [1.0, 0.0], weight: {weight}}})"
            )
        }),
    );
    for pattern in ["(x:Spot)", "(:From)-[x:TO]->(:Spot)"] {
        for score in [
            "vector_dot(x.emb, $q) * x.weight",
            "x.weight * vector_dot(x.emb, $q)",
        ] {
            let statement = |threshold: &str| {
                format!(
                    "MATCH {pattern} WHERE {score} > {threshold} \
                     RETURN x.name AS name ORDER BY name"
                )
            };
            let query = ("q", floats(&[1.0, 0.0]));
            for (threshold, expected) in [
                (0.5, vec!["full", "whole"]),
                (0.2, vec!["full", "light", "whole"]),
            ] {
                let case = format!("{pattern} {score} > {threshold}");
                let written = statement(&format!("{threshold:?}"));
                assert_eq!(
                    names(&mut db, &written, std::slice::from_ref(&query)),
                    expected,
                    "written: {case}"
                );
                let bound = [query.clone(), ("t", Value::Float(threshold))];
                assert_eq!(
                    names(&mut db, &statement("$t"), &bound),
                    expected,
                    "bound: {case}"
                );
            }
        }
    }
}

/// A weight that is absent or no number makes the weighted score NULL, as in
/// any arithmetic, and NULL passes no comparison. Before, a written threshold
/// took the bare score of such a node while a bound one dropped the node.
#[test]
fn a_score_without_its_weight_passes_no_threshold() {
    let (mut db, _dir) = open_db();
    write_in_view(
        &mut db,
        ["", ", weight: 'heavy'"].map(|weight| {
            format!(
                "CREATE (:From)-[:TO {{name: 'e', emb: [1.0, 0.0]{weight}}}]->\
                 (:Spot {{name: 'n', emb: [1.0, 0.0]{weight}}})"
            )
        }),
    );
    let query = ("q", floats(&[1.0, 0.0]));
    for pattern in ["(x:Spot)", "(:From)-[x:TO]->(:Spot)"] {
        for comparison in ["> 0.5", "< 2.0", "> $low"] {
            let statement = format!(
                "MATCH {pattern} WHERE vector_dot(x.emb, $q) * x.weight {comparison} \
                 RETURN x.name AS name"
            );
            let params = [query.clone(), ("low", Value::Float(0.5))];
            assert!(
                names(&mut db, &statement, &params).is_empty(),
                "{statement}"
            );
        }
    }
}

/// What a condition inside OPTIONAL MATCH or EXISTS reads of the row outside,
/// the weight, the vector or a part of the query vector, is that row's own,
/// the threshold written or bound. Bug prevented: the outer value read as
/// NULL, and every outer row was given back as having no match.
#[test]
fn a_condition_reads_the_row_outside_its_pattern() {
    let (mut db, _dir) = open_db();
    write_in_view(
        &mut db,
        [
            "CREATE (:Owner {name: 'heavy', weight: 1.0, emb: [1.0, 0.0]})",
            "CREATE (:Owner {name: 'light', weight: 0.25, emb: [0.25, 0.0]})",
            "CREATE (:From)-[:TO {emb: [1.0, 0.0]}]->(:Spot {emb: [1.0, 0.0]})",
        ],
    );
    let query = ("q", floats(&[1.0, 0.0]));
    for pattern in ["(x:Spot)", "(:From)-[x:TO]->(:Spot)"] {
        for score in [
            "vector_dot(x.emb, $q) * a.weight",
            "a.weight * vector_dot(x.emb, $q)",
            "vector_dot(a.emb, $q)",
            "vector_dot(x.emb, [a.weight, 0.0])",
        ] {
            for threshold in ["0.5", "$t"] {
                let condition = format!("{pattern} WHERE {score} > {threshold}");
                let params = [query.clone(), ("t", Value::Float(0.5))];
                let optional = format!(
                    "MATCH (a:Owner) OPTIONAL MATCH {condition} \
                     WITH a, count(x) AS found WHERE found = 1 RETURN a.name AS name"
                );
                assert_eq!(names(&mut db, &optional, &params), ["heavy"], "{optional}");
                let exists = format!(
                    "MATCH (a:Owner) WHERE EXISTS {{ MATCH {condition} }} RETURN a.name AS name"
                );
                assert_eq!(names(&mut db, &exists, &params), ["heavy"], "{exists}");
            }
        }
    }
}

/// A threshold on the left and one below zero are thresholds like any other:
/// they keep the rows they should and leave the score to the blend. Before,
/// the blend of such a statement was refused.
#[test]
fn a_threshold_on_the_left_or_below_zero_leaves_its_score_to_the_blend() {
    let (mut db, _dir) = open_db();
    write_in_view(&mut db, ["CREATE (:Spot {name: 'n', emb: [1.0, 0.0]})"]);
    for (condition, passes) in [
        ("0.5 < vector_dot(n.emb, $q)", true),
        ("1.0 <= vector_dot(n.emb, $q)", true),
        ("1.0 < vector_dot(n.emb, $q)", false),
        ("1.0 >= vector_dot(n.emb, $q)", true),
        ("0.5 > vector_dot(n.emb, $q)", false),
        ("$t < vector_dot(n.emb, $q)", true),
        ("vector_dot(n.emb, $q) > -0.5", true),
        ("vector_dot(n.emb, $q) < -0.5", false),
        ("vector_dot(n.emb, $q) > -$t", true),
    ] {
        let statement =
            format!("MATCH (n:Spot) WHERE {condition} RETURN hybrid_score(n, $q) AS score");
        let params = [("q", floats(&[1.0, 0.0])), ("t", Value::Float(0.5))];
        let scores: Vec<_> = asked(&mut db, &statement, &params)
            .iter()
            .map(|row| row.get("score").cloned())
            .collect();
        let expected = if passes {
            vec![Some(Value::Float(1.0))]
        } else {
            Vec::new()
        };
        assert_eq!(scores, expected, "{condition}");
    }
}

/// The blend of a row reads the vector score whether the threshold that
/// scored it was written or bound, and follows the values of each call.
/// Before, a bound threshold left no vector score: the blend was the text
/// score alone, and without a text search the statement was refused.
#[test]
fn a_bound_threshold_leaves_its_score_to_the_blend() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX paper_text ON :Paper(title) LANGUAGE \"en\"")
        .expect("create text index");
    write_in_view(
        &mut db,
        [("a", "[1.0, 0.0]"), ("b", "[0.5, 0.0]")].map(|(key, emb)| {
            format!("CREATE (:Paper {{key: '{key}', title: 'hybrid search', emb: {emb}}})")
        }),
    );
    let both = "text_match(n.title, 'hybrid')";
    for (and_text, weights) in [
        (format!(" AND {both}"), ", {vector: 1.0, text: 0.0}"),
        (format!(" AND {both}"), ", {vector: 0.5, text: 0.5}"),
        (format!(" AND {both}"), ""),
        (String::new(), ""),
    ] {
        let statement = |threshold: &str| {
            format!(
                "MATCH (n:Paper) WHERE vector_dot(n.emb, $q) > {threshold}{and_text} \
                 RETURN n.key AS key, hybrid_score(n, $q{weights}) AS score ORDER BY key"
            )
        };
        for (query, threshold, found) in [
            ([1.0, 0.0], 0.0, 2),
            ([1.0, 0.0], 0.75, 1),
            ([0.5, 0.0], 0.0, 2),
        ] {
            let query = ("q", floats(&query));
            let written = asked(
                &mut db,
                &statement(&format!("{threshold:?}")),
                std::slice::from_ref(&query),
            );
            assert_eq!(written.len(), found);
            let bound = asked(
                &mut db,
                &statement("$min"),
                &[query, ("min", Value::Float(threshold))],
            );
            assert_eq!(bound, written, "{and_text}{weights} > {threshold}");
        }
    }
    let alone = asked(
        &mut db,
        "MATCH (n:Paper) WHERE vector_dot(n.emb, $q) > $min AND text_match(n.title, 'hybrid') \
         RETURN hybrid_score(n, $q, {vector: 1.0, text: 0.0}) AS score ORDER BY score DESC",
        &[("q", floats(&[1.0, 0.0])), ("min", Value::Float(0.0))],
    );
    let scores: Vec<_> = alone.iter().map(|r| r.get("score").cloned()).collect();
    assert_eq!(scores, [Some(Value::Float(1.0)), Some(Value::Float(0.5))]);
}

/// What weighs the score in the condition, a property, a number or a
/// parameter, decides which rows pass and leaves the bare score to the blend,
/// each call by its own values. Before, a number or a parameter left no
/// vector score: the blend was the text score alone.
#[test]
fn a_weight_of_any_kind_leaves_the_bare_score_to_the_blend() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX paper_text ON :Paper(title) LANGUAGE \"en\"")
        .expect("create text index");
    write_in_view(
        &mut db,
        ["[1.0, 0.0]", "[0.5, 0.0]"].map(|emb| {
            format!("CREATE (:Paper {{title: 'hybrid search', emb: {emb}, weight: 0.5}})")
        }),
    );
    for (scored, weight, min, expected) in [
        ("vector_dot(n.emb, $q) * n.weight", 0.5, 0.0, vec![1.0, 0.5]),
        ("vector_dot(n.emb, $q) * 0.5", 0.5, 0.0, vec![1.0, 0.5]),
        ("0.5 * vector_dot(n.emb, $q)", 0.5, 0.3, vec![1.0]),
        ("vector_dot(n.emb, $q) * $w", 0.5, 0.0, vec![1.0, 0.5]),
        ("vector_dot(n.emb, $q) * $w", 0.5, 0.3, vec![1.0]),
        ("vector_dot(n.emb, $q) * $w", 1.0, 0.3, vec![1.0, 0.5]),
        ("$w * vector_dot(n.emb, $q)", 0.25, 0.3, vec![]),
        ("vector_dot(n.emb, $q) * -$w", -1.0, 0.3, vec![1.0, 0.5]),
    ] {
        let statement = format!(
            "MATCH (n:Paper) WHERE {scored} > $min AND text_match(n.title, 'hybrid') \
             RETURN hybrid_score(n, $q, {{vector: 1.0, text: 0.0}}) AS score \
             ORDER BY score DESC"
        );
        let params = [
            ("q", floats(&[1.0, 0.0])),
            ("w", Value::Float(weight)),
            ("min", Value::Float(min)),
        ];
        let scores: Vec<_> = asked(&mut db, &statement, &params)
            .iter()
            .map(|row| row.get("score").cloned())
            .collect();
        let expected: Vec<_> = expected
            .into_iter()
            .map(|score| Some(Value::Float(score)))
            .collect();
        assert_eq!(scores, expected, "{scored} > {min}, weight {weight}");
    }
}

/// Weights are numbers: whole ones count as written, in the statement and
/// from parameters. Before, a whole weight was passed over for the default.
#[test]
fn whole_weights_count_in_the_blend() {
    let (mut db, _dir) = open_db();
    write_in_view(
        &mut db,
        [
            "CREATE TEXT INDEX paper_text ON :Paper(title) LANGUAGE \"en\"",
            "CREATE (:Paper {title: 'hybrid search', emb: [1.0, 0.0]})",
        ],
    );
    let query = ("q", floats(&[1.0, 0.0]));
    let score = |db: &mut Database, weights: &str, params: &[(&str, Value)]| {
        asked(
            db,
            &format!(
                "MATCH (n:Paper) \
                 WHERE vector_dot(n.emb, $q) > 0.0 AND text_match(n.title, 'hybrid') \
                 RETURN hybrid_score(n, $q, {weights}) AS score"
            ),
            params,
        )[0]
        .get("score")
        .cloned()
    };
    for (vector, text) in [(1, 0), (0, 1), (2, 3)] {
        let real = score(
            &mut db,
            &format!("{{vector: {vector}.0, text: {text}.0}}"),
            std::slice::from_ref(&query),
        );
        let whole = format!("{{vector: {vector}, text: {text}}}");
        assert_eq!(
            score(&mut db, &whole, std::slice::from_ref(&query)),
            real,
            "{whole}"
        );
        let bound = [
            query.clone(),
            ("v", Value::Int(vector)),
            ("t", Value::Int(text)),
        ];
        assert_eq!(
            score(&mut db, "{vector: $v, text: $t}", &bound),
            real,
            "bound {whole}"
        );
    }
}
