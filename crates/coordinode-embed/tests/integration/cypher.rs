//! Integration tests: Cypher query execution.
//!
//! Tests the full pipeline: parse → plan → execute for various Cypher constructs.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use coordinode_embed::Database;

fn open_db() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open db");
    (db, dir)
}

fn seed_graph(db: &mut Database) {
    db.execute_cypher("CREATE (a:Person {name: 'Alice', age: 30})")
        .expect("seed alice");
    db.execute_cypher("CREATE (b:Person {name: 'Bob', age: 25})")
        .expect("seed bob");
    db.execute_cypher("CREATE (c:Person {name: 'Charlie', age: 35})")
        .expect("seed charlie");
}

fn seed_graph_with_relationships(db: &mut Database) {
    // Create nodes + relationships in a single CREATE pattern
    db.execute_cypher(
        "CREATE (a:Person {name: 'Alice', age: 30})-[:FRIEND]->(b:Person {name: 'Bob', age: 25})-[:FRIEND]->(c:Person {name: 'Charlie', age: 35})",
    )
    .expect("seed graph with rels");
}

// ── ORDER BY ────────────────────────────────────────────────────────

#[test]
fn order_by_ascending() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) RETURN n.name ORDER BY n.age")
        .expect("order by");
    assert_eq!(rows.len(), 3);
}

#[test]
fn order_by_descending() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) RETURN n.name ORDER BY n.age DESC")
        .expect("order by desc");
    assert_eq!(rows.len(), 3);
}

// ── LIMIT / SKIP ────────────────────────────────────────────────────

#[test]
fn limit_results() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) RETURN n.name LIMIT 2")
        .expect("limit");
    assert_eq!(rows.len(), 2);
}

#[test]
fn skip_results() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) RETURN n.name SKIP 1")
        .expect("skip");
    assert_eq!(rows.len(), 2);
}

#[test]
fn skip_and_limit() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) RETURN n.name SKIP 1 LIMIT 1")
        .expect("skip+limit");
    assert_eq!(rows.len(), 1);
}

// ── WHERE ───────────────────────────────────────────────────────────

#[test]
fn where_equality() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) WHERE n.name = 'Alice' RETURN n")
        .expect("where eq");
    assert_eq!(rows.len(), 1);
}

#[test]
fn where_comparison() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) WHERE n.age >= 30 RETURN n.name")
        .expect("where cmp");
    assert_eq!(rows.len(), 2); // Alice (30) and Charlie (35)
}

#[test]
fn where_and() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) WHERE n.age > 20 AND n.age < 30 RETURN n.name")
        .expect("where and");
    assert_eq!(rows.len(), 1); // Bob (25)
}

#[test]
fn where_or() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher(
            "MATCH (n:Person) WHERE n.name = 'Alice' OR n.name = 'Charlie' RETURN n.name",
        )
        .expect("where or");
    assert_eq!(rows.len(), 2);
}

// ── Aggregation ─────────────────────────────────────────────────────

#[test]
fn count_all() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) RETURN count(n)")
        .expect("count");
    assert_eq!(rows.len(), 1);
}

#[test]
fn sum_values() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) RETURN sum(n.age)")
        .expect("sum");
    assert_eq!(rows.len(), 1); // 30 + 25 + 35 = 90
}

#[test]
fn min_max() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) RETURN min(n.age), max(n.age)")
        .expect("min/max");
    assert_eq!(rows.len(), 1);
}

// ── Relationship traversal ──────────────────────────────────────────

#[test]
fn traverse_outgoing() {
    let (mut db, _dir) = open_db();
    seed_graph_with_relationships(&mut db);
    // Relationship traversal requires adjacency list lookup in physical executor.
    // Test that the query doesn't error (even if results vary by executor phase).
    let result = db.execute_cypher("MATCH (a:Person {name: 'Alice'})-[:FRIEND]->(b) RETURN b.name");
    assert!(result.is_ok(), "traversal should not error");
}

#[test]
fn traverse_two_hops() {
    let (mut db, _dir) = open_db();
    seed_graph_with_relationships(&mut db);
    let result = db.execute_cypher(
        "MATCH (a:Person {name: 'Alice'})-[:FRIEND]->(b)-[:FRIEND]->(c) RETURN c.name",
    );
    assert!(result.is_ok(), "2-hop traversal should not error");
}

// ── EXPLAIN ─────────────────────────────────────────────────────────

#[test]
fn explain_plan() {
    let (db, _dir) = open_db();
    let plan = db
        .explain_cypher("MATCH (n:Person) RETURN n")
        .expect("explain");
    assert!(plan.contains("NodeScan"));
}

// ── Error handling ──────────────────────────────────────────────────

#[test]
fn parse_error_on_invalid_syntax() {
    let (mut db, _dir) = open_db();
    let result = db.execute_cypher("INVALID SYNTAX");
    assert!(result.is_err());
}

#[test]
fn semantic_error_on_undefined_variable() {
    let (mut db, _dir) = open_db();
    let result = db.execute_cypher("MATCH (n) RETURN m");
    assert!(result.is_err());
}

// ── WITH ────────────────────────────────────────────────────────────

#[test]
fn with_clause_pipeline() {
    let (mut db, _dir) = open_db();
    seed_graph(&mut db);
    let rows = db
        .execute_cypher("MATCH (n:Person) WITH n.name AS name WHERE name = 'Alice' RETURN name")
        .expect("with");
    assert_eq!(rows.len(), 1);
}

// ── UNWIND ──────────────────────────────────────────────────────────

#[test]
fn unwind_list() {
    let (mut db, _dir) = open_db();
    let rows = db
        .execute_cypher("UNWIND [1, 2, 3] AS x RETURN x")
        .expect("unwind");
    // UNWIND should expand list into individual rows
    assert!(!rows.is_empty());
}

// --- Parameterized Query Tests ---

use coordinode_core::graph::types::Value;
use std::collections::HashMap;

#[test]
fn param_binding_in_where() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (n:User {name: 'Alice', age: 30})")
        .expect("create alice");
    db.execute_cypher("CREATE (n:User {name: 'Bob', age: 25})")
        .expect("create bob");

    let mut params = HashMap::new();
    params.insert("name".to_string(), Value::String("Alice".to_string()));

    let rows = db
        .execute_cypher_with_params(
            "MATCH (n:User) WHERE n.name = $name RETURN n.name, n.age",
            params,
        )
        .expect("param query");

    assert_eq!(rows.len(), 1, "should find exactly Alice");
    assert_eq!(
        rows[0].get("n.name"),
        Some(&Value::String("Alice".to_string()))
    );
}

#[test]
fn param_binding_in_create() {
    let (mut db, _dir) = open_db();

    let mut params = HashMap::new();
    params.insert("name".to_string(), Value::String("Charlie".to_string()));
    params.insert("age".to_string(), Value::Int(35));

    db.execute_cypher_with_params("CREATE (n:User {name: $name, age: $age})", params)
        .expect("create with params");

    let rows = db
        .execute_cypher("MATCH (n:User {name: 'Charlie'}) RETURN n.age")
        .expect("verify");

    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("n.age"), Some(&Value::Int(35)));
}

#[test]
fn param_binding_multiple_params() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (n:Product {name: 'Widget', price: 10})")
        .expect("create");
    db.execute_cypher("CREATE (n:Product {name: 'Gadget', price: 20})")
        .expect("create");
    db.execute_cypher("CREATE (n:Product {name: 'Doohickey', price: 30})")
        .expect("create");

    let mut params = HashMap::new();
    params.insert("min_price".to_string(), Value::Int(15));
    params.insert("max_price".to_string(), Value::Int(25));

    let rows = db
        .execute_cypher_with_params(
            "MATCH (n:Product) WHERE n.price > $min_price AND n.price < $max_price RETURN n.name",
            params,
        )
        .expect("range query");

    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("n.name"),
        Some(&Value::String("Gadget".to_string()))
    );
}

#[test]
fn param_binding_empty_params_works() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (n:Test {v: 1})").expect("create");

    // Empty params map should work like regular execute_cypher
    let rows = db
        .execute_cypher_with_params("MATCH (n:Test) RETURN n.v", HashMap::new())
        .expect("empty params");

    assert_eq!(rows.len(), 1);
}

#[test]
fn param_binding_unresolved_param_is_null() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (n:Item {name: 'test'})")
        .expect("create");

    // Query uses $missing which is not in params → should be Null
    let rows = db
        .execute_cypher_with_params("MATCH (n:Item) RETURN $missing AS val", HashMap::new())
        .expect("unresolved param");

    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("val"), Some(&Value::Null));
}

#[test]
fn param_binding_vector_param() {
    let (mut db, _dir) = open_db();

    let mut params = HashMap::new();
    params.insert("embedding".to_string(), Value::Vector(vec![1.0, 0.0, 0.0]));

    db.execute_cypher_with_params(
        "CREATE (n:Doc {title: 'test', embedding: $embedding})",
        params,
    )
    .expect("create with vector param");

    let rows = db
        .execute_cypher("MATCH (n:Doc {title: 'test'}) RETURN n.embedding")
        .expect("verify");

    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("n.embedding"),
        Some(&Value::Vector(vec![1.0, 0.0, 0.0]))
    );
}

#[test]
fn multi_vector_persists_and_scores_via_maxsim() {
    // Pins the end-to-end ColBERT-style late-interaction path:
    //   1. CREATE a node whose property is a Value::MultiVector parameter
    //   2. MATCH reads it back as Value::MultiVector
    //   3. RETURN maxsim_score(n.tokens, $q) computes the score
    // The Node store path is plain rmp-serde MessagePack on the Value
    // enum, so the new MultiVector variant rides through transparently
    // with no dedicated partition. This test will fail loudly if
    // anything in the encode / decode / scalar dispatch ever stops
    // round-tripping the matrix.
    let (mut db, _dir) = open_db();

    let doc_tokens = Value::MultiVector(vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.5, 0.5]]);
    let query_tokens = Value::MultiVector(vec![vec![1.0, 0.0], vec![0.0, 1.0]]);

    let mut create_params = HashMap::new();
    create_params.insert("tokens".to_string(), doc_tokens.clone());
    db.execute_cypher_with_params("CREATE (d:Doc {id: 1, tokens: $tokens})", create_params)
        .expect("create with multi-vector param");

    // Round-trip read confirms persistence.
    let rows = db
        .execute_cypher("MATCH (d:Doc {id: 1}) RETURN d.tokens")
        .expect("read back");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("d.tokens"), Some(&doc_tokens));

    // Score via the scalar through the full Cypher evaluator.
    let mut score_params = HashMap::new();
    score_params.insert("q".to_string(), query_tokens);
    let rows = db
        .execute_cypher_with_params(
            "MATCH (d:Doc {id: 1}) RETURN maxsim_score(d.tokens, $q) AS s",
            score_params,
        )
        .expect("score");
    assert_eq!(rows.len(), 1);
    // Hand-computed: q0 . d* max = 1.0, q1 . d* max = 1.0, sum = 2.0
    let Some(Value::Float(s)) = rows[0].get("s") else {
        unreachable!("expected Float score, got {:?}", rows[0].get("s"));
    };
    assert!((s - 2.0).abs() < 1e-5, "got s={s}");
}

#[test]
fn maxsim_top_k_picks_best_docs_descending() {
    // Pins the MaxSimTopK planner rewrite: a query of shape
    //   MATCH (d:Doc) RETURN d.id, maxsim_score(d.tokens, $q)
    //   ORDER BY ... DESC LIMIT k
    // routes through the heap-based MaxSimTopK executor, returns
    // exactly k rows in descending score order, and tags every
    // surviving row.
    let (mut db, _dir) = open_db();

    let query_tokens = Value::MultiVector(vec![vec![1.0, 0.0], vec![0.0, 1.0]]);

    // Three docs with deliberately distinct expected scores against
    // the query [[1,0],[0,1]]:
    //   d1 = [[1,0],[0,1]]       -> 1.0 + 1.0 = 2.0   (best)
    //   d2 = [[0.5,0.5],[0,1]]   -> 0.5 + 1.0 = 1.5   (middle)
    //   d3 = [[0.1,0.1]]         -> 0.1 + 0.1 = 0.2   (worst)
    for (id, tokens) in [
        (1i64, vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
        (2, vec![vec![0.5, 0.5], vec![0.0, 1.0]]),
        (3, vec![vec![0.1, 0.1]]),
    ] {
        let mut params = HashMap::new();
        params.insert("id".to_string(), Value::Int(id));
        params.insert("tokens".to_string(), Value::MultiVector(tokens));
        db.execute_cypher_with_params("CREATE (d:Doc {id: $id, tokens: $tokens})", params)
            .expect("create doc");
    }

    let mut params = HashMap::new();
    params.insert("q".to_string(), query_tokens);
    let rows = db
        .execute_cypher_with_params(
            "MATCH (d:Doc)
             RETURN d, d.id AS id, maxsim_score(d.tokens, $q) AS s
             ORDER BY maxsim_score(d.tokens, $q) DESC
             LIMIT 2",
            params,
        )
        .expect("maxsim top-k");

    assert_eq!(rows.len(), 2, "LIMIT 2 must produce exactly 2 rows");

    // Top row must be d1 (score 2.0); second must be d2 (score 1.5).
    assert_eq!(rows[0].get("id"), Some(&Value::Int(1)));
    assert_eq!(rows[1].get("id"), Some(&Value::Int(2)));
    let Some(Value::Float(s0)) = rows[0].get("s") else {
        unreachable!("expected Float score on row 0");
    };
    let Some(Value::Float(s1)) = rows[1].get("s") else {
        unreachable!("expected Float score on row 1");
    };
    assert!(s0 > s1, "row 0 score {s0} must exceed row 1 score {s1}");
    assert!((s0 - 2.0).abs() < 1e-5);
    assert!((s1 - 1.5).abs() < 1e-5);
}

/// Rows ranked by a distance under an alias keep what they bind, also where the
/// alias is the name of the node, and equal rows of a DISTINCT are given once
/// before LIMIT counts them.
#[test]
fn a_ranking_by_an_alias_hides_nothing_and_counts_distinct_rows() {
    let (mut db, _dir) = open_db();
    for (title, e) in [
        ("far", "[1.0, 1.0]"),
        ("near", "[1.0, 0.0]"),
        ("same", "[1.0, 0.0]"),
    ] {
        db.execute_cypher(&format!("CREATE (:T {{title: '{title}', e: {e}}})"))
            .expect("create");
    }
    let key = "vector_distance(n.e, [1.0, 0.0])";
    let mut rows = |query: &str| db.execute_cypher(query).expect(query);
    let ids = rows("MATCH (n:T) WHERE n.title <> 'far' RETURN id(n) AS id ORDER BY id");
    let ids: Vec<_> = ids.iter().map(|row| row["id"].clone()).collect();

    for items in [
        format!("n AS original, {key} AS n"),
        format!("{key} AS n, n AS original"),
    ] {
        let query = format!("MATCH (n:T) RETURN {items} ORDER BY n LIMIT 2");
        let found = rows(&query);
        let mut originals: Vec<_> = found.iter().map(|row| row["original"].clone()).collect();
        originals.sort_by_key(|id| id.as_int());
        assert_eq!(originals, ids, "{query}");
        assert!(
            found.iter().all(|row| row["n"] == Value::Float(0.0)),
            "{query}: {found:?}"
        );
    }
    let query = format!("MATCH (n:T) RETURN DISTINCT {key} AS d ORDER BY d LIMIT 2");
    let distances: Vec<_> = rows(&query).iter().map(|row| row["d"].clone()).collect();
    assert_eq!(distances, [Value::Float(0.0), Value::Float(1.0)], "{query}");
}

/// A document without token vectors keeps its place in a MaxSim ordering, as
/// a NULL key does in a plain sort: before every score descending. A NULL
/// query makes every key NULL, and the rows keep the input's order. A query
/// read from the row scores that row.
#[test]
fn a_maxsim_ordering_keeps_documents_without_tokens() {
    let (mut db, _dir) = open_db();
    let near = vec![vec![1.0, 0.0]];
    let far = vec![vec![0.1, 0.1]];
    for (id, tokens, own) in [
        (1, Some(&far), &near),
        (2, None, &near),
        (3, Some(&near), &far),
    ] {
        let params = HashMap::from([
            ("id".to_string(), Value::Int(id)),
            ("own".to_string(), Value::MultiVector(own.clone())),
            (
                "tokens".to_string(),
                tokens.map_or(Value::Null, |t| Value::MultiVector(t.clone())),
            ),
        ]);
        db.execute_cypher_with_params(
            "CREATE (:Doc {id: $id, tokens: $tokens, own: $own})",
            params,
        )
        .expect("create doc");
    }
    let given = Value::MultiVector(near);
    for (query, q, limit, want) in [
        ("$q", &given, 3, vec![2, 3, 1]),
        ("$q", &given, 2, vec![2, 3]),
        ("$q", &Value::Null, 2, vec![1, 2]),
        // Both 0.1 for its own query: a tie, in the input's order.
        ("d.own", &given, 3, vec![2, 1, 3]),
    ] {
        let key = format!("maxsim_score(d.tokens, {query})");
        for statement in [
            format!("MATCH (d:Doc) RETURN d.id AS id ORDER BY {key} DESC LIMIT {limit}"),
            format!("MATCH (d:Doc) RETURN d.id AS id ORDER BY {key} + 0.0 DESC LIMIT {limit}"),
            format!(
                "MATCH (d:Doc) WITH d, {key} AS s ORDER BY s DESC LIMIT {limit} RETURN d.id AS id"
            ),
        ] {
            let params = HashMap::from([("q".to_string(), q.clone())]);
            let rows = db
                .execute_cypher_with_params(&statement, params)
                .expect(&statement);
            let ids: Vec<_> = rows.iter().map(|row| row["id"].as_int()).collect();
            let want: Vec<_> = want.iter().copied().map(Some).collect();
            assert_eq!(ids, want, "{statement} {q:?}");
        }
    }
}

#[test]
fn param_binding_in_set() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (n:Config {key: 'theme', value: 'dark'})")
        .expect("create");

    let mut params = HashMap::new();
    params.insert("new_value".to_string(), Value::String("light".to_string()));

    db.execute_cypher_with_params(
        "MATCH (n:Config {key: 'theme'}) SET n.value = $new_value",
        params,
    )
    .expect("set with param");

    let rows = db
        .execute_cypher("MATCH (n:Config {key: 'theme'}) RETURN n.value")
        .expect("verify");
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("n.value"),
        Some(&Value::String("light".to_string()))
    );
}

/// A node grouped by an aggregation keeps its properties: after
/// `WITH a, min(2) AS priority` the group key is the node itself, and
/// `a.asset` reads that node's property rather than NULL.
#[test]
fn a_grouped_node_keeps_its_properties() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open_db();
    db.execute_cypher(
        "CREATE (:OmRow {parent: 'assets', asset: 'a1', incarnation: 3, revision: 7})",
    )
    .expect("seed");

    let rows = db
        .execute_cypher(
            "MATCH (a:OmRow {parent:'assets'}) WITH a, min(2) AS priority \
             RETURN {asset: a.asset, incarnation: a.incarnation, revision: a.revision, \
             priority: priority} AS p LIMIT 1",
        )
        .expect("grouped projection");
    assert_eq!(rows.len(), 1);
    let p = match rows[0].get("p") {
        Some(Value::Map(p)) => Some(p),
        _ => None,
    }
    .expect("p is a map");
    assert_eq!(p.get("asset"), Some(&Value::String("a1".into())));
    assert_eq!(p.get("incarnation"), Some(&Value::Int(3)));
    assert_eq!(p.get("revision"), Some(&Value::Int(7)));
    assert_eq!(p.get("priority"), Some(&Value::Int(2)));

    // An alias of the grouped node reads the same properties.
    let rows = db
        .execute_cypher("MATCH (a:OmRow) WITH a AS row, count(*) AS n RETURN row.asset AS asset, n")
        .expect("aliased group");
    assert_eq!(rows[0].get("asset"), Some(&Value::String("a1".into())));
    assert_eq!(rows[0].get("n"), Some(&Value::Int(1)));
}

/// An aggregate whose alias looks like a grouped variable's column
/// (`` `a.extra` ``) is the aggregate's, not something carried with `a`: it
/// answers the aggregate, and the row is charged for it as for any other
/// aggregate, while `a`'s own columns are carried as usual.
#[test]
fn an_aggregate_alias_like_a_carried_column_is_the_aggregates() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open_db();
    let rows = db
        .execute_cypher("UNWIND [1] AS a WITH a, count(*) AS `a.extra` RETURN a, `a.extra` AS n")
        .expect("aggregate alias");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("a"), Some(&Value::Int(1)));
    assert_eq!(rows[0].get("n"), Some(&Value::Int(1)));

    db.execute_cypher("CREATE (:OmRow {asset: 'a1', extra: 'kept'})")
        .expect("seed");
    let rows = db
        .execute_cypher(
            "MATCH (a:OmRow) WITH a, count(*) AS `a.extra` \
             RETURN a.asset AS asset, `a.extra` AS n",
        )
        .expect("aggregate alias over a node");
    assert_eq!(rows[0].get("asset"), Some(&Value::String("a1".into())));
    assert_eq!(rows[0].get("n"), Some(&Value::Int(1)));
}

/// A node grouped under two aliases is carried into the group's row once:
/// both aliases read its properties, and the row's memory is charged once.
#[test]
fn a_node_grouped_under_two_aliases_is_carried_once() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open_db();
    let blob = "b".repeat(64 << 10);
    db.execute_cypher(&format!("CREATE (:OmRow {{asset: 'a1', blob: '{blob}'}})"))
        .expect("seed");

    let rows = db
        .execute_cypher(
            "MATCH (a:OmRow) WITH a AS x, a AS y, count(*) AS n \
             RETURN x.asset AS xa, y.asset AS ya, size(x.blob) AS xs, size(y.blob) AS ys, n",
        )
        .expect("grouped twice");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("xa"), Some(&Value::String("a1".into())));
    assert_eq!(rows[0].get("ya"), Some(&Value::String("a1".into())));
    assert_eq!(rows[0].get("xs"), Some(&Value::Int(64 << 10)));
    assert_eq!(rows[0].get("ys"), Some(&Value::Int(64 << 10)));
    assert_eq!(rows[0].get("n"), Some(&Value::Int(1)));
}

/// Grouping by a node groups by the node, not by its properties: two nodes
/// with equal properties are two groups, each keeping its own identity.
#[test]
fn nodes_with_equal_properties_stay_separate_groups() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:Twin {name: 'same'}), (:Twin {name: 'same'})")
        .expect("seed");

    let rows = db
        .execute_cypher(
            "MATCH (t:Twin) WITH t, count(*) AS n \
             RETURN id(t) AS id, t.name AS name, n ORDER BY id",
        )
        .expect("grouped by node");
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_ne!(rows[0].get("id"), rows[1].get("id"));
    for row in &rows {
        assert_eq!(row.get("name"), Some(&Value::String("same".into())));
        assert_eq!(row.get("n"), Some(&Value::Int(1)));
    }
}

/// A quoted name with a dot reaches the client as it was written, through every
/// clause that binds or reads it, and what is refused or explained names it so.
#[test]
fn a_dotted_name_is_answered_as_written() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:OmRow {asset: 'b', n: 1}), (:OmRow {asset: 'a', n: 2})")
        .expect("seed");
    for (query, column, values) in [
        (
            "MATCH (r:OmRow) RETURN r.asset AS `r.asset` ORDER BY r.asset",
            "r.asset",
            vec!["a", "b"],
        ),
        (
            "MATCH (r:OmRow) RETURN DISTINCT r.asset AS `r.asset` ORDER BY r.asset DESC",
            "r.asset",
            vec!["b", "a"],
        ),
        (
            "MATCH (r:OmRow) RETURN r.asset AS `r.n` ORDER BY `r.n`",
            "r.n",
            vec!["a", "b"],
        ),
        (
            "MATCH (r:OmRow) RETURN r.asset AS `r.n` ORDER BY r.n",
            "r.n",
            vec!["b", "a"],
        ),
        (
            "MATCH (r:OmRow) WITH r.asset AS `q.w` WHERE `q.w` = 'a' RETURN `q.w`",
            "q.w",
            vec!["a"],
        ),
        ("UNWIND ['u'] AS `q.w` RETURN `q.w`", "q.w", vec!["u"]),
        (
            "RETURN 'l' AS `q.w` UNION RETURN 'l' AS `q.w`",
            "q.w",
            vec!["l"],
        ),
        (
            "MATCH (`q.w`:OmRow {n: 1}) RETURN `q.w`.asset",
            "q.w.asset",
            vec!["b"],
        ),
    ] {
        let rows = db.execute_cypher(query).expect(query);
        let shown: Vec<_> = rows.iter().map(|row| row.get(column).cloned()).collect();
        let expected: Vec<_> = values
            .iter()
            .map(|v| Some(Value::String((*v).into())))
            .collect();
        assert_eq!(shown, expected, "{query}");
        assert!(rows.iter().all(|row| row.len() == 1), "{query}: {rows:?}");
    }

    // A grouping key ordered by the property it is named after.
    let rows = db
        .execute_cypher(
            "MATCH (r:OmRow) RETURN r.asset AS `r.asset`, count(*) AS c ORDER BY r.asset",
        )
        .expect("grouped");
    let assets: Vec<_> = rows.iter().map(|row| row["r.asset"].clone()).collect();
    assert_eq!(assets, ["a", "b"].map(|v| Value::String(v.into())));

    let refused = db
        .execute_cypher("RETURN `q.w`")
        .expect_err("nothing binds the name");
    assert!(refused.to_string().contains("`q.w`"), "{refused}");
    let explained = db
        .explain_cypher("MATCH (`q.w`:OmRow) RETURN `q.w`")
        .expect("explain");
    assert!(explained.contains("q.w"), "{explained}");
    assert!(!explained.contains("@q"), "{explained}");
}

/// The branches of a UNION answer under the names they return, however each
/// comes by its name: a property and a quoted alias spelled like it are one
/// column, in either order, before the rows are combined.
#[test]
fn a_union_combines_a_property_with_an_alias_spelled_like_it() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:OmRow {asset: 'b', n: 1}), (:OmRow {asset: 'a', n: 2})")
        .expect("seed");
    let property = "MATCH (r:OmRow {n: 1}) RETURN r.asset";
    let alias = "RETURN 'b' AS `r.asset`";
    for (one, other) in [(property, alias), (alias, property)] {
        for (all, count) in [("", 1), (" ALL", 2)] {
            let query = format!("{one} UNION{all} {other}");
            let rows = db.execute_cypher(&query).expect(&query);
            assert_eq!(rows.len(), count, "{query}: {rows:?}");
            for row in &rows {
                assert_eq!(row.len(), 1, "{query}: {row:?}");
                assert_eq!(
                    row.get("r.asset"),
                    Some(&Value::String("b".into())),
                    "{query}: {row:?}"
                );
            }
        }
    }
    // Names that differ are still refused, each as it is written.
    let refused = db
        .execute_cypher("RETURN 1 AS `q.w` UNION RETURN 1 AS `q.v`")
        .expect_err("two names")
        .to_string();
    assert!(
        refused.contains("q.w") && refused.contains("q.v"),
        "{refused}"
    );
    assert!(!refused.contains('@'), "{refused}");
}

/// An unquoted `r.n` orders by the property and a quoted one by the alias,
/// where both are at hand and where only the alias is.
#[test]
fn an_order_tells_a_property_from_an_alias_spelled_like_it() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE (:OmRow {asset: 'b', n: 1}), (:OmRow {asset: 'a', n: 2})")
        .expect("seed");
    for (returned, key, expected) in [
        ("DISTINCT r.asset AS `r.n`", "`r.n`", ["a", "b"]),
        ("r, r.asset AS `r.n`", "r.n", ["b", "a"]),
        ("r, r.asset AS `r.n`", "`r.n`", ["a", "b"]),
        ("r.asset AS `r.n`, r", "r.n", ["b", "a"]),
        ("DISTINCT r, r.asset AS `r.n`", "r.n", ["b", "a"]),
        ("DISTINCT r, r.asset AS `r.n`", "`r.n`", ["a", "b"]),
        ("r, max(r.asset) AS `r.n`", "r.n", ["b", "a"]),
        ("r, max(r.asset) AS `r.n`", "`r.n`", ["a", "b"]),
        ("r, max(r.asset) AS `r.n`", "r.n DESC, `r.n`", ["a", "b"]),
    ] {
        let query = format!("MATCH (r:OmRow) RETURN {returned} ORDER BY {key}");
        let rows = db.execute_cypher(&query).expect(&query);
        let shown: Vec<_> = rows.iter().map(|row| row.get("r.n").cloned()).collect();
        assert_eq!(
            shown,
            expected.map(|v| Some(Value::String(v.into()))),
            "{query}"
        );
    }

    let refused = db
        .execute_cypher("MATCH (r:OmRow) RETURN DISTINCT r.asset AS `r.n` ORDER BY r.n")
        .expect_err("the property is not returned")
        .to_string();
    assert!(
        refused.contains("DISTINCT") && refused.contains("`r`"),
        "{refused}"
    );
}

/// A value made once a row is what the rows are put in order by and what they
/// show, beside a property its column is spelled like.
#[test]
fn a_random_column_is_the_one_its_rows_are_ordered_by() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open_db();
    db.execute_cypher("UNWIND range(1, 32) AS i CREATE (:OmRow {n: i % 2, k: i})")
        .expect("seed");
    let mut shown = |returned: &str, key: &str| -> Vec<(i64, f64)> {
        let query = format!("MATCH (r:OmRow) RETURN {returned}, rand() AS `r.n` ORDER BY {key}");
        let rows = db.execute_cypher(&query).expect(&query);
        assert_eq!(rows.len(), 32, "{query}");
        rows.iter()
            .map(|row| match (row.get("r.k"), row.get("r.n")) {
                (Some(Value::Int(k)), Some(Value::Float(made))) => (*k, *made),
                other => unreachable!("{query}: {other:?}"),
            })
            .collect()
    };
    for returned in ["r, r.k", "DISTINCT r, r.k"] {
        let rows = shown(returned, "`r.n`, id(r)");
        assert!(rows.is_sorted_by(|a, b| a.1 <= b.1), "{returned}: {rows:?}");
        // The property first, then the value made within each of its two.
        let rows = shown(returned, "r.n, `r.n`");
        for (half, n) in rows.chunks(16).zip([0, 1]) {
            assert!(half.iter().all(|(k, _)| k % 2 == n), "{returned}: {rows:?}");
            assert!(half.is_sorted_by(|a, b| a.1 <= b.1), "{returned}: {rows:?}");
        }
    }
}

/// A key reads the column it names inside a list expression too, whatever the
/// variable of that is called: the same under either spelling of the alias.
#[test]
fn an_order_reads_the_named_column_past_a_local_variable() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open_db();
    // Each first key puts 1 before 2, and is the same for both when the local
    // `x` is taken for the projected one: the second then puts 2 first. That
    // one reads the column, or the variable the projection drops.
    let keys = [
        "size([x IN [1] WHERE x = $ | x]) DESC",
        "[x IN [1] | $][0]",
        "any(x IN [1] WHERE x = $) DESC",
        "reduce(x = 0, y IN [1] | x + $)",
        "reduce(y = 0, x IN [1] | y + $)",
        "[y IN [1] | [x IN [1] | $]][0][0]",
        // One local variable inside another, and what is outside of both.
        "[x IN [1] | [x IN [x] | x + $][0]][0]",
        "[x IN [$] | x][0]",
        "reduce(x = $, y IN [1] | x)",
    ];
    for (alias, last) in [
        ("y1", "y1"),
        ("y1", "x"),
        ("`a.b`", "`a.b`"),
        ("`a.b`", "x"),
    ] {
        for key in keys {
            let key = key.replace('$', alias);
            let query =
                format!("UNWIND [2, 1] AS x RETURN x AS {alias} ORDER BY {key}, {last} DESC");
            let rows = db.execute_cypher(&query).expect(&query);
            let column = alias.trim_matches('`');
            let given: Vec<_> = rows.iter().map(|row| row.get(column).cloned()).collect();
            assert_eq!(given, [1, 2].map(|n| Some(Value::Int(n))), "{query}");
        }
    }
    // The property inside the list, not the local variable spelled like it.
    db.execute_cypher("UNWIND [2, 1] AS n CREATE (:OmRow {n: n})")
        .expect("seed");
    for (returned, key) in [
        ("r, r.n AS `r.n`", "[`r.n` IN [5] | r.n][0]"),
        ("DISTINCT r.n AS `r.n`", "[`r.n` IN [5] | r.n][0]"),
        // The local variable is another column's name, and nobody's.
        ("DISTINCT r.n AS `r.n`, 5 AS k", "[k IN [1] | r.n][0]"),
        ("DISTINCT r.n AS `r.n`, 5 AS k", "[z IN [1] | r.n][0]"),
    ] {
        let query = format!("MATCH (r:OmRow) RETURN {returned} ORDER BY {key}, `r.n` DESC");
        let rows = db.execute_cypher(&query).expect(&query);
        let given: Vec<_> = rows.iter().map(|row| row.get("r.n").cloned()).collect();
        assert_eq!(given, [1, 2].map(|n| Some(Value::Int(n))), "{query}");
    }
}

/// A row answered without a RETURN has the columns its branch bound, however
/// their variables are spelled: none is added as NULL for one it did not.
#[test]
fn a_statement_answers_with_the_same_columns_under_dotted_names() {
    use std::collections::BTreeSet;
    // The columns of each answer. A name after `$` is written with a dot or
    // with an underscore for it, and read back as the latter.
    let answered = |statements: &[&str], dotted: bool| -> Vec<Vec<BTreeSet<String>>> {
        let (mut db, _dir) = open_db();
        let mut spelled = |statement: &&str| {
            let query = ["a", "b", "r", "c"]
                .iter()
                .fold((*statement).to_owned(), |text, name| {
                    let written = match dotted {
                        true => format!("`v.{name}`"),
                        false => format!("v_{name}"),
                    };
                    text.replace(&format!("${name}"), &written)
                });
            let rows = db.execute_cypher(&query).expect(&query);
            rows.iter()
                .map(|row| {
                    row.keys()
                        .map(|column| column.replace("v.", "v_"))
                        .collect()
                })
                .collect()
        };
        statements.iter().map(&mut spelled).collect()
    };
    let upsert = "UPSERT MATCH ($a:OmUser {id: 1})-[$r:OmFollows]->($b:OmUser {id: 2}) \
                  ON CREATE CREATE ($a:OmUser {id: 1})-[:OmFollows]->($b:OmUser {id: 2}), \
                  ($c:OmMade {id: 3})";
    let statements = [
        // Created, then matched.
        upsert,
        upsert,
        "CREATE ($a:OmUser {id: 4}), (:OmMade {id: 5})",
        "MATCH ($a:OmUser {id: 1})-[$r:OmFollows]->(:OmUser) SET $a.seen = true",
        "MATCH ($a:OmUser {id: 1}) OPTIONAL MATCH ($a)-[:OmNone]->($b) RETURN *",
        "MATCH ($a:OmUser) WHERE $a.id = 1",
        "MATCH ($a:OmUser) RETURN DISTINCT * ORDER BY $a.id",
    ];
    let plain = answered(&statements, false);
    assert_eq!(answered(&statements, true), plain);
    // The two branches do differ, and both answer.
    let has = |at: usize, column: &str| plain[at].iter().any(|row| row.contains(column));
    assert!(has(0, "v_c") && !has(0, "v_r"), "{plain:?}");
    assert!(has(1, "v_r") && !has(1, "v_c"), "{plain:?}");
}

/// What a statement returns without naming it, and what it has no RETURN for,
/// is under the names as written too.
#[test]
fn a_dotted_variable_is_answered_as_written_without_an_alias() {
    use coordinode_core::graph::types::Value;
    let (mut db, _dir) = open_db();
    let created = db
        .execute_cypher("CREATE (`q.w`:OmRow {asset: 'a', n: 2})")
        .expect("create");
    let shown = |rows: &[coordinode_query::executor::row::Row]| {
        assert_eq!(rows.len(), 1, "{rows:?}");
        for column in rows[0].keys() {
            assert!(!column.contains(['@', '`']), "{rows:?}");
        }
        rows[0].clone()
    };
    if !created.is_empty() {
        assert!(shown(&created).contains_key("q.w"), "{created:?}");
    }
    let rows = db
        .execute_cypher("MATCH (`q.w`:OmRow) WITH `q.w`, 5 AS k RETURN *")
        .expect("all");
    let row = shown(&rows);
    assert_eq!(row.get("k"), Some(&Value::Int(5)));
    assert!(row.contains_key("q.w"), "{row:?}");
    let rows = db
        .execute_cypher("UNWIND [1] AS `q.w` RETURN `q.w` + 1")
        .expect("computed");
    assert_eq!(shown(&rows).values().next(), Some(&Value::Int(2)));
    // A name of an earlier part only: the answer has none of it.
    let rows = db
        .execute_cypher("UNWIND [1] AS `q.w` WITH `q.w` AS k RETURN k")
        .expect("renamed");
    assert_eq!(shown(&rows).get("k"), Some(&Value::Int(1)));
    let rows = db
        .execute_cypher(
            "MATCH (r:OmRow) RETURN r AS `q.w` ORDER BY COUNT { MATCH (`q.w`)-->() }, \
             [`a.b` IN [`q.w`.n] | `a.b`]",
        )
        .expect("ordered by a subquery");
    assert!(shown(&rows).contains_key("q.w"));
}
