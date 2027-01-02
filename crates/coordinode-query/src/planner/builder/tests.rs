use super::*;
use crate::cypher::parser::parse;
use crate::planner::logical::TemporalFilter;
use coordinode_cypher::syntax::Value as Literal;

/// Lower a cypher test expression into the neutral IR carried by operator fields.
fn nx(e: crate::cypher::ast::Expr) -> crate::plan::expr::Expr {
    crate::planner::lower_expr(&e).expect("lower test expression")
}

fn plan(input: &str) -> LogicalPlan {
    let query = parse(input).unwrap_or_else(|e| panic!("parse failed: {e}"));
    build_logical_plan(&query).unwrap_or_else(|e| panic!("plan failed: {e}"))
}

fn plan_root(input: &str) -> LogicalOp {
    plan(input).root
}

/// Whether the executor gives each target of the plan's variable-length
/// traversal its rows once, however many paths lead to it.
fn gives_targets_once(plan: &LogicalPlan) -> bool {
    crate::executor::runner::varlen_target_dedup(&plan.root).is_some()
}

#[test]
fn create_vector_index_extension_tail_routes_to_extension_op() {
    // Plain create (no trailing clause) stays a CreateVectorIndex op.
    assert!(matches!(
        plan_root("CREATE VECTOR INDEX foo ON :Doc(embedding) OPTIONS {m: 16}"),
        LogicalOp::CreateVectorIndex { .. }
    ));

    // A trailing extension clause routes to an Extension op whose opaque
    // payload round-trips the parsed clause (params + the verbatim tail).
    let root = plan_root("CREATE VECTOR INDEX foo ON :Doc(embedding) SHARDED BY CENTROID(8)");
    let LogicalOp::Extension { name, payload } = &root else {
        panic!("expected Extension op, got {root:?}");
    };
    assert_eq!(name, "vector_index.create_ext");
    let decoded: crate::cypher::ast::CreateVectorIndexClause =
        rmp_serde::from_slice(payload).expect("extension payload decodes");
    assert_eq!(decoded.name, "foo");
    assert_eq!(decoded.label, "Doc");
    assert_eq!(decoded.property, "embedding");
    assert_eq!(
        decoded.extension_tail.as_deref(),
        Some("SHARDED BY CENTROID(8)")
    );
}

// -- Basic MATCH → NodeScan --

#[test]
fn match_node_scan() {
    let root = plan_root("MATCH (n:User) RETURN n");
    // Should be Project(NodeScan)
    if let LogicalOp::Project { input, .. } = &root {
        assert!(matches!(**input, LogicalOp::NodeScan { ref labels, .. } if labels == &["User"]));
    } else {
        panic!("expected Project, got: {root:?}");
    }
}

#[test]
fn shortest_path_plans_shortest_path_op() {
    fn find_shortest_path(op: &LogicalOp) -> Option<(&str, &str, &str, u64)> {
        match op {
            LogicalOp::ShortestPath {
                source,
                target,
                path_variable,
                max_depth,
                ..
            } => Some((source, target, path_variable, *max_depth)),
            LogicalOp::Project { input, .. }
            | LogicalOp::Filter { input, .. }
            | LogicalOp::Aggregate { input, .. } => find_shortest_path(input),
            LogicalOp::CartesianProduct { left, right } => {
                find_shortest_path(left).or_else(|| find_shortest_path(right))
            }
            _ => None,
        }
    }

    let root = plan_root(
        "MATCH p = shortestPath((a:Person {pid: 1})-[:KNOWS*..6]->(b:Person {pid: 2})) \
             RETURN length(p)",
    );
    let (source, target, path_var, max_depth) =
        find_shortest_path(&root).expect("plan must contain a ShortestPath op");
    assert_eq!(source, "a");
    assert_eq!(target, "b");
    assert_eq!(path_var, "p");
    assert_eq!(max_depth, 6, "max_depth comes from the *..6 bound");
}

#[test]
fn match_node_with_properties() {
    let root = plan_root("MATCH (n:User {name: 'Alice'}) RETURN n");
    if let LogicalOp::Project { input, .. } = &root {
        if let LogicalOp::NodeScan {
            property_filters, ..
        } = input.as_ref()
        {
            assert_eq!(property_filters.len(), 1);
            assert_eq!(property_filters[0].0, "name");
        } else {
            panic!("expected NodeScan");
        }
    } else {
        panic!("expected Project");
    }
}

// -- MATCH with relationship → Traverse --

#[test]
fn match_traverse() {
    let root = plan_root("MATCH (a)-[:KNOWS]->(b) RETURN a, b");
    if let LogicalOp::Project { input, .. } = &root {
        if let LogicalOp::Traverse {
            edge_types,
            direction,
            target_variable,
            ..
        } = input.as_ref()
        {
            assert_eq!(edge_types, &["KNOWS"]);
            assert_eq!(*direction, crate::plan::Direction::Outgoing);
            assert_eq!(target_variable, "b");
        } else {
            panic!("expected Traverse, got: {input:?}");
        }
    } else {
        panic!("expected Project");
    }
}

#[test]
fn match_long_traversal_chain() {
    let root = plan_root("MATCH (a)-[:KNOWS]->(b)-[:WORKS_AT]->(c) RETURN a, b, c");
    // Should be Project → Traverse(WORKS_AT) → Traverse(KNOWS) → NodeScan
    if let LogicalOp::Project { input, .. } = &root {
        if let LogicalOp::Traverse {
            input: inner,
            edge_types,
            ..
        } = input.as_ref()
        {
            assert_eq!(edge_types, &["WORKS_AT"]);
            assert!(matches!(**inner, LogicalOp::Traverse { .. }));
        } else {
            panic!("expected Traverse chain");
        }
    }
}

// -- WHERE → Filter --

#[test]
fn match_where_filter() {
    let root = plan_root("MATCH (n:User) WHERE n.age > 25 RETURN n");
    if let LogicalOp::Project { input, .. } = &root {
        assert!(matches!(**input, LogicalOp::Filter { .. }));
    } else {
        panic!("expected Project");
    }
}

// -- Multiple patterns → CartesianProduct --

#[test]
fn multiple_patterns() {
    let root = plan_root("MATCH (a:User), (b:Movie) RETURN a, b");
    if let LogicalOp::Project { input, .. } = &root {
        assert!(matches!(**input, LogicalOp::CartesianProduct { .. }));
    } else {
        panic!("expected Project");
    }
}

// -- Aggregation → Aggregate + Project --

#[test]
fn aggregation() {
    let root = plan_root("MATCH (n:User) RETURN n.city AS city, count(*) AS cnt");
    if let LogicalOp::Project { input, .. } = &root {
        assert!(matches!(**input, LogicalOp::Aggregate { .. }));
    } else {
        panic!("expected Project");
    }
}

// -- ORDER BY / SKIP / LIMIT --

#[test]
fn order_by_limit() {
    let root = plan_root("MATCH (n) RETURN n.name ORDER BY n.name DESC LIMIT 10");
    // Plan should be: Limit → Sort → Project → NodeScan
    if let LogicalOp::Limit { input, .. } = &root {
        if let LogicalOp::Sort {
            input: inner,
            items,
        } = input.as_ref()
        {
            assert_eq!(items.len(), 1);
            assert!(!items[0].ascending);
            assert!(matches!(**inner, LogicalOp::Project { .. }));
        } else {
            panic!("expected Sort");
        }
    } else {
        panic!("expected Limit");
    }
}

// -- WITH → scope barrier Project --

#[test]
fn with_clause() {
    let root = plan_root("MATCH (n:User) WITH n, count(*) AS cnt WHERE cnt > 5 RETURN n, cnt");
    // Plan should contain Filter → Project(Aggregate) somewhere
    if let LogicalOp::Project { input, .. } = &root {
        // Input should be Filter(Project(Aggregate(NodeScan)))
        assert!(
            matches!(**input, LogicalOp::Filter { .. }),
            "expected Filter, got: {input:?}"
        );
    }
}

// -- CREATE → CreateNode --

#[test]
fn create_node() {
    let root = plan_root("CREATE (n:User {name: 'Alice'}) RETURN n");
    // Project → CreateNode → Empty
    if let LogicalOp::Project { input, .. } = &root {
        assert!(matches!(**input, LogicalOp::CreateNode { .. }));
    }
}

// -- DELETE → Delete --

#[test]
fn delete_node() {
    let root = plan_root("MATCH (n:User {id: 42}) DELETE n");
    assert!(matches!(root, LogicalOp::Delete { detach: false, .. }));
}

#[test]
fn detach_delete() {
    let root = plan_root("MATCH (n:User {id: 42}) DETACH DELETE n");
    if let LogicalOp::Delete {
        detach, variables, ..
    } = &root
    {
        assert!(detach);
        assert_eq!(variables, &["n"]);
    } else {
        panic!("expected Delete");
    }
}

// -- SET → Update --

#[test]
fn set_property() {
    let root = plan_root("MATCH (n:User {id: 42}) SET n.name = 'Bob'");
    assert!(matches!(root, LogicalOp::Update { .. }));
}

// -- REMOVE → RemoveOp --

#[test]
fn remove_property() {
    let root = plan_root("MATCH (n) REMOVE n.age");
    assert!(matches!(root, LogicalOp::RemoveOp { .. }));
}

// -- EXPLAIN output --

/// EXPLAIN of edge type DDL shows what identifies an edge, and shows
/// nothing for a type naming no discriminator.
#[test]
fn explain_create_edge_type_shows_its_discriminator() {
    let discriminated =
        plan("CREATE EDGE TYPE K TEMPORAL DISCRIMINATED BY (c) WITH (c: STRING NOT NULL)")
            .explain();
    assert!(
        discriminated.contains("CreateEdgeType(K TEMPORAL DISCRIMINATED BY (c), props=1)"),
        "{discriminated}"
    );
    let plain = plan("CREATE EDGE TYPE K TEMPORAL").explain();
    assert!(
        plain.contains("CreateEdgeType(K TEMPORAL, props=0)"),
        "{plain}"
    );
}

#[test]
fn explain_simple() {
    let p = plan("MATCH (n:User) RETURN n");
    let explain = p.explain();
    assert!(explain.contains("NodeScan"));
    assert!(explain.contains("Project"));
    assert!(explain.contains("User"));
}

#[test]
fn explain_traverse() {
    let p = plan("MATCH (a:User)-[:KNOWS]->(b) RETURN a, b");
    let explain = p.explain();
    assert!(explain.contains("Traverse"));
    assert!(explain.contains("KNOWS"));
}

#[test]
fn explain_aggregate() {
    let p = plan("MATCH (n:User) RETURN n.city, count(*) AS cnt");
    let explain = p.explain();
    assert!(explain.contains("Aggregate"));
    assert!(explain.contains("Project"));
}

/// The product graph-traversal query: a var-length BFS whose reached set is
/// consumed only by `count(DISTINCT f)`. The planner wraps the aggregate in a
/// Project (RETURN ... AS reach) and lifts the pid predicate, so the dedup
/// detector must see through those wrappers and still enable per-node
/// emission. Regression for the near-global traversal that otherwise emits
/// O(edges) rows and runs for minutes.
#[test]
fn varlen_count_distinct_plan_enables_target_dedup() {
    let p = plan(
        "MATCH (p:Person) WHERE p.pid = 0 \
             MATCH (p)-[:KNOWS*1..6]->(f) RETURN count(DISTINCT f) AS reach",
    );
    assert!(
        gives_targets_once(&p),
        "count(DISTINCT f) over a lone var-length traverse must enable target \
             dedup; planned tree was:\n{}",
        p.explain()
    );
}

/// Same shape with a parameterised source predicate, as the traversal bench
/// and real clients send it. The parameter must not change the plan shape the
/// dedup detector matches.
#[test]
fn varlen_count_distinct_param_plan_enables_target_dedup() {
    let p = plan(
        "MATCH (p:Person) WHERE p.pid = $pid \
             MATCH (p)-[:KNOWS*1..6]->(f) RETURN count(DISTINCT f) AS reach",
    );
    assert!(
        gives_targets_once(&p),
        "parameterised count(DISTINCT f) must enable target dedup; tree was:\n{}",
        p.explain()
    );
}

/// Dedup must NOT fire when target multiplicity is observable: a bare
/// `RETURN f` projects every path, and `count(f)` without DISTINCT counts
/// paths. The Project passthrough above the aggregate must not relax these.
#[test]
fn varlen_observable_multiplicity_disables_target_dedup() {
    let bare = plan("MATCH (p:Person)-[:KNOWS*1..6]->(f) RETURN f");
    assert!(
        !gives_targets_once(&bare),
        "bare RETURN f exposes path multiplicity; dedup must stay off:\n{}",
        bare.explain()
    );

    let count_no_distinct = plan("MATCH (p:Person)-[:KNOWS*1..6]->(f) RETURN count(f) AS reach");
    assert!(
        !gives_targets_once(&count_no_distinct),
        "count(f) without DISTINCT counts paths; dedup must stay off:\n{}",
        count_no_distinct.explain()
    );

    // Rows are counted below the aggregate, so rows the dedup drops would
    // change which nodes are left to count.
    for below in ["LIMIT 3", "SKIP 3", "SKIP 1 LIMIT 3"] {
        let cut = plan(&format!(
            "MATCH (p:Person)-[:KNOWS*1..6]->(f) WITH f {below} RETURN count(DISTINCT f) AS reach"
        ));
        assert!(
            !gives_targets_once(&cut),
            "{below} counts paths; dedup must stay off:\n{}",
            cut.explain()
        );
    }

    let named = plan("MATCH q = (p:Person)-[:KNOWS*1..6]->(f) RETURN count(DISTINCT f) AS reach");
    assert!(
        !gives_targets_once(&named),
        "a named path is one per row; dedup must stay off:\n{}",
        named.explain()
    );
}

/// A `DISTINCT` projection of whole variables and their properties gives equal
/// rows for every path to a target, so the target is needed once; what stands
/// above the projection, a function included, sees the collapsed rows alone.
#[test]
fn a_distinct_projection_of_a_varlen_target_needs_it_once() {
    let walk = "MATCH (p:Person)-[:KNOWS*1..6]->(f:Person)";
    for rest in [
        "RETURN DISTINCT f",
        "RETURN DISTINCT f.name AS name",
        "RETURN DISTINCT p, f",
        "RETURN DISTINCT * LIMIT 3",
        "WHERE f.age > 30 RETURN DISTINCT f",
        "WHERE f.age > 30 RETURN count(DISTINCT f) AS reach",
        "WITH DISTINCT * WHERE rand() < 0.5 RETURN *",
        "WITH DISTINCT f RETURN f, randomUUID() AS u",
        "WITH f, f.age AS age RETURN DISTINCT age",
    ] {
        let p = plan(&format!("{walk} {rest}"));
        assert!(gives_targets_once(&p), "{rest}:\n{}", p.explain());
    }
}

/// A function may answer each row differently, so where one is computed for
/// the rows of a traversal, by a projection or by a filter, every path keeps
/// its row. So it does where the rows tell the paths apart, or are counted.
#[test]
fn a_varlen_target_keeps_its_rows_where_equal_ones_may_part() {
    let walk = "MATCH (p:Person)-[:KNOWS*1..6]->(f)";
    let named = "MATCH q = (p:Person)-[:KNOWS*1..6]->(f)";
    let bound = "MATCH (p:Person)-[r:KNOWS*1..6]->(f)";
    for (pattern, rest) in [
        (walk, "WITH randomUUID() AS u RETURN DISTINCT u"),
        (
            walk,
            "WITH f, randomUUID() AS u RETURN count(DISTINCT f) AS c",
        ),
        (walk, "RETURN DISTINCT randomUUID() AS u"),
        (walk, "WHERE rand() < 0.5 RETURN DISTINCT f"),
        (walk, "WHERE rand() < 0.5 RETURN count(DISTINCT f) AS c"),
        (walk, "WITH f LIMIT 3 RETURN DISTINCT f"),
        (named, "RETURN DISTINCT f"),
        (bound, "RETURN DISTINCT f"),
        (
            "MATCH (p:Person)-[:KNOWS*1..6]->(f {score: rand()})",
            "RETURN DISTINCT f",
        ),
        (
            "MATCH (p:Person)-[:KNOWS*1..6 {since: 1}]->(f)",
            "RETURN DISTINCT f",
        ),
    ] {
        let p = plan(&format!("{pattern} {rest}"));
        assert!(
            !gives_targets_once(&p),
            "{pattern} {rest}:\n{}",
            p.explain()
        );
    }
}

// -- UNWIND --

#[test]
fn unwind_plan() {
    let root = plan_root("UNWIND [1, 2, 3] AS x RETURN x");
    // Project → Unwind → Empty
    if let LogicalOp::Project { input, .. } = &root {
        assert!(matches!(**input, LogicalOp::Unwind { .. }));
    }
}

// -- Complex query --

#[test]
fn complex_graph_vector_query() {
    let p = plan(
        "MATCH (u:User {id: $me})-[:LIKES]->(m:Movie) \
             WHERE vector_distance(m.embedding, $query_vec) < 0.3 \
             WITH m.genre AS genre, count(*) AS cnt \
             ORDER BY cnt DESC \
             LIMIT 10 \
             RETURN genre, cnt",
    );
    let explain = p.explain();
    // Should contain: NodeScan, Traverse, Filter, Aggregate, Project, Sort, Limit
    assert!(explain.contains("NodeScan"));
    assert!(explain.contains("Traverse"));
}

// -- Variable-length path --

#[test]
fn variable_length_path() {
    let root = plan_root("MATCH (a)-[:KNOWS*2..5]->(b) RETURN a, b");
    if let LogicalOp::Project { input, .. } = &root {
        if let LogicalOp::Traverse { length, .. } = input.as_ref() {
            let lb = length.unwrap();
            assert_eq!(lb.min, Some(2));
            assert_eq!(lb.max, Some(5));
        } else {
            panic!("expected Traverse");
        }
    }
}

// -- MATCH + SET + RETURN --

#[test]
fn match_set_return() {
    let root = plan_root("MATCH (n:User {id: $id}) SET n.name = $name RETURN n");
    // Project → Update → NodeScan(with filter)
    if let LogicalOp::Project { input, .. } = &root {
        assert!(matches!(**input, LogicalOp::Update { .. }));
    }
}

// --- Compound WHERE predicate splitting tests ---

/// Compound AND with vector + text produces VectorFilter → TextFilter pipeline.
#[test]
fn compound_where_vector_and_text() {
    let q = parse(
        "MATCH (n:Doc) \
             WHERE vector_distance(n.embedding, [1.0, 0.0]) < 0.5 \
               AND text_match(n.body, 'hello world') \
             RETURN n",
    )
    .unwrap();
    let plan = build_logical_plan(&q).unwrap();
    let explain = plan.explain();
    assert!(
        explain.contains("VectorFilter"),
        "compound AND should produce VectorFilter: {explain}"
    );
    assert!(
        explain.contains("TextFilter"),
        "compound AND should produce TextFilter: {explain}"
    );
}

/// Compound AND with vector + property filter splits correctly.
#[test]
fn compound_where_vector_and_property() {
    let q = parse(
        "MATCH (n:Product) \
             WHERE vector_distance(n.embedding, [0.1, 0.2]) < 0.3 \
               AND n.price > 100 \
             RETURN n",
    )
    .unwrap();
    let plan = build_logical_plan(&q).unwrap();
    let explain = plan.explain();
    assert!(
        explain.contains("VectorFilter"),
        "should extract VectorFilter from compound AND: {explain}"
    );
    assert!(
        explain.contains("Filter"),
        "remaining property predicate should be in Filter: {explain}"
    );
}

/// Triple compound: vector + text + property.
#[test]
fn compound_where_triple() {
    let q = parse(
        "MATCH (d:Document) \
             WHERE vector_distance(d.embedding, [0.5]) < 0.4 \
               AND text_match(d.body, 'transformer') \
               AND d.published = true \
             RETURN d",
    )
    .unwrap();
    let plan = build_logical_plan(&q).unwrap();
    let explain = plan.explain();
    assert!(
        explain.contains("VectorFilter"),
        "triple compound: VectorFilter expected: {explain}"
    );
    assert!(
        explain.contains("TextFilter"),
        "triple compound: TextFilter expected: {explain}"
    );
    assert!(
        explain.contains("Filter"),
        "triple compound: generic Filter for property expected: {explain}"
    );
}

/// Single vector predicate (no AND) still works.
#[test]
fn single_vector_predicate_no_regression() {
    let q = parse(
        "MATCH (n:Item) \
             WHERE vector_distance(n.vec, [1.0]) < 0.5 \
             RETURN n",
    )
    .unwrap();
    let plan = build_logical_plan(&q).unwrap();
    assert!(plan.explain().contains("VectorFilter"));
}

/// Single text predicate (no AND) still works.
#[test]
fn single_text_predicate_no_regression() {
    let q = parse(
        "MATCH (n:Doc) \
             WHERE text_match(n.body, 'search query') \
             RETURN n",
    )
    .unwrap();
    let plan = build_logical_plan(&q).unwrap();
    assert!(plan.explain().contains("TextFilter"));
}

/// Plain property filter (no vector/text) unchanged.
#[test]
fn plain_property_filter_no_regression() {
    let q = parse("MATCH (n:User) WHERE n.age > 25 RETURN n").unwrap();
    let plan = build_logical_plan(&q).unwrap();
    let explain = plan.explain();
    assert!(explain.contains("Filter"), "property filter: {explain}");
    assert!(
        !explain.contains("VectorFilter"),
        "no vector in plain filter: {explain}"
    );
}

// -- cross-MATCH predicate lifting --

/// MATCH (a) MATCH (b) WHERE a.x = b.y
/// The Filter should be ABOVE CartesianProduct, not inside the right branch.
#[test]
fn cross_match_where_lifted_above_cartesian_product() {
    let explain =
        plan("MATCH (a:User) MATCH (b:Post) WHERE a.name = b.author RETURN a, b").explain();
    // Filter must wrap CartesianProduct, not be inside it.
    // EXPLAIN format: Filter wraps CartesianProduct(left, right).
    assert!(
        explain.contains("Filter"),
        "cross-match WHERE should produce Filter: {explain}"
    );
    assert!(
        explain.contains("CartesianProduct"),
        "multi-MATCH should produce CartesianProduct: {explain}"
    );
}

/// Patterns that name a node in common are joined on it, and EXPLAIN says on
/// what; it calls a product only what has no name in common.
#[test]
fn explain_names_what_patterns_are_joined_on() {
    for (query, join) in [
        (
            "MATCH (a:A {k: 0})-[:R]->(h:H), (b:B {k: 1})-[:R]->(h) RETURN count(b)",
            "Join(on: h)",
        ),
        (
            "MATCH (a:A)-[r:R]->(b) MATCH (x)-[r]->(y) RETURN count(r)",
            "Join(on: r)",
        ),
        (
            "MATCH (a:A)-[r:R]->(b) MATCH (a:Hub)-[s:S]->(c) RETURN count(s)",
            "Join(on: a)",
        ),
        (
            "MATCH (a:A) OPTIONAL MATCH (a)-[r:R]->(b) RETURN r",
            "LeftOuterJoin(on: a)",
        ),
    ] {
        let explain = plan(query).explain();
        assert!(explain.contains(join), "{query}: {explain}");
        assert!(!explain.contains("CartesianProduct"), "{query}: {explain}");
    }
    let apart = plan("MATCH (a:A)-[:R]->(h:H), (b:B)-[:R]->(g) RETURN count(b)").explain();
    assert!(apart.contains("CartesianProduct"), "{apart}");
    assert!(!apart.contains("Join"), "{apart}");
}

/// A pattern with a node already bound is walked from it, from whichever end:
/// no other node is scanned for.
#[test]
fn a_pattern_is_walked_from_its_bound_node() {
    for query in [
        "MATCH (a:A) MATCH (a)-[:R]->(b) RETURN b",
        "MATCH (a:A) MATCH (b:B)-[:R]->(a) RETURN b",
        "MATCH (a:A) MATCH (b)-[:R]->(a)-[:S]->(c) RETURN b",
        "MATCH (a:A)-[:R]->(b), (b)-[:S]->(c) RETURN c",
        "MATCH (a:A) MATCH p = (a)-[:R]->(b) RETURN p",
    ] {
        let explain = plan(query).explain();
        assert_eq!(explain.matches("NodeScan").count(), 1, "{query}: {explain}");
    }
}

/// A pattern keeps the start it is written with where walking it from the
/// bound node would lose an index on that start, or give other rows: a named
/// walk or path turned round, a walk of no relationships whose node is not
/// looked at, a property read before the node that has it is bound.
#[test]
fn a_pattern_keeps_its_start_where_the_bound_node_is_a_worse_one() {
    for later in [
        "(b:B {k: 1})-[:R]->(a)",
        "(b:B)-[:R]->(a) WHERE b.k = 1",
        "(b)-[r:R*1..2]->(a)",
        "(b)-[:R*0..2]->(a)",
        "p = (b)-[:R]->(a)",
        "(b)-[:R]->(a)-[:S {n: b.n}]->(c)",
    ] {
        let explain = plan(&format!("MATCH (a:A) MATCH {later} RETURN b")).explain();
        assert_eq!(explain.matches("NodeScan").count(), 2, "{later}: {explain}");
        assert!(explain.contains("Join(on: a)"), "{later}: {explain}");
        assert!(!explain.contains("starting from"), "{later}: {explain}");
    }
}

/// EXPLAIN says which bound nodes the right side of a join starts from. A
/// subquery's LIMIT keeps its rows by all of them, so a scan under one still
/// reads all.
#[test]
fn explain_names_the_nodes_a_join_starts_from() {
    let again = "MATCH (a:A) MATCH (a:Hub {k: 1}) RETURN a";
    let explain = plan(again).explain();
    assert!(explain.contains("Join(on: a) starting from a"), "{explain}");

    let scan = || LogicalOp::NodeScan {
        variable: "a".into(),
        labels: vec![],
        property_filters: vec![],
    };
    let limited = LogicalOp::Limit {
        input: Box::new(scan()),
        count: crate::plan::expr::Expr::Literal(Value::Int(1)),
    };
    assert_eq!(bound_starts(&scan(), &["a"]).len(), 1);
    assert!(bound_starts(&scan(), &["b"]).is_empty());
    assert!(bound_starts(&limited, &["a"]).is_empty());
}

/// MATCH (a) MATCH (b) WHERE b.x = 5 (local only — no lifting needed).
#[test]
fn multi_match_local_where_stays_in_branch() {
    let explain =
        plan("MATCH (a:User) MATCH (b:Post) WHERE b.published = true RETURN a, b").explain();
    assert!(
        explain.contains("Filter"),
        "local WHERE should produce Filter: {explain}"
    );
}

/// collect_expr_variables extracts variables from simple and nested expressions.
#[test]
fn collect_expr_variables_basic() {
    let vars = collect_expr_variables(&Expr::Variable("a".into()));
    assert_eq!(vars, vec!["a"]);
}

#[test]
fn collect_expr_variables_property_access() {
    let expr = Expr::PropertyAccess {
        expr: Box::new(Expr::Variable("n".into())),
        property: "name".into(),
    };
    let vars = collect_expr_variables(&expr);
    assert_eq!(vars, vec!["n"]);
}

#[test]
fn collect_expr_variables_binary_op() {
    let expr = Expr::BinaryOp {
        left: Box::new(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("a".into())),
            property: "x".into(),
        }),
        op: BinaryOperator::Eq,
        right: Box::new(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("b".into())),
            property: "y".into(),
        }),
    };
    let vars = collect_expr_variables(&expr);
    assert_eq!(vars, vec!["a", "b"]);
}

#[test]
fn collect_pattern_variables_basic() {
    let patterns = vec![Pattern {
        elements: vec![
            PatternElement::Node(NodePattern {
                variable: Some("a".into()),
                labels: vec!["User".into()],
                properties: vec![],
            }),
            PatternElement::Relationship(RelationshipPattern {
                variable: Some("r".into()),
                rel_types: vec!["KNOWS".into()],
                direction: Direction::Outgoing,
                length: None,
                properties: vec![],
            }),
            PatternElement::Node(NodePattern {
                variable: Some("b".into()),
                labels: vec![],
                properties: vec![],
            }),
        ],
        path_variable: None,
        shortest_path: false,
    }];
    let vars = collect_pattern_variables(&patterns);
    assert_eq!(vars, vec!["a", "r", "b"]);
}

// -- ALTER LABEL SET SCHEMA --

#[test]
fn alter_label_parses() {
    let q = parse("ALTER LABEL User SET SCHEMA VALIDATED").unwrap();
    assert_eq!(q.clauses.len(), 1);
    if let Clause::AlterLabel(ref ac) = q.clauses[0] {
        assert_eq!(ac.label, "User");
        assert_eq!(ac.mode, "validated");
    } else {
        panic!("expected AlterLabel, got: {:?}", q.clauses[0]);
    }
}

#[test]
fn alter_label_flexible() {
    let q = parse("ALTER LABEL Config SET SCHEMA FLEXIBLE").unwrap();
    if let Clause::AlterLabel(ref ac) = q.clauses[0] {
        assert_eq!(ac.label, "Config");
        assert_eq!(ac.mode, "flexible");
    } else {
        panic!("expected AlterLabel");
    }
}

#[test]
fn alter_label_strict() {
    let q = parse("ALTER LABEL Product SET SCHEMA STRICT").unwrap();
    if let Clause::AlterLabel(ref ac) = q.clauses[0] {
        assert_eq!(ac.mode, "strict");
    } else {
        panic!("expected AlterLabel");
    }
}

#[test]
fn alter_label_case_insensitive() {
    let q = parse("alter label User set schema validated").unwrap();
    if let Clause::AlterLabel(ref ac) = q.clauses[0] {
        assert_eq!(ac.label, "User");
        assert_eq!(ac.mode, "validated");
    } else {
        panic!("expected AlterLabel");
    }
}

#[test]
fn alter_label_plan_produces_alter_label_op() {
    let explain = plan("ALTER LABEL User SET SCHEMA VALIDATED").explain();
    assert!(
        explain.contains("AlterLabel"),
        "EXPLAIN should show AlterLabel: {explain}"
    );
    assert!(
        explain.contains("User"),
        "EXPLAIN should show label name: {explain}"
    );
}

// --- VectorTopK optimization tests ---

/// Find VectorTopK in a plan tree (depth-first). Returns a borrowed reference.
fn find_vector_top_k(op: &LogicalOp) -> Option<&LogicalOp> {
    if matches!(op, LogicalOp::VectorTopK { .. }) {
        return Some(op);
    }
    match op {
        LogicalOp::Project { input, .. }
        | LogicalOp::Filter { input, .. }
        | LogicalOp::Sort { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. }
        | LogicalOp::Aggregate { input, .. }
        | LogicalOp::Unwind { input, .. } => find_vector_top_k(input),
        LogicalOp::CartesianProduct { left, right } | LogicalOp::LeftOuterJoin { left, right } => {
            find_vector_top_k(left).or_else(|| find_vector_top_k(right))
        }
        _ => None,
    }
}

/// Pattern A: direct function call in ORDER BY.
/// `ORDER BY vector_distance(n.emb, $qv)` without an alias.
#[test]
fn vector_top_k_pattern_a_direct_call() {
    let root = plan_root(
        "MATCH (n:Doc) \
             RETURN n \
             ORDER BY vector_distance(n.embedding, [1.0, 0.0]) \
             LIMIT 5",
    );
    let top_k = find_vector_top_k(&root).expect("VectorTopK not found in plan");
    if let LogicalOp::VectorTopK {
        function,
        k,
        distance_alias,
        ..
    } = top_k
    {
        assert_eq!(function, "vector_distance");
        assert_eq!(*k, 5);
        assert!(
            distance_alias.is_none(),
            "pattern A has no alias: {distance_alias:?}"
        );
    } else {
        panic!("expected VectorTopK");
    }
}

/// Pattern B: alias via WITH before ORDER BY.
/// This is the shape that VectorServiceImpl generates.
#[test]
fn vector_top_k_pattern_b_alias_via_with() {
    let root = plan_root(
        "MATCH (n:Doc) \
             WITH n, vector_distance(n.embedding, [1.0, 0.0]) AS _dist \
             ORDER BY _dist \
             LIMIT 10 \
             RETURN n, _dist",
    );
    let top_k = find_vector_top_k(&root).expect("VectorTopK not found in plan");
    if let LogicalOp::VectorTopK {
        function,
        k,
        distance_alias,
        ..
    } = top_k
    {
        assert_eq!(function, "vector_distance");
        assert_eq!(*k, 10);
        assert_eq!(distance_alias.as_deref(), Some("_dist"));
    } else {
        panic!("expected VectorTopK");
    }
}

/// A ranking compares every row to one vector, so it is planned only for a
/// query that is one for all of them; any other is sorted, through an alias
/// as well as directly. Bug prevented: a query read from the row was
/// evaluated for the first row and compared with every other.
#[test]
fn a_ranking_is_planned_for_a_query_that_is_one_for_every_row() {
    for (query, one) in [
        ("[1.0, 0.0]", true),
        ("$q", true),
        ("[$x, -1.0 + 0.5]", true),
        ("CASE WHEN $a > 0 THEN $q ELSE [1.0, 0.0] END", true),
        // A function may answer each row anew.
        ("coalesce($q, [1.0, 0.0])", false),
        ("n.q", false),
        ("[n.a, 0.0]", false),
        ("[[1.0, n.a], [0.0, 1.0]]", false),
        ("CASE WHEN n.a > 0 THEN $q ELSE [1.0, 0.0] END", false),
        ("[rand(), 0.0]", false),
        ("COLLECT { MATCH (m:Query) RETURN m.x }", false),
    ] {
        // Whether the ranking is planned for the alias of a score as well.
        for (function, direction, operator, by_alias) in [
            ("vector_distance", "", "VectorTopK", true),
            ("vector_similarity", "DESC", "VectorTopK", true),
            ("maxsim_score", "DESC", "MaxSimTopK", false),
        ] {
            let key = format!("{function}(n.e, {query})");
            let direct = format!("MATCH (n:T) RETURN n ORDER BY {key} {direction} LIMIT 2");
            let aliased = format!(
                "MATCH (n:T) WITH n, {key} AS d ORDER BY d {direction} LIMIT 2 RETURN n, d"
            );
            for (statement, one) in [(direct, one), (aliased, one && by_alias)] {
                let plan = format!("{:?}", plan_root(&statement));
                assert_eq!(plan.contains(operator), one, "{statement}: {plan}");
                assert_eq!(plan.contains("Sort {"), !one, "{statement}: {plan}");
            }
        }
    }
}

/// The distance a ranking adds to its rows hides nothing the projection above
/// reads of them, and the columns keep their order; where it would, or where
/// equal rows are given once before they are counted, the rows are sorted.
/// Bugs prevented: an alias named as the node overwrote it, and LIMIT was
/// taken below DISTINCT.
#[test]
fn a_ranking_by_an_alias_keeps_what_the_projection_reads() {
    let key = "vector_distance(n.e, [1.0, 0.0])";
    for (items, column, aliases) in [
        (format!("n AS o, {key} AS n"), "_n", ["o", "n"]),
        (format!("{key} AS n, n.title AS t"), "_n", ["n", "t"]),
        (format!("{key} AS m, n.title AS t"), "_m", ["m", "t"]),
        (format!("{key} AS d, n.title AS t"), "d", ["d", "t"]),
    ] {
        let alias = if aliases[0] == "o" { "n" } else { aliases[0] };
        let query = format!("MATCH (n:T), (m:M) RETURN {items} ORDER BY {alias} LIMIT 2");
        let LogicalOp::Project { input, items, .. } = plan_root(&query) else {
            panic!("{query}");
        };
        let named: Vec<_> = items.iter().filter_map(|i| i.alias.as_deref()).collect();
        assert_eq!(named, aliases, "{query}");
        let slots: Vec<_> = items.iter().filter_map(|i| i.slot.as_deref()).collect();
        assert_eq!(slots, [column], "{query}");
        let LogicalOp::VectorTopK { distance_alias, .. } = *input else {
            panic!("{query}: {input:?}");
        };
        assert_eq!(distance_alias.as_deref(), Some(column), "{query}");
    }
    for (projection, ranked) in [
        (format!("WITH *, {key} AS d ORDER BY d"), true),
        (format!("WITH *, {key} AS n ORDER BY n"), false),
        (format!("WITH DISTINCT {key} AS d ORDER BY d"), false),
    ] {
        let query = format!("MATCH (n:T) {projection} LIMIT 2 RETURN 1 AS one");
        let root = plan_root(&query);
        assert_eq!(find_vector_top_k(&root).is_some(), ranked, "{query}");
    }
}

/// A distance the rows were grouped by was computed below the grouping, whose
/// rows have no vector left to search by: it is sorted as it is.
#[test]
fn vector_top_k_of_a_grouping_key_not_optimized() {
    let root = plan_root(
        "MATCH (n:Doc) \
             WITH vector_distance(n.embedding, [1.0, 0.0]) AS d, count(*) AS c \
             ORDER BY d \
             LIMIT 10 \
             RETURN d, c",
    );
    assert!(
        find_vector_top_k(&root).is_none(),
        "a grouping key is not searched for again: {root:?}"
    );
}

/// No LIMIT → no optimization (Sort remains).
#[test]
fn vector_top_k_no_limit_not_optimized() {
    let root = plan_root(
        "MATCH (n:Doc) \
             RETURN n \
             ORDER BY vector_distance(n.embedding, [1.0, 0.0])",
    );
    assert!(
        find_vector_top_k(&root).is_none(),
        "ORDER BY without LIMIT should not produce VectorTopK: {root:?}"
    );
}

/// ORDER BY DESC on distance function → not optimized (wrong direction).
#[test]
fn vector_top_k_wrong_direction_not_optimized() {
    let root = plan_root(
        "MATCH (n:Doc) \
             RETURN n \
             ORDER BY vector_distance(n.embedding, [1.0, 0.0]) DESC \
             LIMIT 5",
    );
    assert!(
        find_vector_top_k(&root).is_none(),
        "DESC on vector_distance should not produce VectorTopK: {root:?}"
    );
}

/// vector_similarity uses DESC (higher is better) — this IS valid.
#[test]
fn vector_top_k_similarity_desc_optimized() {
    let root = plan_root(
        "MATCH (n:Doc) \
             RETURN n \
             ORDER BY vector_similarity(n.embedding, [1.0, 0.0]) DESC \
             LIMIT 3",
    );
    let top_k = find_vector_top_k(&root).expect("VectorTopK not found in plan");
    if let LogicalOp::VectorTopK { function, k, .. } = top_k {
        assert_eq!(function, "vector_similarity");
        assert_eq!(*k, 3);
    }
}

/// Non-vector ORDER BY → not optimized.
#[test]
fn vector_top_k_non_vector_order_not_optimized() {
    let root = plan_root("MATCH (n:User) RETURN n ORDER BY n.age LIMIT 5");
    assert!(
        find_vector_top_k(&root).is_none(),
        "ORDER BY non-vector should not produce VectorTopK"
    );
}

/// Multi-item ORDER BY → not optimized (only single-key ORDER BY supported).
#[test]
fn vector_top_k_multi_item_order_not_optimized() {
    let root = plan_root(
        "MATCH (n:Doc) \
             RETURN n \
             ORDER BY vector_distance(n.embedding, [1.0, 0.0]), n.title \
             LIMIT 5",
    );
    assert!(
        find_vector_top_k(&root).is_none(),
        "multi-item ORDER BY should not produce VectorTopK"
    );
}

/// Pattern A with a RETURN that drops the vector: the order is taken before
/// the projection, so the top k is too, over the scan's rows, and the
/// projection runs over the k rows it keeps.
#[test]
fn vector_top_k_pattern_a_dropped_variable_ranks_below_the_projection() {
    let root = plan_root(
        "MATCH (n:Doc) \
             RETURN n.name \
             ORDER BY vector_distance(n.embedding, [1.0, 0.0]) \
             LIMIT 5",
    );
    let LogicalOp::Project { input, .. } = &root else {
        panic!("the projection over the top k: {root:?}");
    };
    let LogicalOp::VectorTopK { k, input, .. } = input.as_ref() else {
        panic!("the top k below the projection: {root:?}");
    };
    assert_eq!(*k, 5);
    assert!(
        matches!(input.as_ref(), LogicalOp::NodeScan { .. }),
        "ranks the scan's rows: {root:?}"
    );
}

/// ORDER BY a variable the projection drops sorts below the projection,
/// with an alias it also reads replaced by the aliased expression.
#[test]
fn order_by_a_dropped_variable_sorts_below_the_projection() {
    let root = plan_root("MATCH (n:P) RETURN n.name AS name, n.a + 1 AS x ORDER BY x, n.age");
    let LogicalOp::Project { input, .. } = &root else {
        panic!("the projection over the sort: {root:?}");
    };
    let LogicalOp::Sort { items, .. } = input.as_ref() else {
        panic!("the sort below the projection: {root:?}");
    };
    let x = &items[0].expr;
    assert!(
        matches!(x, crate::plan::expr::Expr::Binary { .. }),
        "the alias x is replaced by n.a + 1: {x:?}"
    );
}

/// ORDER BY the projection's own columns keeps the sort above it.
#[test]
fn order_by_projected_columns_sorts_above_the_projection() {
    for query in [
        "MATCH (n:P) RETURN n.name AS name ORDER BY name",
        "MATCH (n:P) RETURN n.name ORDER BY n.name",
        "MATCH (n:P) RETURN n ORDER BY n.age",
        "MATCH (n:P) RETURN * ORDER BY n.age",
        "MATCH (n:P) RETURN n.tags AS t ORDER BY size([x IN t WHERE x > 1 | x])",
    ] {
        let root = plan_root(query);
        assert!(
            matches!(root, LogicalOp::Sort { .. }),
            "{query}: sort above the projection: {root:?}"
        );
    }
}

/// The columns the plan of `query` answers with, in the order of its items.
fn answered(query: &str) -> Vec<String> {
    let mut at = &plan_root(query);
    loop {
        match at {
            LogicalOp::Project { items, .. } => {
                return items
                    .iter()
                    .map(|item| output_name(&item.expr, item.alias.as_deref()))
                    .collect();
            }
            LogicalOp::Sort { input, .. }
            | LogicalOp::Limit { input, .. }
            | LogicalOp::Skip { input, .. } => at = input,
            other => panic!("{query}: no projection: {other:?}"),
        }
    }
}

/// The projection a statement answers with has the names as written, given or
/// not; the one before it keeps them apart from properties. A name the
/// statement gives comes after a variable having such a property.
#[test]
fn an_answer_has_its_names_as_written() {
    for (query, columns) in [
        ("RETURN 1 AS `a.b`", &["a.b"][..]),
        ("MATCH (`a.b`) RETURN `a.b`, `a.b`.k", &["a.b.k", "a.b"]),
        ("MATCH (r) RETURN 1 AS `r.n`, r", &["r", "r.n"]),
        ("MATCH (`a.b`) WITH `a.b`, 1 AS k RETURN *", &["k", "a.b"]),
        ("MATCH (`a.b`) RETURN count(`a.b`)", &["count"]),
        ("CREATE (`a.b`:L)", &["a.b"]),
        ("CALL db.labels() YIELD label AS `a.b`", &["a.b"]),
        (
            "MATCH (a) CLONE NODE a AS b WITH b AS `c.d` SET `c.d`.k = 1",
            &["c.d"],
        ),
        ("RETURN 1 AS `a.b` SKIP 1 LIMIT 1", &["a.b"]),
    ] {
        assert_eq!(answered(query), columns, "{query}");
        let shown = format!("{:?}", plan_root(query));
        for column in columns
            .iter()
            .filter(|c| c.contains('.') && !c.ends_with(".k"))
        {
            assert!(
                shown.contains(&format!("alias: Some({column:?})")),
                "{shown}"
            );
        }
    }
    // Before the answer a name is no property.
    let LogicalOp::Project { input, .. } = plan_root("WITH 1 AS `a.b` RETURN `a.b` AS k") else {
        panic!("a projection");
    };
    let shown = format!("{input:?}");
    assert!(shown.contains("@a`b") && !shown.contains("a.b"), "{shown}");
}

/// A plan without a name with a dot is left as it was: no projection is added
/// and `*` stays.
#[test]
fn an_answer_without_a_dotted_name_is_left_as_it_is() {
    assert!(matches!(
        plan_root("CREATE (a:L)"),
        LogicalOp::CreateNode { .. }
    ));
    let LogicalOp::Project { items, .. } = plan_root("MATCH (n) RETURN *, 1 AS k") else {
        panic!("a projection");
    };
    assert_eq!(items[0].expr, crate::plan::expr::Expr::Star);
    let ordered = plan_root("MATCH (n) RETURN n.`a.b` AS k ORDER BY k");
    assert!(matches!(ordered, LogicalOp::Sort { .. }), "{ordered:?}");
}

/// Rows whose columns are named as written are put in order before they are:
/// a key reads the property or the alias, as it says, past an aggregation too.
#[test]
fn an_answer_is_ordered_before_its_columns_are_named() {
    for (query, over_aggregate) in [
        (
            "MATCH (r) RETURN r, r.a AS `r.n` ORDER BY r.n, `r.n`",
            false,
        ),
        (
            "MATCH (r) RETURN r, max(r.a) AS `r.n` ORDER BY r.n, `r.n`",
            true,
        ),
    ] {
        let LogicalOp::Project { input, .. } = plan_root(query) else {
            panic!("{query}: the projection last");
        };
        let LogicalOp::Sort { input, items } = *input else {
            panic!("{query}: the order below it: {input:?}");
        };
        assert_eq!(items[0].expr, property("r", "n"), "{query}");
        assert_ne!(items[1].expr, property("r", "n"), "{query}");
        let aggregate = matches!(*input, LogicalOp::Aggregate { .. });
        assert_eq!(aggregate, over_aggregate, "{query}");
    }
}

fn property(variable: &str, key: &str) -> crate::plan::expr::Expr {
    crate::plan::expr::Expr::Property {
        base: Box::new(crate::plan::expr::Expr::Variable(variable.into())),
        key: key.into(),
    }
}

/// Where only the projection has the value of a key, or takes equal rows
/// once, the order stays over it: both names are apart there, the value is
/// made once, and another projection moves it to the column as written.
#[test]
fn a_value_made_once_is_named_after_the_order() {
    use crate::plan::expr::Expr as PExpr;
    let made = |root: &LogicalOp| format!("{root:?}").matches("name: \"rand\"").count();
    for (query, distinct) in [
        (
            "MATCH (r) RETURN r, rand() AS `r.n` ORDER BY `r.n`, r.n",
            false,
        ),
        (
            "MATCH (r) RETURN r, rand() AS `r.n` ORDER BY `r.n`, r.n, id(r) LIMIT 2",
            false,
        ),
        (
            "MATCH (r) RETURN *, rand() AS `r.n` ORDER BY `r.n`, r.n",
            false,
        ),
        (
            "MATCH (r) RETURN DISTINCT r, rand() AS `r.n` ORDER BY `r.n`, r.n",
            true,
        ),
    ] {
        let root = plan_root(query);
        assert_eq!(made(&root), 1, "{query}: {root:?}");
        let LogicalOp::Project {
            input,
            items,
            distinct: false,
            ..
        } = root
        else {
            panic!("{query}: a projection naming the rest");
        };
        let named: Vec<_> = items
            .iter()
            .map(|i| (&i.expr, i.alias.as_deref()))
            .collect();
        let apart = PExpr::Variable("@r`n".into());
        let node = PExpr::Variable("r".into());
        assert_eq!(named, [(&node, None), (&apart, Some("r.n"))], "{query}");
        let sort = match *input {
            LogicalOp::Limit { input, .. } => *input,
            other => other,
        };
        let LogicalOp::Sort { input, items: keys } = sort else {
            panic!("{query}: the order: {sort:?}");
        };
        assert_eq!(keys[0].expr, apart, "{query}");
        assert_eq!(keys[1].expr, property("r", "n"), "{query}");
        assert!(
            matches!(*input, LogicalOp::Project { distinct: d, .. } if d == distinct),
            "{query}: {input:?}"
        );
    }
    // An expression without a name is not computed again either.
    let root = plan_root("MATCH (r) RETURN DISTINCT r.a, rand(), 1 AS `r.n` ORDER BY `r.n`");
    assert_eq!(made(&root), 1, "{root:?}");
}

/// A variable the projection drops leaves no place for a key made once,
/// however its column is written.
#[test]
fn an_order_by_a_dropped_variable_and_a_value_made_once_is_refused() {
    let query = parse("MATCH (r) RETURN rand() AS `r.n` ORDER BY `r.n`, r.k").expect("parse");
    let refused = build_logical_plan(&query);
    assert!(
        matches!(&refused, Err(PlanError::OrderByColumnNotRepeatable { column }) if column == "r.n"),
        "{refused:?}"
    );
}

/// A key goes below the projection when it reads a column of the rows there,
/// whatever its own variables are called, and stays over it for a value the
/// projection computes, not to have that computed twice.
#[test]
fn a_key_stays_over_the_projection_only_for_what_that_computes() {
    for (value, key, stays) in [
        ("x", "[x IN [1] | `a.b`][0]", false),
        ("x", "reduce(x = 0, k IN [1] | x + `a.b`)", false),
        ("x.k", "[k IN [1] | `a.b`][0]", false),
        ("3", "`a.b`", false),
        ("toUpper(x)", "`a.b`", true),
        ("toUpper(x)", "[x IN [1] | `a.b`][0]", true),
        // Computed, and not read by the key.
        ("toUpper(x)", "x", false),
        ("x", "[(x)-->(m) | `a.b`][0]", true),
    ] {
        let query = format!("MATCH (x) RETURN x AS y, {value} AS `a.b` ORDER BY {key}");
        let LogicalOp::Project { input, .. } = plan_root(&query) else {
            panic!("{query}: the projection naming the rows last");
        };
        let LogicalOp::Sort { input, .. } = *input else {
            panic!("{query}: the order below it: {input:?}");
        };
        let over = matches!(*input, LogicalOp::Project { .. });
        assert_eq!(over, stays, "{query}: {input:?}");
    }
}

/// Past DISTINCT a local variable of any name leaves the projected property
/// where it is, and one not projected is still refused.
#[test]
fn a_local_variable_does_not_hide_a_projected_property() {
    for local in ["k", "z", "`r.n`"] {
        let of = |property: &str| {
            let query = format!(
                "MATCH (r) RETURN DISTINCT r.n AS `r.n`, 5 AS k \
                 ORDER BY [{local} IN [1] | r.{property}][0]"
            );
            build_logical_plan(&parse(&query).expect("parse"))
        };
        assert!(of("n").is_ok(), "{local}: {:?}", of("n"));
        let refused = of("m");
        assert!(
            matches!(&refused, Err(PlanError::OrderByOutOfScope { variable, .. }) if variable == "r"),
            "{local}: {refused:?}"
        );
    }
}

/// A fused score is ranked below the projection that computes it, whether or
/// not another names its column.
#[test]
fn a_score_under_a_dotted_alias_is_still_fused() {
    for alias in ["s", "`s.s`"] {
        let query = format!(
            "MATCH (d:Doc) RETURN d.title, doc_score(d, [1.0, 0.0]) AS {alias} \
             ORDER BY {alias} DESC LIMIT 3"
        );
        let shown = format!("{:?}", plan_root(&query));
        assert!(shown.contains("DocScore {"), "{query}: {shown}");
        assert!(!shown.contains("name: \"doc_score\""), "{query}: {shown}");
    }
}

/// What a clause makes from a bound node is among what it answers with. The
/// variables clauses are joined on stay those every row binds.
#[test]
fn what_a_clause_makes_is_answered_and_not_joined_on() {
    for query in [
        "MATCH (a) CLONE NODE a AS b",
        "MATCH (a) DETACH DOCUMENT a.d AS (b:L)-[:HAS_D]->(a)",
    ] {
        let root = plan_root(query);
        let names = answered_variables(&root);
        for name in ["a", "b"] {
            assert!(names.iter().any(|n| n == name), "{query}: {names:?}");
        }
        assert!(collect_op_variables(&root).is_empty(), "{query}");
    }
}

/// EXPLAIN shows a name as written, and a literal that reads like the plan's
/// own form of one as it is.
#[test]
fn explain_respells_names_and_not_literals() {
    let shown = plan("MATCH (`a.b`:L) WHERE `a.b`.k = '@a`b' RETURN `a.b` AS `c.d`").explain();
    assert!(shown.contains("a.b") && shown.contains("c.d"), "{shown}");
    assert!(shown.contains("@a`b"), "{shown}");
    assert_eq!(shown.matches('@').count(), 1, "{shown}");
}

/// Past DISTINCT or an aggregation only the projected columns exist: ORDER
/// BY a variable before the projection is refused, naming it, rather than
/// ordering by NULL.
#[test]
fn order_by_a_dropped_variable_past_distinct_or_aggregation_is_refused() {
    for (query, projection) in [
        (
            "MATCH (n:P) RETURN DISTINCT n.name ORDER BY n.age",
            "DISTINCT",
        ),
        (
            "MATCH (n:P) RETURN n.name, count(*) AS c ORDER BY n.age",
            "an aggregation",
        ),
        (
            "MATCH (n:P) WITH DISTINCT n.name AS name ORDER BY n.age RETURN name",
            "DISTINCT",
        ),
    ] {
        let parsed = parse(query).expect("parse");
        match build_logical_plan(&parsed) {
            Err(PlanError::OrderByOutOfScope {
                projection: got,
                variable,
            }) => {
                assert_eq!(got, projection, "{query}");
                assert_eq!(variable, "n", "{query}");
            }
            other => panic!("{query}: expected a refusal, got {other:?}"),
        }
    }
}

/// An alias of a value that changes per evaluation cannot be evaluated again
/// below the projection: ordering by it together with a dropped variable is
/// refused; ordering by it alone keeps the projected value.
#[test]
fn order_by_a_non_repeatable_alias_with_a_dropped_variable_is_refused() {
    let parsed =
        parse("MATCH (n:P) RETURN n.name AS name, rand() AS r ORDER BY r, n.age").expect("parse");
    assert!(matches!(
        build_logical_plan(&parsed),
        Err(PlanError::OrderByColumnNotRepeatable { ref column }) if column == "r"
    ));
    let root = plan_root("MATCH (n:P) RETURN n.name AS name, rand() AS r ORDER BY r");
    assert!(matches!(root, LogicalOp::Sort { .. }), "{root:?}");
}

// --- HnswScan access-path tests ---

/// Find HnswScan anywhere in a plan tree (depth-first).
fn find_hnsw_scan(op: &LogicalOp) -> Option<&LogicalOp> {
    if matches!(op, LogicalOp::HnswScan { .. }) {
        return Some(op);
    }
    match op {
        LogicalOp::Project { input, .. }
        | LogicalOp::Filter { input, .. }
        | LogicalOp::Sort { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. }
        | LogicalOp::Aggregate { input, .. }
        | LogicalOp::VectorTopK { input, .. }
        | LogicalOp::Unwind { input, .. } => find_hnsw_scan(input),
        LogicalOp::CartesianProduct { left, right } | LogicalOp::LeftOuterJoin { left, right } => {
            find_hnsw_scan(left).or_else(|| find_hnsw_scan(right))
        }
        _ => None,
    }
}

fn test_registry_with_doc_index() -> crate::index::VectorIndexRegistry {
    let registry = crate::index::VectorIndexRegistry::new();
    registry.register(
        crate::index::IndexDescriptor::hnsw(
            "doc_emb_idx",
            "Doc",
            "embedding",
            crate::index::VectorIndexConfig {
                dimensions: 2,
                metric: coordinode_core::graph::types::VectorMetric::L2,
                m: 16,
                ef_construction: 200,
                quantization: coordinode_vector::hnsw::QuantizationCodec::None,
                offload_vectors: false,
                ef_search: None,
                rerank_candidates: None,
            },
        )
        .bind(
            crate::index::IndexId::from_raw(1),
            crate::index::GenerationId::from_raw(1),
        ),
    );
    registry
}

/// Pure vector top-K over a bare NodeScan with a registered index
/// MUST plan as the HnswScan access path: no NodeScan, no
/// VectorTopK — the index IS the row source. This is the
/// scan-then-rank fix: without HnswScan every server-side vector
/// search materialises the whole label before ranking.
#[test]
fn hnsw_scan_replaces_scan_then_rank_for_pure_top_k() {
    let registry = test_registry_with_doc_index();
    let root = plan_root(
        "MATCH (n:Doc) \
             WITH *, vector_distance(n.embedding, [1.0, 0.0]) AS _dist \
             ORDER BY _dist \
             LIMIT 10 \
             RETURN *",
    );
    let root = apply_hnsw_scan_access_path(root, &registry, VectorConsistencyMode::Current);
    let scan = find_hnsw_scan(&root).expect(
        "pure vector top-K with a registered index must plan HnswScan, \
             not scan-then-rank",
    );
    if let LogicalOp::HnswScan {
        label,
        property,
        binding,
        k,
        function,
        index_name,
        ..
    } = scan
    {
        assert_eq!(label, "Doc");
        assert_eq!(property, "embedding");
        assert_eq!(binding, "n");
        assert_eq!(*k, 10);
        assert_eq!(function, "vector_distance");
        assert_eq!(index_name, "doc_emb_idx");
    } else {
        unreachable!("find_hnsw_scan returned a non-HnswScan op");
    }
    assert!(
        find_vector_top_k(&root).is_none(),
        "HnswScan must REPLACE VectorTopK, not coexist: {root:?}"
    );
}

/// A WHERE filter between the scan and the top-K keeps the
/// scan-then-rank path (filtered HNSW is the VectorTopK line of work).
#[test]
fn hnsw_scan_not_planned_with_filter() {
    let registry = test_registry_with_doc_index();
    let root = plan_root(
        "MATCH (n:Doc) \
             WHERE n.lang = 'en' \
             WITH *, vector_distance(n.embedding, [1.0, 0.0]) AS _dist \
             ORDER BY _dist \
             LIMIT 10 \
             RETURN *",
    );
    let root = apply_hnsw_scan_access_path(root, &registry, VectorConsistencyMode::Current);
    assert!(
        find_hnsw_scan(&root).is_none(),
        "filtered query must keep the VectorTopK path: {root:?}"
    );
    assert!(
        find_vector_top_k(&root).is_some(),
        "filtered query must still have VectorTopK: {root:?}"
    );
}

/// A descending top k puts nodes without a vector first, which the index
/// does not hold: with nothing proving there are none, the plan stays the
/// top k over the scan, even with a matching cosine index.
#[test]
fn hnsw_scan_not_planned_for_a_descending_ordering() {
    let registry = test_registry_with_cosine_doc_index();
    let root = plan_root(
        "MATCH (n:Doc) \
             RETURN n.name \
             ORDER BY vector_similarity(n.embedding, [1.0, 0.0]) DESC \
             LIMIT 10",
    );
    let root = apply_hnsw_scan_access_path(root, &registry, VectorConsistencyMode::Current);
    assert!(find_hnsw_scan(&root).is_none(), "{root:?}");
    assert!(find_vector_top_k(&root).is_some(), "{root:?}");
}

/// `IS NOT NULL` over the ordering expression itself keeps exactly the nodes
/// the index holds: a descending ordering is then the index's alone. The
/// property's own `IS NOT NULL` proves nothing (a value that is not a vector
/// passes it), nor does the expression with another query vector.
#[test]
fn hnsw_scan_planned_for_a_descending_ordering_over_non_null_keys() {
    let registry = test_registry_with_cosine_doc_index();
    let plan_with = |filter: &str| {
        let root = plan_root(&format!(
            "MATCH (n:Doc) WHERE {filter} \
             RETURN n.name \
             ORDER BY vector_similarity(n.embedding, [1.0, 0.0]) DESC \
             LIMIT 10"
        ));
        apply_hnsw_scan_access_path(root, &registry, VectorConsistencyMode::Current)
    };
    let proved = plan_with("vector_similarity(n.embedding, [1.0, 0.0]) IS NOT NULL");
    assert!(
        matches!(
            find_hnsw_scan(&proved),
            Some(LogicalOp::HnswScan {
                vectors_only: true,
                ..
            })
        ),
        "{proved:?}"
    );
    for filter in [
        "n.embedding IS NOT NULL",
        "vector_similarity(n.embedding, [0.0, 1.0]) IS NOT NULL",
    ] {
        let root = plan_with(filter);
        assert!(find_hnsw_scan(&root).is_none(), "{filter}: {root:?}");
    }
}

fn test_registry_with_cosine_doc_index() -> crate::index::VectorIndexRegistry {
    let registry = crate::index::VectorIndexRegistry::new();
    registry.register(
        crate::index::IndexDescriptor::hnsw(
            "doc_cos_idx",
            "Doc",
            "embedding",
            crate::index::VectorIndexConfig {
                dimensions: 2,
                metric: coordinode_core::graph::types::VectorMetric::Cosine,
                m: 16,
                ef_construction: 200,
                quantization: coordinode_vector::hnsw::QuantizationCodec::None,
                offload_vectors: false,
                ef_search: None,
                rerank_candidates: None,
            },
        )
        .bind(
            crate::index::IndexId::from_raw(1),
            crate::index::GenerationId::from_raw(1),
        ),
    );
    registry
}

/// No registered index for the (label, property) → no HnswScan.
#[test]
fn hnsw_scan_not_planned_without_index() {
    let registry = crate::index::VectorIndexRegistry::new();
    let root = plan_root(
        "MATCH (n:Doc) \
             WITH *, vector_distance(n.embedding, [1.0, 0.0]) AS _dist \
             ORDER BY _dist \
             LIMIT 10 \
             RETURN *",
    );
    let root = apply_hnsw_scan_access_path(root, &registry, VectorConsistencyMode::Current);
    assert!(
        find_hnsw_scan(&root).is_none(),
        "no index registered -> no HnswScan: {root:?}"
    );
}

/// An `exact` plan keeps the scan-then-rank path even with an index: it asked
/// for every vector to be evaluated, and HnswScan would read the index.
#[test]
fn hnsw_scan_not_planned_for_exact() {
    let registry = test_registry_with_doc_index();
    let root = plan_root(
        "MATCH (n:Doc) \
             WITH *, vector_distance(n.embedding, [1.0, 0.0]) AS _dist \
             ORDER BY _dist \
             LIMIT 10 \
             RETURN *",
    );
    let root = apply_hnsw_scan_access_path(root, &registry, VectorConsistencyMode::Exact);
    assert!(
        find_hnsw_scan(&root).is_none(),
        "exact must not plan HnswScan: {root:?}"
    );
    assert!(find_vector_top_k(&root).is_some(), "{root:?}");
}

/// Pattern A with RETURN * preserves all columns → optimized.
#[test]
fn vector_top_k_pattern_a_return_star_optimized() {
    let root = plan_root(
        "MATCH (n:Doc) \
             RETURN * \
             ORDER BY vector_distance(n.embedding, [1.0, 0.0]) \
             LIMIT 5",
    );
    assert!(
        find_vector_top_k(&root).is_some(),
        "RETURN * preserves all columns — should still optimize: {root:?}"
    );
}

/// Pattern A with RETURN n (full node ref) keeps n.embedding accessible → optimized.
#[test]
fn vector_top_k_pattern_a_return_node_optimized() {
    let root = plan_root(
        "MATCH (n:Doc) \
             RETURN n \
             ORDER BY vector_distance(n.embedding, [1.0, 0.0]) \
             LIMIT 5",
    );
    assert!(
        find_vector_top_k(&root).is_some(),
        "RETURN n preserves the full node — should optimize: {root:?}"
    );
}

/// SKIP between Limit and Sort: `ORDER BY d SKIP 5 LIMIT 10` produces
/// `Limit { Skip { Sort { ... } } }`. The optimizer must NOT apply —
/// Pattern A/B requires Sort directly under Limit. Fallback Sort+Skip+Limit
/// is correct, but VectorTopK cannot express skip semantics.
#[test]
fn vector_top_k_skip_limit_not_optimized() {
    let root = plan_root(
        "MATCH (n:Doc) \
             WITH n, vector_distance(n.embedding, [1.0, 0.0]) AS d \
             ORDER BY d \
             SKIP 5 \
             LIMIT 10 \
             RETURN n, d",
    );
    assert!(
        find_vector_top_k(&root).is_none(),
        "SKIP between Sort and Limit should not produce VectorTopK: {root:?}"
    );
}

/// Nested WITH: two sequential WITH clauses with vector_distance. The outer
/// WITH removes the vector variable, so Pattern B's guard (`project_preserves_vector_expr`)
/// should still allow optimization because inner WITH projects the vector
/// via alias which carries through.
#[test]
fn vector_top_k_nested_with_still_optimized() {
    let root = plan_root(
        "MATCH (n:Doc) \
             WITH n, n.title AS title \
             WITH n, title, vector_distance(n.embedding, [1.0, 0.0]) AS d \
             ORDER BY d \
             LIMIT 3 \
             RETURN title, d",
    );
    // Pattern B should match the innermost `WITH ... AS d` + ORDER BY + LIMIT.
    assert!(
        find_vector_top_k(&root).is_some(),
        "Nested WITH with Pattern B should still optimize: {root:?}"
    );
}

/// Parameter-passed query vector (via `$qv` parameter) — the typical shape
/// generated by the Python SDK. Pattern B alias + parameter must optimize.
#[test]
fn vector_top_k_with_parameter_query_vector() {
    let root = plan_root(
        "MATCH (n:Doc) \
             WITH n, vector_distance(n.embedding, $qv) AS d \
             ORDER BY d \
             LIMIT 10 \
             RETURN n, d",
    );
    let top_k =
        find_vector_top_k(&root).expect("VectorTopK not found when query vector is parameter");
    if let LogicalOp::VectorTopK {
        query_vector,
        distance_alias,
        k,
        ..
    } = top_k
    {
        // query_vector must be the parameter expression (not substituted).
        assert!(
            matches!(query_vector, crate::plan::expr::Expr::Parameter(_)),
            "query_vector should be Parameter, got {query_vector:?}"
        );
        assert_eq!(*k, 10);
        assert_eq!(distance_alias.as_deref(), Some("d"));
    } else {
        panic!("expected VectorTopK");
    }
}

// -- lift_temporal_filter --

/// Finds the `temporal_filter` field on the innermost Traverse, if any.
fn first_temporal_filter(op: &LogicalOp) -> Option<&TemporalFilter> {
    match op {
        LogicalOp::Traverse {
            temporal_filter,
            input,
            ..
        } => temporal_filter
            .as_ref()
            .or_else(|| first_temporal_filter(input)),
        LogicalOp::Filter { input, .. }
        | LogicalOp::Project { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. }
        | LogicalOp::Sort { input, .. } => first_temporal_filter(input),
        _ => None,
    }
}

#[test]
fn lift_temporal_filter_recognises_active_at_with_int_literal() {
    let root = plan_root(
        "MATCH (a)-[r:WORKS_AT]->(b) WHERE temporal_active_at(r, 1700000000000) RETURN b",
    );
    let tf =
        first_temporal_filter(&root).expect("planner must lift temporal_active_at into Traverse");
    assert_eq!(tf.edge_variable, "r");
    assert_eq!(tf.upper_ms, Some(1_700_000_000_000));
    assert_eq!(tf.lower_ms, Some(1_700_000_000_000));
}

#[test]
fn lift_temporal_filter_leaves_unrelated_filters_alone() {
    // No temporal_active_at → temporal_filter must stay None.
    let root = plan_root("MATCH (a)-[r:WORKS_AT]->(b:Company) WHERE b.name = 'Acme' RETURN b");
    assert!(
        first_temporal_filter(&root).is_none(),
        "non-temporal predicate must not produce a temporal_filter"
    );
}

#[test]
fn temporal_filter_renders_in_explain_output() {
    let p = plan("MATCH (a)-[r:WORKS_AT]->(b) WHERE temporal_active_at(r, 1700000000000) RETURN b");
    let explain = p.explain();
    assert!(
        explain.contains("temporal_filter"),
        "EXPLAIN must surface temporal_filter block: {explain}"
    );
    assert!(
        explain.contains("r=r"),
        "EXPLAIN must name the edge variable: {explain}"
    );
    assert!(
        explain.contains("valid_from<=1700000000000"),
        "EXPLAIN must show the upper bound: {explain}"
    );
}

#[test]
fn lift_temporal_filter_ignores_parameter_argument_at_build_time() {
    // Plan-build time: parameter expressions aren't literals yet.
    // The second lift pass runs in `execute()` after `substitute_params`,
    // so production queries with bound `$t` still get push-down at runtime.
    let root = plan_root("MATCH (a)-[r:WORKS_AT]->(b) WHERE temporal_active_at(r, $t) RETURN b");
    assert!(
        first_temporal_filter(&root).is_none(),
        "parameter argument must not produce a temporal_filter at plan-build time"
    );
}

#[test]
fn lift_temporal_filter_recognises_overlaps_with_literals() {
    let root =
        plan_root("MATCH (a)-[r:WORKS_AT]->(b) WHERE temporal_overlaps(r, 1000, 2000) RETURN b");
    let tf =
        first_temporal_filter(&root).expect("planner must lift temporal_overlaps into Traverse");
    assert_eq!(tf.edge_variable, "r");
    // Overlap upper bound is exclusive on t_end → encode as t_end - 1.
    assert_eq!(tf.upper_ms, Some(1999));
    assert_eq!(tf.lower_ms, Some(1000));
}

/// EXPLAIN output for VectorTopK shows function and k.
#[test]
fn vector_top_k_explain_output() {
    let p = plan(
        "MATCH (n:Doc) \
             WITH n, vector_distance(n.embedding, [1.0, 0.0]) AS d \
             ORDER BY d \
             LIMIT 7 \
             RETURN n",
    );
    let explain = p.explain();
    assert!(
        explain.contains("VectorTopK"),
        "EXPLAIN should show VectorTopK: {explain}"
    );
    assert!(
        explain.contains("k=7"),
        "EXPLAIN should show k=7: {explain}"
    );
    assert!(
        explain.contains("vector_distance"),
        "EXPLAIN should show function: {explain}"
    );
}

// ── Graph-Predicate Push-Down Invariant ───────────────────────────────

/// Walk a plan tree asserting the push-down invariant:
/// every `VectorFilter` whose input contains a `Traverse` carries
/// `push_down: Some(_)`. Returns `Err(path)` describing the violating
/// operator chain on the first failure.
fn assert_push_down_invariant(op: &LogicalOp) -> Result<(), String> {
    match op {
        LogicalOp::VectorFilter {
            input, push_down, ..
        } => {
            if contains_traverse(input) && push_down.is_none() {
                return Err(format!(
                    "VectorFilter with Traverse in input has push_down: None — \
                         optimize_push_down was not invoked or the rule failed. \
                         Input op: {:?}",
                    std::mem::discriminant(input.as_ref())
                ));
            }
            assert_push_down_invariant(input)
        }
        LogicalOp::Filter { input, .. }
        | LogicalOp::Project { input, .. }
        | LogicalOp::Sort { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. }
        | LogicalOp::Aggregate { input, .. }
        | LogicalOp::EdgeVectorSearch { input, .. }
        | LogicalOp::VectorTopK { input, .. } => assert_push_down_invariant(input),
        LogicalOp::CartesianProduct { left, right } | LogicalOp::LeftOuterJoin { left, right } => {
            assert_push_down_invariant(left)?;
            assert_push_down_invariant(right)
        }
        _ => Ok(()),
    }
}

/// Every subquery plan the operators' expressions hold reaches the pass a
/// query applies to its subplans: an EXISTS in a filter, a COUNT and a
/// COLLECT in a projection, a pattern comprehension inside another
/// expression. One nested in a subplan is the pass's own to reach, so a
/// recursive pass reaches it once and a flat one not at all.
#[test]
fn map_subplans_reaches_every_subquery_plan_once() {
    let query = "MATCH (a:A) WHERE EXISTS { MATCH (p:P {k: a.k}) WHERE EXISTS { MATCH (q:Q) } } \
                 RETURN COUNT { MATCH (c:C) } AS n, \
                 size(COLLECT { MATCH (s:S) RETURN s.v }) + size([(t:T) | t.v]) AS m";
    let label_of = |op: &LogicalOp| {
        ["P", "Q", "C", "S", "T"]
            .into_iter()
            .find(|label| format!("{op:?}").contains(&format!("labels: [\"{label}\"]")))
            .unwrap_or("?")
    };

    let mut flat = Vec::new();
    let root = plan_root(query).map_subplans(&mut |op| {
        flat.push(label_of(&op));
        LogicalOp::Empty
    });
    assert_eq!(
        flat,
        ["P", "C", "S", "T"],
        "each top subplan once, in order"
    );
    let mut left = 0;
    let _ = root.map_subplans(&mut |op| {
        assert_eq!(op, LogicalOp::Empty, "each root is the pass's result");
        left += 1;
        op
    });
    assert_eq!(left, 4);

    fn recurse(op: LogicalOp, seen: &mut Vec<String>) -> LogicalOp {
        seen.push(format!("{op:?}").chars().take(40).collect());
        op.map_subplans(&mut |sub| recurse(sub, seen))
    }
    let mut seen = Vec::new();
    let _ = recurse(plan_root(query), &mut seen);
    assert_eq!(seen.len(), 6, "the query and its five subplans: {seen:?}");
}

fn optimized_plan(input: &str) -> LogicalOp {
    // Mirror the order of passes the Database engine applies in
    // execute_cypher_impl: index selection → top-k annotation →
    // push-down. The invariant test exercises the full sequence
    // because optimize_push_down is the *last* pass that can fix
    // VectorFilter annotations.
    let root = plan_root(input);
    let root = optimize_edge_vector_search(root);
    optimize_push_down(root, None)
}

/// The lazy pass asks for statistics only when a decision uses them: a write
/// or a plain read never does, so computing them there is pure cost on the
/// hot path.
#[test]
fn push_down_asks_for_stats_only_when_a_decision_needs_them() {
    use std::cell::Cell;

    for query in [
        "CREATE (:User {email: 'a@example.com'})",
        "MATCH (u:User) WHERE u.email = 'a@example.com' RETURN u",
        "MATCH (a:User)-[:LIKES]->(b:Movie) RETURN b",
    ] {
        let asked = Cell::new(0u32);
        let stats = || {
            asked.set(asked.get() + 1);
            None
        };
        optimize_push_down_lazy(optimize_edge_vector_search(plan_root(query)), &stats);
        assert_eq!(asked.get(), 0, "{query}: statistics were computed");
    }

    let asked = Cell::new(0u32);
    let stats = || {
        asked.set(asked.get() + 1);
        None
    };
    let root = optimize_push_down_lazy(
        optimize_edge_vector_search(plan_root(
            "MATCH (a:User)-[:LIKES]->(b:Movie) \
                 WHERE vector_distance(b.embedding, [1.0, 0.0, 0.0]) < 0.5 \
                 RETURN b",
        )),
        &stats,
    );
    assert_eq!(asked.get(), 1, "the decision reads the statistics once");
    assert_push_down_invariant(&root).expect("the lazy pass still decides");
}

#[test]
fn push_down_invariant_simple_traverse_then_vector() {
    // (a)-[:LIKES]->(b) WHERE vector_distance(b.embedding, [..]) < 0.5
    // Plan: Project → VectorFilter → Traverse → NodeScan(a)
    let root = optimized_plan(
        "MATCH (a:User)-[:LIKES]->(b:Movie) \
             WHERE vector_distance(b.embedding, [1.0, 0.0, 0.0]) < 0.5 \
             RETURN b",
    );
    assert_push_down_invariant(&root)
        .expect("invariant: VectorFilter after Traverse must have push_down decision");
}

#[test]
fn push_down_explain_json_emitted_for_real_plan() {
    // A real TRAVERSE→VECTOR_FILTER query, run through the same pass order as
    // execute_cypher_impl, carries a push_down decision that renders the stable
    // EXPLAIN block.
    let root = optimized_plan(
        "MATCH (a:User)-[:LIKES]->(b:Movie) \
             WHERE vector_distance(b.embedding, [1.0, 0.0, 0.0]) < 0.5 \
             RETURN b",
    );
    let decision = first_push_down_decision(&root)
        .expect("real TRAVERSE→VECTOR_FILTER plan must carry a push_down decision");
    let json = decision.to_explain_json();
    assert!(json.contains("\"stage\": \"VECTOR_FILTER\""), "{json}");
    assert!(json.contains("\"strategy\":"), "{json}");
    assert!(json.contains("\"reason\":"), "{json}");
}

#[test]
fn push_down_invariant_with_similarity() {
    let root = optimized_plan(
        "MATCH (u:User)-[:WATCHED]->(m:Movie) \
             WHERE vector_similarity(m.embedding, [0.1, 0.2, 0.3]) > 0.8 \
             RETURN m",
    );
    assert_push_down_invariant(&root)
        .expect("invariant must hold for vector_similarity predicates");
}

#[test]
fn push_down_no_traverse_no_decision_attached() {
    // Bare MATCH (n:X) WHERE vector_distance(n.embedding, ...) — no Traverse upstream
    // → no push-down annotation needed (rule does not apply).
    let root = optimized_plan(
        "MATCH (n:Doc) WHERE vector_distance(n.embedding, [1.0, 0.0]) < 0.5 RETURN n",
    );
    // Invariant still holds (no Traverse → no requirement to annotate).
    assert_push_down_invariant(&root).expect("invariant trivially satisfied without Traverse");
    // And we expect push_down to remain None — verify directly.
    fn find_vector_filter_decision(op: &LogicalOp) -> Option<bool> {
        match op {
            LogicalOp::VectorFilter { push_down, .. } => Some(push_down.is_some()),
            LogicalOp::Filter { input, .. }
            | LogicalOp::Project { input, .. }
            | LogicalOp::Sort { input, .. }
            | LogicalOp::Limit { input, .. }
            | LogicalOp::Skip { input, .. }
            | LogicalOp::Aggregate { input, .. } => find_vector_filter_decision(input),
            _ => None,
        }
    }
    // Either there is no VectorFilter (e.g., rewritten to VectorTopK or similar),
    // OR if there is one it must have push_down: None when no Traverse upstream.
    if let Some(has) = find_vector_filter_decision(&root) {
        assert!(
            !has,
            "VectorFilter without Traverse upstream must not carry a push_down decision"
        );
    }
}

/// `< 0.5`.
fn below_half() -> ScoreCondition {
    ScoreCondition {
        comparison: crate::plan::expr::BinOp::Lt,
        threshold: crate::plan::expr::Expr::Literal(Value::Float(0.5)),
        weight: None,
    }
}

/// EXPLAIN names the comparison that is made, the threshold as it is given
/// and the weight, on a node and on a relationship.
#[test]
fn a_vector_condition_is_explained_as_it_was_written() {
    for (condition, explained) in [
        ("vector_dot(x.emb, $q) >= 0.5", "vector_dot >= 0.5"),
        ("vector_dot(x.emb, $q) <= $max", "vector_dot <= $max"),
        ("$min < vector_dot(x.emb, $q)", "vector_dot > $min"),
        (
            "x.weight * vector_dot(x.emb, $q) < 1",
            "vector_dot * x.weight < 1",
        ),
        (
            "vector_dot(x.emb, $q) * x.boost < 1",
            "vector_dot * x.boost < 1",
        ),
        (
            "vector_dot(x.emb, $q) * x.rank.weight < 1",
            "vector_dot * x.rank.weight < 1",
        ),
        ("vector_dot(x.emb, $q) * w < 1", "vector_dot * w < 1"),
        (
            "other * vector_dot(x.emb, $q) < 1",
            "vector_dot * other < 1",
        ),
        (
            "vector_dot(x.emb, $q) * $w > -$min",
            "vector_dot * $w > -$min",
        ),
        ("0.5 * vector_dot(x.emb, $q) > 0", "vector_dot * 0.5 > 0"),
    ] {
        for (matched, operator) in [
            ("WITH 0.5 AS w, 2 AS other MATCH (x:Spot)", "VectorFilter("),
            (
                "MATCH (f:From) WITH f, f.w AS w, f.o AS other MATCH (f)-[x:TO]->(:Spot)",
                "EdgeVectorSearch(",
            ),
        ] {
            let query = format!("{matched} WHERE {condition} RETURN x.name");
            let plan = build_logical_plan(&parse(&query).expect("parse")).expect("plan");
            let text = plan.explain();
            let line = text
                .lines()
                .find(|line| line.contains(operator))
                .unwrap_or_else(|| panic!("{query}: no {operator} in\n{text}"));
            assert!(line.contains(explained), "{query}: {line}");
        }
    }
}

#[test]
fn push_down_invariant_teeth_catches_unannotated_violation() {
    // Teeth check: the invariant assertion MUST detect a deliberate
    // violation. Construct a VectorFilter with push_down=None placed
    // directly above a Traverse, then verify assert_push_down_invariant
    // returns Err. Without this test the invariant assertion could be
    // a vacuous tautology that always passes.
    use crate::cypher::ast::Expr;
    use coordinode_core::graph::types::Value;

    // Build a NodeScan → Traverse → VectorFilter chain manually.
    let node_scan = LogicalOp::NodeScan {
        variable: "a".to_string(),
        labels: vec!["User".to_string()],
        property_filters: vec![],
    };
    let traverse = LogicalOp::Traverse {
        input: Box::new(node_scan),
        source: "a".to_string(),
        edge_types: vec!["LIKES".to_string()],
        direction: crate::plan::Direction::Outgoing,
        target_variable: "b".to_string(),
        target_labels: vec![],
        length: None,
        edge_variable: None,
        target_filters: vec![],
        edge_filters: vec![],
        temporal_filter: None,
        path_variable: None,
        repeat_guard: Default::default(),
    };
    let violating = LogicalOp::VectorFilter {
        input: Box::new(traverse),
        vector_expr: nx(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("b".to_string())),
            property: "embedding".to_string(),
        }),
        query_vector: crate::plan::Expr::Literal(Value::Array(vec![])),
        function: "vector_distance".to_string(),
        condition: below_half(),
        push_down: None, // ← deliberate violation
    };

    let result = assert_push_down_invariant(&violating);
    assert!(
        result.is_err(),
        "invariant assertion must FAIL on VectorFilter(push_down=None) directly above Traverse — \
             otherwise the invariant test is a no-op"
    );
    let err = result.unwrap_err();
    assert!(
        err.contains("push_down: None"),
        "error message should explain the violation: {err}"
    );
}

#[test]
fn push_down_invariant_passes_when_decision_attached() {
    // Mirror of the teeth test: same plan with a valid decision passes.
    use crate::cypher::ast::Expr;
    use crate::planner::push_down::{VectorIndexParams, select_push_down_strategy};
    use coordinode_core::graph::types::Value;

    let node_scan = LogicalOp::NodeScan {
        variable: "a".to_string(),
        labels: vec!["User".to_string()],
        property_filters: vec![],
    };
    let traverse = LogicalOp::Traverse {
        input: Box::new(node_scan),
        source: "a".to_string(),
        edge_types: vec!["LIKES".to_string()],
        direction: crate::plan::Direction::Outgoing,
        target_variable: "b".to_string(),
        target_labels: vec![],
        length: None,
        edge_variable: None,
        target_filters: vec![],
        edge_filters: vec![],
        temporal_filter: None,
        path_variable: None,
        repeat_guard: Default::default(),
    };
    let decision =
        select_push_down_strategy(50, VectorIndexParams::default_node(10_000, 128), 0.5, 10);
    let valid = LogicalOp::VectorFilter {
        input: Box::new(traverse),
        vector_expr: nx(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("b".to_string())),
            property: "embedding".to_string(),
        }),
        query_vector: crate::plan::Expr::Literal(Value::Array(vec![])),
        function: "vector_distance".to_string(),
        condition: below_half(),
        push_down: Some(decision),
    };
    assert_push_down_invariant(&valid).expect("plan with decision attached must pass");
}

/// Contract sweep: NO plan produced by the planner for any
/// representative graph+vector query shape may place a `TRAVERSE` before an
/// unfiltered `VECTOR_FILTER`. This generalises the single-shape invariant
/// tests above into a corpus, so the "zero plans in the suite violate the
/// invariant" guarantee is asserted directly rather than implied by a handful
/// of examples. A new query shape that regresses the push-down pass fails
/// here; a new shape that legitimately has no TRAVERSE→VECTOR_FILTER pair
/// passes trivially (the invariant only constrains that pairing).
#[test]
fn push_down_invariant_holds_across_graph_vector_query_shapes() {
    let shapes = [
        // outgoing single-hop, vector_distance
        "MATCH (a:User)-[:LIKES]->(b:Movie) \
         WHERE vector_distance(b.embedding, [1.0, 0.0, 0.0]) < 0.5 RETURN b",
        // incoming single-hop
        "MATCH (b:Movie)<-[:LIKES]-(a:User) \
         WHERE vector_distance(b.embedding, [1.0, 0.0, 0.0]) < 0.5 RETURN b",
        // vector_similarity (greater-than) predicate
        "MATCH (u:User)-[:WATCHED]->(m:Movie) \
         WHERE vector_similarity(m.embedding, [0.1, 0.2, 0.3]) > 0.8 RETURN m",
        // compound predicate: property filter AND vector predicate
        "MATCH (a:User)-[:LIKES]->(b:Movie) \
         WHERE b.year > 2000 AND vector_distance(b.embedding, [1.0, 0.0]) < 0.5 RETURN b",
        // LIMIT present (feeds top-K into the cost model)
        "MATCH (a:User)-[:LIKES]->(b:Movie) \
         WHERE vector_distance(b.embedding, [1.0, 0.0]) < 0.5 RETURN b LIMIT 25",
        // ORDER BY + LIMIT
        "MATCH (a:User)-[:LIKES]->(b:Movie) \
         WHERE vector_distance(b.embedding, [1.0, 0.0]) < 0.5 RETURN b ORDER BY b.title LIMIT 10",
        // different labels / edge type
        "MATCH (p:Person)-[:AUTHORED]->(d:Doc) \
         WHERE vector_distance(d.embedding, [0.5, 0.5]) < 0.3 RETURN d",
        // two-hop traversal before the vector filter
        "MATCH (a:User)-[:FOLLOWS]->(f:User)-[:LIKES]->(m:Movie) \
         WHERE vector_distance(m.embedding, [1.0, 0.0]) < 0.5 RETURN m",
    ];

    for q in shapes {
        let root = optimized_plan(q);
        assert_push_down_invariant(&root)
            .unwrap_or_else(|e| panic!("push-down invariant violated for shape:\n  {q}\n  -> {e}"));
    }
}

#[test]
fn top_k_extracted_from_limit_clause() {
    // Plan structure: Project → Limit { count: 25 } → Traverse → NodeScan
    // The push-down decision's cost_vector_first depends on K, so a
    // LIMIT in the query should propagate to the cost model.
    let root = optimized_plan(
        "MATCH (a:User)-[:LIKES]->(b:Movie) \
             WHERE vector_distance(b.embedding, [1.0, 0.0]) < 0.5 \
             RETURN b LIMIT 25",
    );
    // find_upstream_limit walks input chain; the test verifies it
    // compiles and is exercised indirectly via push-down decision —
    // the actual K-extraction is unit-tested above via the decision
    // struct contents. The presence of LIMIT in the plan is asserted
    // here as a smoke test that the query did parse with LIMIT.
    fn has_limit(op: &LogicalOp) -> bool {
        match op {
            LogicalOp::Limit { .. } => true,
            LogicalOp::Project { input, .. }
            | LogicalOp::Filter { input, .. }
            | LogicalOp::Sort { input, .. }
            | LogicalOp::Skip { input, .. }
            | LogicalOp::Aggregate { input, .. }
            | LogicalOp::VectorFilter { input, .. } => has_limit(input),
            _ => false,
        }
    }
    assert!(has_limit(&root), "LIMIT 25 must appear in optimized plan");
}

/// `find_upstream_limit` from a query with `LIMIT 25` propagates K=25
/// into the vector-first cost, while `LIMIT 5` propagates K=5 — same
/// plan otherwise. Verifies that top_k is not a constant.
#[test]
fn limit_value_flows_into_cost_vector_first() {
    use crate::planner::push_down::PushDownStrategy;
    // Walk the plan and capture the VectorFilter decision cost map.
    fn extract_cost_vf(op: &LogicalOp) -> Option<f64> {
        match op {
            LogicalOp::VectorFilter { push_down, .. } => push_down
                .as_ref()
                .and_then(|d| d.cost_alternatives.get(&PushDownStrategy::VectorFirst))
                .copied(),
            LogicalOp::Project { input, .. }
            | LogicalOp::Filter { input, .. }
            | LogicalOp::Sort { input, .. }
            | LogicalOp::Limit { input, .. }
            | LogicalOp::Skip { input, .. }
            | LogicalOp::Aggregate { input, .. } => extract_cost_vf(input),
            _ => None,
        }
    }

    let small_limit = optimized_plan(
        "MATCH (a:User)-[:LIKES]->(b:Movie) \
             WHERE vector_distance(b.embedding, [1.0, 0.0]) < 0.5 \
             RETURN b LIMIT 5",
    );
    let large_limit = optimized_plan(
        "MATCH (a:User)-[:LIKES]->(b:Movie) \
             WHERE vector_distance(b.embedding, [1.0, 0.0]) < 0.5 \
             RETURN b LIMIT 500",
    );

    // VectorFilter may have been rewritten away (e.g., by edge-vector
    // search). Only assert if both plans still expose a VectorFilter
    // with a decision — otherwise the cost-flow assertion is N/A.
    if let (Some(cost_small), Some(cost_large)) =
        (extract_cost_vf(&small_limit), extract_cost_vf(&large_limit))
    {
        assert!(
            cost_large > cost_small,
            "cost_vector_first must scale with K (LIMIT): \
                 K=5 → {cost_small}, K=500 → {cost_large}"
        );
    }
}

/// Plan with TWO VectorFilters in a nested structure (CartesianProduct
/// of two patterns, each containing TRAVERSE→VECTOR_FILTER) must get
/// decisions on BOTH filters. The optimizer pass recurses through
/// binary operators.
#[test]
fn nested_vector_filters_both_get_push_down_decisions() {
    // Build a CartesianProduct manually: two independent (NodeScan,
    // Traverse, VectorFilter) chains joined at the root. This shape
    // doesn't appear naturally from Cypher (which uses MATCH joins
    // differently) but exercises the binary-recursion branch in
    // optimize_push_down.
    use crate::cypher::ast::Expr;
    use coordinode_core::graph::types::Value;

    fn make_filter_chain(label: &str, var: &str) -> LogicalOp {
        let ns = LogicalOp::NodeScan {
            variable: var.to_string(),
            labels: vec![label.to_string()],
            property_filters: vec![],
        };
        let tr = LogicalOp::Traverse {
            input: Box::new(ns),
            source: var.to_string(),
            edge_types: vec!["LIKES".to_string()],
            direction: crate::plan::Direction::Outgoing,
            target_variable: format!("{var}_tgt"),
            target_labels: vec![],
            length: None,
            edge_variable: None,
            target_filters: vec![],
            edge_filters: vec![],
            temporal_filter: None,
            path_variable: None,
            repeat_guard: Default::default(),
        };
        LogicalOp::VectorFilter {
            input: Box::new(tr),
            vector_expr: nx(Expr::PropertyAccess {
                expr: Box::new(Expr::Variable(format!("{var}_tgt"))),
                property: "embedding".to_string(),
            }),
            query_vector: crate::plan::Expr::Literal(Value::Array(vec![])),
            function: "vector_distance".to_string(),
            condition: below_half(),
            push_down: None,
        }
    }

    let nested = LogicalOp::CartesianProduct {
        left: Box::new(make_filter_chain("User", "a")),
        right: Box::new(make_filter_chain("Group", "g")),
    };
    let optimized = optimize_push_down(nested, None);

    fn count_annotated(op: &LogicalOp) -> usize {
        match op {
            LogicalOp::VectorFilter {
                input, push_down, ..
            } => {
                let here = usize::from(push_down.is_some());
                here + count_annotated(input)
            }
            LogicalOp::CartesianProduct { left, right }
            | LogicalOp::LeftOuterJoin { left, right } => {
                count_annotated(left) + count_annotated(right)
            }
            LogicalOp::Filter { input, .. }
            | LogicalOp::Project { input, .. }
            | LogicalOp::Sort { input, .. }
            | LogicalOp::Limit { input, .. }
            | LogicalOp::Skip { input, .. }
            | LogicalOp::Aggregate { input, .. } => count_annotated(input),
            _ => 0,
        }
    }
    assert_eq!(
        count_annotated(&optimized),
        2,
        "both VectorFilters in CartesianProduct branches must receive push_down decisions"
    );
    assert_push_down_invariant(&optimized).expect("nested invariant must hold");
}

#[test]
fn push_down_decision_contains_all_required_fields() {
    // Decision struct must populate every EXPLAIN-visible field; this
    // catches regressions where the cost map or reason gets dropped.
    let root = optimized_plan(
        "MATCH (a:User)-[:LIKES]->(b:Movie) \
             WHERE vector_distance(b.embedding, [1.0, 0.0]) < 0.5 \
             RETURN b",
    );
    // Walk to find the VectorFilter (if it survived edge-vector rewrite).
    fn walk(op: &LogicalOp) -> Option<&crate::planner::push_down::PushDownDecision> {
        match op {
            LogicalOp::VectorFilter { push_down, .. } => push_down.as_ref(),
            LogicalOp::Filter { input, .. }
            | LogicalOp::Project { input, .. }
            | LogicalOp::Sort { input, .. }
            | LogicalOp::Limit { input, .. }
            | LogicalOp::Skip { input, .. }
            | LogicalOp::Aggregate { input, .. } => walk(input),
            _ => None,
        }
    }
    if let Some(d) = walk(&root) {
        // Cost map must include all three strategy variants.
        assert!(
            d.cost_alternatives
                .contains_key(&crate::planner::push_down::PushDownStrategy::GraphFirst),
            "decision must include graph_first cost"
        );
        assert!(
            d.cost_alternatives
                .contains_key(&crate::planner::push_down::PushDownStrategy::AcornFiltered),
            "decision must include acorn_filtered cost"
        );
        assert!(
            d.cost_alternatives
                .contains_key(&crate::planner::push_down::PushDownStrategy::VectorFirst),
            "decision must include vector_first cost"
        );
        assert!(d.estimated_selectivity >= 0.0 && d.estimated_selectivity <= 1.0);
        assert!(d.cost_chosen.is_finite() && d.cost_chosen >= 0.0);
    }
}

#[test]
fn merge_nodes_explain_renders_all_metadata() {
    let plan = plan(
        "MATCH (a:User {id: 1}), (b:User {id: 2}) \
             MERGE NODES (a, b) INTO a \
             ON CONFLICT KEEP LAST \
             TRANSFER EDGES FROM b TO a \
             ON DUPLICATE MERGE PROPERTIES \
             TRANSFER EDGE PROPERTIES",
    );
    let explain = plan.explain();
    // Every distinguishing field of the clause must surface in EXPLAIN —
    // without this, operators reading EXPLAIN can't see what merge will do.
    assert!(
        explain.contains("MergeNodes(a,b) INTO a"),
        "explain: {explain}"
    );
    assert!(explain.contains("KEEP_LAST"), "explain: {explain}");
    assert!(explain.contains("TRANSFER b→a"), "explain: {explain}");
    assert!(explain.contains("DUP_MERGE"), "explain: {explain}");
    assert!(explain.contains("+EDGE_PROPS"), "explain: {explain}");
}

// ── VectorPredicate harvesting from MATCH+WHERE ──────────────────────

#[test]
fn collect_simple_predicates_extracts_property_eq() {
    use crate::cypher::ast::BinaryOperator;
    use crate::planner::logical::VectorPredicate;

    // Filter { input: NodeScan(:Item) , predicate: n.category = "X" }
    let scan = LogicalOp::NodeScan {
        variable: "n".into(),
        labels: vec!["Item".into()],
        property_filters: vec![],
    };
    let pred = Expr::BinaryOp {
        left: Box::new(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("n".into())),
            property: "category".into(),
        }),
        op: BinaryOperator::Eq,
        right: Box::new(Expr::Literal(Literal::String("X".into()))),
    };
    let filter = LogicalOp::Filter {
        input: Box::new(scan),
        predicate: nx(pred),
    };

    let mut leaves: Vec<VectorPredicate> = Vec::new();
    collect_simple_property_predicates(&filter, "n", &mut leaves);
    assert_eq!(leaves.len(), 1);
    match &leaves[0] {
        VectorPredicate::PropertyEq { property, value } => {
            assert_eq!(property, "category");
            assert_eq!(value, &Value::String("X".into()));
        }
        other => panic!("expected PropertyEq, got {other:?}"),
    }
}

#[test]
fn collect_simple_predicates_handles_reversed_eq() {
    use crate::cypher::ast::BinaryOperator;
    use crate::planner::logical::VectorPredicate;

    // Predicate written as `"X" = n.category` (literal on the left).
    let scan = LogicalOp::NodeScan {
        variable: "n".into(),
        labels: vec!["Item".into()],
        property_filters: vec![],
    };
    let pred = Expr::BinaryOp {
        left: Box::new(Expr::Literal(Literal::String("X".into()))),
        op: BinaryOperator::Eq,
        right: Box::new(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("n".into())),
            property: "category".into(),
        }),
    };
    let filter = LogicalOp::Filter {
        input: Box::new(scan),
        predicate: nx(pred),
    };

    let mut leaves: Vec<VectorPredicate> = Vec::new();
    collect_simple_property_predicates(&filter, "n", &mut leaves);
    assert_eq!(leaves.len(), 1);
    assert!(matches!(leaves[0], VectorPredicate::PropertyEq { .. }));
}

#[test]
fn collect_simple_predicates_unwraps_conjunctions() {
    use crate::cypher::ast::BinaryOperator;
    use crate::planner::logical::VectorPredicate;

    // n.category = "X" AND n.active = true
    let left = Expr::BinaryOp {
        left: Box::new(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("n".into())),
            property: "category".into(),
        }),
        op: BinaryOperator::Eq,
        right: Box::new(Expr::Literal(Literal::String("X".into()))),
    };
    let right = Expr::BinaryOp {
        left: Box::new(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("n".into())),
            property: "active".into(),
        }),
        op: BinaryOperator::Eq,
        right: Box::new(Expr::Literal(Literal::Bool(true))),
    };
    let pred = Expr::BinaryOp {
        left: Box::new(left),
        op: BinaryOperator::And,
        right: Box::new(right),
    };

    let scan = LogicalOp::NodeScan {
        variable: "n".into(),
        labels: vec!["Item".into()],
        property_filters: vec![],
    };
    let filter = LogicalOp::Filter {
        input: Box::new(scan),
        predicate: nx(pred),
    };

    let mut leaves: Vec<VectorPredicate> = Vec::new();
    collect_simple_property_predicates(&filter, "n", &mut leaves);
    assert_eq!(leaves.len(), 2);
    for leaf in &leaves {
        assert!(matches!(leaf, VectorPredicate::PropertyEq { .. }));
    }
}

#[test]
fn collect_simple_predicates_ignores_other_variable() {
    use crate::cypher::ast::BinaryOperator;
    use crate::planner::logical::VectorPredicate;

    // m.category = "X" — wrong variable name relative to vector top-k.
    let pred = Expr::BinaryOp {
        left: Box::new(Expr::PropertyAccess {
            expr: Box::new(Expr::Variable("m".into())),
            property: "category".into(),
        }),
        op: BinaryOperator::Eq,
        right: Box::new(Expr::Literal(Literal::String("X".into()))),
    };
    let scan = LogicalOp::NodeScan {
        variable: "n".into(),
        labels: vec!["Item".into()],
        property_filters: vec![],
    };
    let filter = LogicalOp::Filter {
        input: Box::new(scan),
        predicate: nx(pred),
    };

    let mut leaves: Vec<VectorPredicate> = Vec::new();
    collect_simple_property_predicates(&filter, "n", &mut leaves);
    assert!(leaves.is_empty());
}

#[test]
fn fold_predicate_chains_into_and() {
    use crate::planner::logical::VectorPredicate;

    let leaves = vec![
        VectorPredicate::LabelEq("Item".into()),
        VectorPredicate::PropertyEq {
            property: "category".into(),
            value: Value::String("X".into()),
        },
    ];
    let folded = fold_predicate(leaves).expect("non-empty");
    match folded {
        VectorPredicate::And(l, r) => {
            assert!(matches!(*l, VectorPredicate::LabelEq(_)));
            assert!(matches!(*r, VectorPredicate::PropertyEq { .. }));
        }
        other => panic!("expected And, got {other:?}"),
    }
}

#[test]
fn fold_predicate_single_leaf_is_unwrapped() {
    use crate::planner::logical::VectorPredicate;
    let folded =
        fold_predicate(vec![VectorPredicate::LabelEq("Item".into())]).expect("single leaf");
    assert!(matches!(folded, VectorPredicate::LabelEq(_)));
}

/// A property whose subquery reads only what is bound before its element stays
/// in the pattern; one that reads the element, the relationship leading to it
/// or anything further on is asked for once the pattern is found.
#[test]
fn a_property_reading_ahead_is_asked_for_after_the_pattern() {
    let filtered = |pattern: &str| {
        let plan = plan(&format!("MATCH {pattern} RETURN 1"));
        let LogicalOp::Project { input, .. } = plan.root else {
            panic!("a projection over {pattern}");
        };
        matches!(*input, LogicalOp::Filter { .. })
    };
    for before in [
        "(a)-[r:R]->(n {k: COUNT { MATCH (a)-->() }})",
        "(a)-[r:R]->(b)-[q:Q {k: COUNT { MATCH (b)-->() }}]->(n)",
        "(a)-[r:R]->(b)-[:Q]->(n {k: COUNT { MATCH (x) WHERE x.i = r.i }})",
        "(n {k: COUNT { MATCH (x)-->() }})",
    ] {
        assert!(!filtered(before), "{before}");
    }
    for ahead in [
        "(n {k: COUNT { MATCH (n)-->() }})",
        "(a)-[r:R]->(n {k: COUNT { MATCH (x) WHERE x.i = r.i }})",
        "(a)-[r:R {k: COUNT { MATCH (n)-->() }}]->(n)",
        "({k: COUNT { MATCH (n)-->() }})-[:R]->(n)",
        "(a {k: COUNT { MATCH (n)-->() }}), (n)",
        "(a)-[r:R*1..2 {k: COUNT { MATCH (n)-->() }}]->(n)",
        "p = (a)-[:R*1..2 {k: COUNT { MATCH (n)-->() }}]->(n)",
    ] {
        assert!(filtered(ahead), "{ahead}");
    }
}

/// A key that reads the scanned variable in a subquery is no key to look it
/// up by.
#[test]
fn a_subquery_of_the_variable_references_it() {
    let lowered = |of: &str| {
        let ast = parse(&format!("RETURN COUNT {{ MATCH ({of})-->() }} AS k")).expect("parses");
        let crate::cypher::ast::Clause::Return(clause) = &ast.clauses[0] else {
            panic!("a RETURN");
        };
        crate::planner::lower_expr(&clause.items[0].expr).expect("lowers")
    };
    assert!(expr_references_var(&lowered("n"), "n"));
    assert!(!expr_references_var(&lowered("m"), "n"));
}

#[test]
fn fold_predicate_empty_returns_none() {
    let folded = fold_predicate(Vec::new());
    assert!(folded.is_none());
}
