use super::*;
use crate::planner::build_logical_plan;

/// What the plan of `query` tells of each list it binds elements of, in the
/// order they are written, those inside subqueries and other bodies included.
fn told(query: &str) -> Vec<Elements> {
    fn of_expr(expr: &mut Expr, out: &mut Vec<Elements>) {
        if let Expr::ListComprehension { elements, .. }
        | Expr::ListQuantifier { elements, .. }
        | Expr::Reduce { elements, .. } = expr
        {
            out.push(elements.clone());
        }
        expr.for_each_child_mut(&mut |child| match child {
            ExprChild::Expr(child) => of_expr(child, out),
            ExprChild::Plan(plan) => plan.root.for_each_expr_mut(&mut |expr| of_expr(expr, out)),
        });
    }
    let ast = crate::cypher::parse(query).expect(query);
    let mut plan = build_logical_plan(&ast).expect(query);
    let mut out = Vec::new();
    plan.root
        .for_each_expr_mut(&mut |expr| of_expr(expr, &mut out));
    out
}

fn kinds(query: &str) -> Vec<ElementKind> {
    told(query).into_iter().map(|e| e.kind).collect()
}

/// Elements taken from nodes and paths are told as such however the statement
/// passes their list on.
#[test]
fn elements_of_nodes_and_paths_are_followed() {
    use ElementKind::{Node, Relationship};
    // Of a node a row binds, its version is found while the statement runs.
    for (query, expected) in [
        (
            "MATCH p = (a)-[:R*]->(b) RETURN [x IN nodes(p) | x.k]",
            Node,
        ),
        (
            "MATCH p = (a)-[:R*]->(b) RETURN [x IN relationships(p) | x.k]",
            Relationship,
        ),
        (
            "MATCH p = (a)-[:R*]->(b) WITH p AS q, 1 AS p RETURN [x IN nodes(q) | x.k]",
            Node,
        ),
        (
            "MATCH p = (a)-[:R*]->(b) WITH nodes(p) AS ns RETURN any(x IN ns WHERE x.k = 1)",
            Node,
        ),
        // A key computed from a variable whose name an aggregate is given.
        (
            "MATCH p = (a)-[:R*]->(b) WITH nodes(p) AS ns, count(*) AS p \
             RETURN [x IN ns | x.k]",
            Node,
        ),
        (
            "MATCH (a)-[r:R]->(b) RETURN [x IN [null, endNode(r)] | x.k]",
            Node,
        ),
        (
            "MATCH p = (a)-[:R*]->(b) RETURN [x IN tail(nodes(p))[0..2] | x.k]",
            Node,
        ),
        (
            "MATCH p = (a)-[:R*]->(b) WITH {ns: nodes(p)} AS m RETURN [x IN m.ns | x.k]",
            Node,
        ),
        (
            "MATCH p = (a)-[:R*]->(b) \
          RETURN [x IN CASE WHEN a.k = 1 THEN nodes(p) ELSE [] END | x.k]",
            Node,
        ),
        (
            "MATCH p = (a)-[:R*]->(b) UNWIND [nodes(p)] AS ns RETURN [x IN ns | x.k]",
            Node,
        ),
        (
            "MATCH p = (a)-[:R*]->(b) WITH {nodes: [1]} AS p RETURN [x IN nodes(p) | x.k]",
            Node,
        ),
    ] {
        let told = told(query);
        assert_eq!(told.len(), 1, "{query}");
        assert_eq!(told[0].kind, expected, "{query}");
        // The plan tells all there is: nothing is found while it runs.
        assert_eq!(told[0].list, None, "{query}");
        assert_eq!(kept_kinds(query), 0, "{query}");
    }
}

/// A node taken out of a row that binds it is known for a node, and the
/// version bound is found with it, kept by each stage that passes it on.
#[test]
fn nodes_out_of_a_row_are_told_with_their_versions() {
    for (query, kept) in [
        (
            "MATCH (a) WITH collect(a) AS ns RETURN reduce(t = 0, x IN ns | t + x.k)",
            1,
        ),
        (
            "MATCH (a)-[r:R]->(b) RETURN [x IN [a, null, endNode(r)] | x.k]",
            0,
        ),
        (
            "MATCH p = (a)-[:R*]->(b) RETURN [x IN tail(nodes(p))[0..2] + b | x.k]",
            0,
        ),
        ("MATCH (a) CREATE (n:S {ks: [x IN [a] | x.k]})", 0),
        (
            "MATCH (a) CALL { WITH a RETURN collect(a) AS ns } RETURN [x IN ns | x.k]",
            1,
        ),
        (
            "MATCH (a) WITH {n: a} AS m WITH m AS l RETURN [x IN [l.n] | x.k]",
            2,
        ),
        // Passed on under a name, a node has its version among its columns.
        ("MATCH (a) WITH a AS b RETURN [x IN [b] | x.k]", 0),
    ] {
        let told = told(query);
        assert_eq!(told.len(), 1, "{query}");
        assert_eq!(told[0].kind, ElementKind::Node, "{query}");
        assert!(told[0].list.is_some(), "{query}");
        assert_eq!(kept_kinds(query), kept, "{query}");
    }
}

/// Versions are found only for a statement that reads or changes an element:
/// one that passes nodes on, counts or compares them pays nothing for them.
#[test]
fn versions_are_left_alone_where_nothing_asks_for_them() {
    for (rest, kept) in [
        ("WITH collect(a) AS ns RETURN size(ns)", 0),
        ("WITH [a] AS ns UNWIND ns AS n RETURN id(n)", 0),
        ("WITH [a] AS ns UNWIND ns AS n RETURN count(DISTINCT n)", 0),
        ("WITH a, [a] AS ns SET a.k = 1 RETURN size(ns)", 0),
        ("WITH [a] AS ns UNWIND ns AS n RETURN n.k", 1),
        ("WITH [a] AS ns UNWIND ns AS n SET n.k = 1", 1),
        ("WITH head([a]) AS n SET n.k = 1", 1),
    ] {
        let query = format!("MATCH (a) {rest}");
        assert_eq!(kept_kinds(&query), kept, "{query}");
    }
}

/// An element a later clause changes tells the row which node it is, by
/// whatever name the clause has it, without the properties nobody reads. A
/// value is no node, though a clause names it.
#[test]
fn a_changed_element_tells_what_it_is() {
    for (rest, asked, changed) in [
        ("UNWIND [a] AS n SET n.k = 1", false, true),
        ("UNWIND [a] AS n WITH n AS m REMOVE m.k", false, true),
        ("UNWIND [a] AS n DELETE n", false, true),
        ("UNWIND [a] AS n SET n.k = n.k + 1", true, true),
        ("UNWIND [a] AS n RETURN n.k", true, false),
        ("UNWIND [a] AS n SET a.k = 1", false, false),
        ("UNWIND [id(a)] AS n SET n.k = 1", false, false),
    ] {
        let query = format!("MATCH (a) {rest}");
        let told = unwound(&query);
        assert_eq!(told.asked_in_rows, asked, "{query}");
        assert_eq!(told.changed_in_rows, changed, "{query}");
    }
}

/// A node an expression picks brings what a later stage asks for by the name
/// it is given, or tells which node it is to a clause that only changes it.
/// Its name in the answer asks for nothing. Bug prevented: it brought only
/// the version, so a property read of it was NULL.
#[test]
fn a_projected_element_brings_what_is_asked_for() {
    /// What each projected item of `query` is asked for and changed, in the
    /// order rows come through them.
    fn of(op: &mut LogicalOp, told: &mut Vec<(bool, bool)>) {
        op.for_each_input_mut(&mut |input| of(input, told));
        if let LogicalOp::Project { items, .. } = op {
            told.extend(items.iter().map(|item| {
                let kinds = item.kinds.as_ref();
                kinds.map_or((false, false), |told| (told.asked, told.changed))
            }));
        }
    }
    for (rest, expected) in [
        ("WITH head([a]) AS x SET x.k = 1", (false, true)),
        ("WITH head([a]) AS x SET x.k = x.k + 1", (true, true)),
        ("WITH head([a]) AS x RETURN x.k", (true, false)),
        ("WITH head([a]) AS x RETURN id(x)", (false, false)),
        ("WITH max(a) AS x RETURN x.k", (true, false)),
        ("WITH head([a]) AS x WITH x AS y RETURN y.k", (true, false)),
        // Passed on, a node has its columns; a value has none to bring.
        ("WITH a AS x SET x.k = x.k + 1", (false, false)),
        ("WITH id(a) AS x SET x.k = x.k + 1", (false, false)),
        ("WITH count(a) AS x RETURN x.k", (false, false)),
        // The answer is not read by the name it goes under.
        (
            "WHERE a.k = 1 RETURN DISTINCT head([a, 1]) AS a",
            (false, false),
        ),
    ] {
        let query = format!("MATCH (a) {rest}");
        let ast = crate::cypher::parse(&query).expect(&query);
        let mut told = Vec::new();
        of(&mut build_logical_plan(&ast).expect(&query).root, &mut told);
        assert_eq!(told.first(), Some(&expected), "{query}");
    }
}

/// So does one picked in a later stage out of the nodes an earlier one
/// gathered.
#[test]
fn a_node_picked_out_of_a_gathered_list_brings_what_is_asked_for() {
    let query = "MATCH (a) WITH collect(a) AS ns WITH head(ns) AS x RETURN x.k";
    let mut plan = build_logical_plan(&crate::cypher::parse(query).expect(query)).expect(query);
    let mut told = Vec::new();
    fn of(op: &mut LogicalOp, told: &mut Vec<(String, bool)>) {
        op.for_each_input_mut(&mut |input| of(input, told));
        if let LogicalOp::Project { items, .. } = op {
            for item in items {
                if let (Some(name), Some(kinds)) = (&item.alias, &item.kinds) {
                    told.push((name.clone(), kinds.asked));
                }
            }
        }
    }
    of(&mut plan.root, &mut told);
    assert!(told.contains(&("x".to_owned(), true)), "{told:?}");
}

/// What a call yields is told apart in its rows only where a node and a number
/// would do different things.
#[test]
fn a_yield_is_told_where_a_later_stage_has_to_know() {
    fn yielded(op: &mut LogicalOp) -> Option<(bool, bool, bool)> {
        if let LogicalOp::ProcedureCall {
            yields: Some(yields),
            ..
        } = op
        {
            return yields.first().map(|y| (y.asked, y.changed, y.told));
        }
        let mut found = None;
        op.for_each_input_mut(&mut |input| found = found.take().or_else(|| yielded(input)));
        found
    }
    for (rest, expected) in [
        ("RETURN x", (false, false, false)),
        ("RETURN x.k", (true, false, true)),
        ("SET x.k = 1", (false, true, true)),
        ("WITH x AS y DELETE y", (false, true, true)),
        ("UNWIND [x] AS y SET y.k = 1", (false, false, true)),
    ] {
        let query = format!("MATCH (a) CALL app.same(id(a)) YIELD node AS x {rest}");
        let ast = crate::cypher::parse(&query).expect(&query);
        let mut plan = build_logical_plan(&ast).expect(&query);
        assert_eq!(yielded(&mut plan.root), Some(expected), "{query}");
    }
}

/// The branches of a UNION are walked apart, and tell the kinds of a column in
/// which they give different things: a node is not equal to a number. Where
/// nothing is compared, or all give the same, they tell none.
#[test]
fn branches_of_a_union_tell_the_kinds_they_differ_in() {
    let ids = "MATCH (b) RETURN [x IN [b] | x.k] AS ns";
    for (query, kept) in [
        (format!("MATCH (a) RETURN [a] AS ns UNION {ids}"), 2),
        (format!("MATCH (a) RETURN [a] AS ns UNION ALL {ids}"), 0),
        (format!("{ids} UNION {ids}"), 0),
    ] {
        let told = told(&query);
        assert!(told.iter().all(|e| e.kind == ElementKind::Node), "{query}");
        assert_eq!(kept_kinds(&query), kept, "{query}");
    }
}

/// How many projected items of `query` keep the kinds of what they hold.
fn kept_kinds(query: &str) -> usize {
    fn of(op: &mut LogicalOp) -> usize {
        let own = match op {
            LogicalOp::Project { items, .. } => {
                items.iter().filter(|item| item.kinds.is_some()).count()
            }
            _ => 0,
        };
        let mut below = 0;
        op.for_each_input_mut(&mut |input| below += of(input));
        own + below
    }
    let ast = crate::cypher::parse(query).expect(query);
    of(&mut build_logical_plan(&ast).expect(query).root)
}

/// A list holding what the statement took from a path among something else is
/// told element by element, and a stage passing it on keeps what was found.
/// Bug prevented: one map added to `relationships(p)` made every relationship
/// in the list a value.
#[test]
fn a_mixed_list_is_told_while_it_is_evaluated() {
    let map = "{type: 'R', source: 1, target: 2, k: 9}";
    let path = "MATCH p = (a)-[:R*]->(b)";
    for (rest, kept) in [
        (format!("RETURN [x IN relationships(p) + [{map}] | x.k]"), 0),
        ("RETURN [x IN nodes(p) + $extra | x.k]".to_owned(), 0),
        (
            "RETURN [x IN CASE WHEN a.k = 1 THEN nodes(p) ELSE $extra END | x.k]".to_owned(),
            0,
        ),
        ("RETURN [x IN [a, 1] | x.k]".to_owned(), 0),
        (
            format!("WITH relationships(p) + [{map}] AS xs RETURN [x IN xs | x.k]"),
            1,
        ),
        (
            format!("WITH relationships(p) + [{map}] AS xs WITH xs AS ys RETURN [x IN ys | x.k]"),
            2,
        ),
    ] {
        let query = format!("{path} {rest}");
        let told = told(&query);
        assert_eq!(told.len(), 1, "{query}");
        assert_eq!(told[0].kind, ElementKind::Differs, "{query}");
        assert!(told[0].list.is_some(), "{query}");
        assert_eq!(kept_kinds(&query), kept, "{query}");
    }
}

/// What UNWIND binds of `query`'s plan.
fn unwound(query: &str) -> Elements {
    fn of(op: &mut LogicalOp) -> Option<Elements> {
        if let LogicalOp::Unwind { elements, .. } = op {
            return Some(elements.clone());
        }
        let mut found = None;
        op.for_each_input_mut(&mut |input| found = found.take().or_else(|| of(input)));
        found
    }
    let ast = crate::cypher::parse(query).expect(query);
    of(&mut build_logical_plan(&ast).expect(query).root).expect(query)
}

/// An unwound node is read from the store only when a later stage asks for a
/// part of it, by whatever name it has there.
#[test]
fn an_unwound_element_is_asked_for_by_what_follows() {
    use ElementKind::{Differs, Node, Value};
    let path = "MATCH p = (a)-[:R*]->(b)";
    for (rest, kind, asked) in [
        ("UNWIND nodes(p) AS n RETURN n.k", Node, true),
        ("UNWIND nodes(p) AS n RETURN labels(n)", Node, true),
        ("UNWIND nodes(p) AS n RETURN id(n)", Node, false),
        ("UNWIND nodes(p) AS n RETURN count(n)", Node, false),
        ("UNWIND nodes(p) AS n WITH n AS m RETURN m.k", Node, true),
        (
            "UNWIND nodes(p) AS n RETURN COUNT { MATCH (c) WHERE c.k = n.k }",
            Node,
            true,
        ),
        ("UNWIND nodes(p) + $extra AS n RETURN n.k", Differs, true),
        ("UNWIND [{k: 1}] AS n RETURN n.k", Value, false),
        ("UNWIND [id(a)] AS n RETURN n.k", Value, false),
    ] {
        let query = format!("{path} {rest}");
        let told = unwound(&query);
        assert_eq!(told.kind, kind, "{query}");
        assert_eq!(told.asked_in_rows, asked, "{query}");
        assert_eq!(told.list.is_some(), kind == Differs, "{query}");
    }
}

/// What a statement answers with keeps no kinds, but for an ORDER BY that
/// reads them and for telling repeated rows, of branches giving different
/// things too.
#[test]
fn an_answer_keeps_no_kinds() {
    let list = "MATCH (a) RETURN [a, 1] AS ns";
    for (query, kept) in [
        (list.to_owned(), 0),
        (format!("{list} SKIP 1 LIMIT 1"), 0),
        (format!("{list} UNION ALL {list}"), 0),
        (format!("{list} UNION {list}"), 2),
        ("MATCH (a) RETURN DISTINCT [a, 1] AS ns".to_owned(), 1),
        ("MATCH (a) RETURN DISTINCT [a] AS ns".to_owned(), 0),
        (
            "MATCH (a) RETURN [a] AS ns UNION RETURN [1] AS ns".to_owned(),
            2,
        ),
        (
            "MATCH (a) RETURN [a] AS ns UNION MATCH (b) RETURN [b] AS ns".to_owned(),
            0,
        ),
        (format!("{list} ORDER BY size([x IN ns WHERE x.k = 1])"), 1),
    ] {
        assert_eq!(kept_kinds(&query), kept, "{query}");
    }
}

/// What an aggregation gathers or picks is told by its argument, and a key it
/// computes by itself: found while it runs when they are not the same every
/// time, for nothing else.
#[test]
fn an_aggregation_tells_what_it_passes_on() {
    /// Of each key and argument, whether its kinds are kept.
    fn kept(op: &mut LogicalOp) -> Option<Vec<bool>> {
        if let LogicalOp::Aggregate { kinds, .. } = op {
            return Some(kinds.iter().map(Option::is_some).collect());
        }
        let mut found = None;
        op.for_each_input_mut(&mut |input| found = found.take().or_else(|| kept(input)));
        found
    }
    use ElementKind::{Differs, Node, Value};
    let mixed = "MATCH (a) UNWIND [a, 1] AS r";
    for (query, kind, of) in [
        (
            format!("{mixed} WITH collect(r) AS xs RETURN [x IN xs | x.k]"),
            Differs,
            vec![true],
        ),
        (
            format!("{mixed} WITH max(r) AS m RETURN [x IN [m] | x.k]"),
            Differs,
            vec![true],
        ),
        (
            format!("{mixed} WITH r, collect(r) AS xs RETURN [x IN xs | x.k]"),
            Differs,
            vec![true, true],
        ),
        (
            format!("{mixed} WITH count(DISTINCT r) AS n RETURN [x IN [n] | x.k]"),
            Value,
            vec![true],
        ),
        (
            "MATCH (a) WITH [a, 1] AS xs, count(*) AS n RETURN [x IN xs | x.k]".to_owned(),
            Differs,
            vec![true, false],
        ),
        (
            "MATCH (a) WITH collect(a) AS xs RETURN [x IN xs | x.k]".to_owned(),
            Node,
            // Not all of one version.
            vec![true],
        ),
        (
            format!("{mixed} WITH count(r) AS n RETURN [x IN [n] | x.k]"),
            Value,
            vec![],
        ),
    ] {
        assert_eq!(kinds(&query), [kind], "{query}");
        let ast = crate::cypher::parse(&query).expect(&query);
        let mut plan = build_logical_plan(&ast).expect(&query);
        assert_eq!(kept(&mut plan.root), Some(of), "{query}");
    }
}

/// A change is told the names its rows bind nodes by when there are several,
/// of which two may bind one node: not a lone one, nor a number, a relationship
/// or a name bound to something else since.
#[test]
fn a_change_is_told_the_names_of_nodes() {
    for (query, expected) in [
        ("MATCH (a) SET a.k = 1", vec![]),
        ("MATCH (a) WITH a, id(a) AS i SET a.k = 1", vec![]),
        ("MATCH (a), (b) SET a.k = 1", vec!["a", "b"]),
        (
            "MATCH (a) WITH a, a AS b, id(a) AS i REMOVE a.k",
            vec!["a", "b"],
        ),
        ("MATCH (a)-[r:R]->(b) SET r.k = 1", vec!["a", "b"]),
        ("MATCH (a), (b) WITH a, 1 AS b SET a.k = 1", vec![]),
        ("MATCH (a) UNWIND [a, 1] AS b SET a.k = 1", vec!["a", "b"]),
        ("MATCH (a), (b) RETYPE NODE a TO T", vec!["a", "b"]),
        (
            "MATCH (a), (b) MERGE (a)-[r:R]->(b) ON CREATE SET a.k = 1",
            vec!["a", "b"],
        ),
    ] {
        let ast = crate::cypher::parse(query).expect(query);
        let mut plan = build_logical_plan(&ast).expect(query);
        let mut told = names_told(&mut plan.root).expect(query).several;
        told.sort_unstable();
        assert_eq!(told, expected, "{query}");
    }
}

/// A change is told which of its names bind a node only where the row says so:
/// a number and what a list of both gives, by a column no statement can name,
/// and never a name that binds a node in every row. Bug prevented: a number
/// was taken for a node by the column `x.__label__` a statement put beside it.
#[test]
fn a_change_is_told_the_names_a_row_tells_of() {
    for (query, expected) in [
        ("MATCH (a) SET a.k = 1", vec![]),
        ("MATCH (a) WITH a AS x DELETE x", vec![]),
        ("MATCH (a) WITH head([a]) AS x DELETE x", vec![]),
        ("MATCH (a) UNWIND [a] AS x SET x.k = 1", vec![]),
        ("MATCH (a) WITH id(a) AS x SET x.k = 1", vec!["x"]),
        ("MATCH (a) WITH id(a) AS x REMOVE x.k", vec!["x"]),
        ("MATCH (a) WITH id(a) AS x DELETE x", vec!["x"]),
        (
            "MATCH (a) WITH id(a) AS x, 'T' AS `x.__label__` DELETE x",
            vec!["x"],
        ),
        ("MATCH (a) UNWIND [a, id(a)] AS x DELETE x", vec!["x"]),
        ("MATCH (a) WITH id(a) AS x RETYPE NODE x TO T", vec!["x"]),
        // The node a clone makes is none its rows bind.
        ("MATCH (a) CLONE NODE a AS c SET c.k = 1", vec![]),
        ("MATCH (a) WITH id(a) AS x CLONE NODE x AS c", vec!["x"]),
        (
            "MATCH (a), (b) WITH a, id(b) AS x MERGE NODES (a, x) INTO a",
            vec!["x"],
        ),
        // One it does not change may bind the node it does.
        ("MATCH (a) UNWIND [a, 1] AS x SET a.k = 1", vec!["x"]),
    ] {
        let ast = crate::cypher::parse(query).expect(query);
        let mut plan = build_logical_plan(&ast).expect(query);
        let told = names_told(&mut plan.root).expect(query).told_by_row;
        let names: Vec<_> = told.iter().map(|told| told.name.as_str()).collect();
        assert_eq!(names, expected, "{query}");
        for told in &told {
            assert_eq!(told.kinds, kind_column(&told.name), "{query}");
        }
    }
}

/// What the last clause of the plan that changes nodes is told of its names.
fn names_told(op: &mut LogicalOp) -> Option<NodeNames> {
    if let LogicalOp::Update { nodes, .. }
    | LogicalOp::RemoveOp { nodes, .. }
    | LogicalOp::Delete { nodes, .. }
    | LogicalOp::RetypeNode { nodes, .. }
    | LogicalOp::CloneNode { nodes, .. }
    | LogicalOp::MergeNodes { nodes, .. }
    | LogicalOp::Merge { nodes, .. } = op
    {
        return Some(nodes.clone());
    }
    let mut found = None;
    op.for_each_input_mut(&mut |input| found = found.take().or_else(|| names_told(input)));
    found
}

/// A number and a map are values however much they look like an id and a
/// relationship, and so is what the plan cannot tell. Bug prevented: the
/// store was asked for the node of any number in a list.
#[test]
fn values_are_never_taken_for_nodes() {
    for query in [
        "RETURN [x IN [1, 2] | x.k]",
        "MATCH (a) RETURN [x IN [id(a)] | x.k]",
        "MATCH (a)-[:R]->(b) RETURN [x IN [{type: 'R', source: id(a), target: id(b)}] | x.k]",
        "MATCH (a)-[r:R]->(b) RETURN [x IN [r] | x.k]",
        "MATCH (a) RETURN [x IN a.list | x.k]",
        "MATCH (a) RETURN [x IN $given | x.k]",
        // The later binding of a name is the one read.
        "MATCH (a) WITH 7 AS a RETURN [x IN [a] | x.k]",
        "MATCH (a) UNWIND [7] AS b WITH b AS a RETURN [x IN [a] | x.k]",
    ] {
        assert_eq!(kinds(query), [ElementKind::Value], "{query}");
    }
}

/// What a comprehension binds hides the outer name inside it alone, and what
/// it makes is told by its body.
#[test]
fn a_bound_name_is_told_inside_its_body() {
    use ElementKind::{Node, Value};
    let path = "MATCH p = (a)-[:R*]->(b) RETURN";
    for (query, expected) in [
        ("[x IN [x IN nodes(p) | x.k] | x.k]", [Value, Node]),
        ("[x IN [x IN nodes(p)] | x.k]", [Node, Node]),
        ("[a IN [1] | [x IN [a] | x.k]]", [Value, Value]),
        ("[a IN [1] | a.k] + [x IN [a] | x.k]", [Value, Node]),
        ("[x IN nodes(p) | [y IN [x] | y.k]]", [Node, Node]),
        (
            "[x IN reduce(t = [], n IN nodes(p) | t + n) | x.k]",
            [Node, Node],
        ),
        (
            "[x IN COLLECT { MATCH (c:C) RETURN c } | [y IN [x] | y.k]]",
            [Node, Node],
        ),
    ] {
        assert_eq!(kinds(&format!("{path} {query}")), expected, "{query}");
    }
}

/// A subquery is given the parts of an element it asks for and no others:
/// each costs a read of the store.
#[test]
fn a_subquery_asks_for_the_parts_it_names() {
    let path = "MATCH p = (a)-[:R*]->(b) RETURN";
    for (body, asked) in [
        (
            "[x IN nodes(p) | COUNT { MATCH (c:C) WHERE c.k = x.k }]",
            true,
        ),
        (
            "[x IN nodes(p) WHERE EXISTS { MATCH (c:C) WHERE 'A' IN labels(x) }]",
            true,
        ),
        ("[x IN nodes(p) | 1 + COUNT { MATCH (c:C {k: x.k}) }]", true),
        ("[x IN nodes(p) | x.k + COUNT { MATCH (c:C) }]", false),
        ("[x IN nodes(p) | COUNT { MATCH (x)-[:R]->(c) }]", false),
        (
            "[x IN nodes(p) | COUNT { MATCH (c:C) WHERE c.k = a.k }]",
            false,
        ),
        (
            "[x IN [1, 2] | COUNT { MATCH (c:C) WHERE c.k = x.k }]",
            false,
        ),
    ] {
        let told = told(&format!("{path} {body}"));
        assert_eq!(told.len(), 1, "{body}");
        assert_eq!(told[0].asked_in_rows, asked, "{body}");
    }
}

/// A map naming the one before it twice stays small in what is told of it: what
/// is in the inner one is left to its evaluation.
#[test]
fn maps_told_of_do_not_grow() {
    let again = "WITH {a: m, b: [m]} AS m ".repeat(64);
    let query = format!("MATCH (n) WITH {{a: [n]}} AS m {again} RETURN [x IN m.a | x.k]");
    assert_eq!(kinds(&query), [ElementKind::Differs]);
}
