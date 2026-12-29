use super::*;
use crate::frontend::{CypherFrontend, FrontendError, QueryFrontend as _};

/// The variables each part of `text` is asked the revisions of, in name order
/// and joined by commas: first the part at the top, then the one below each
/// projection and `UNWIND`, the one below each subquery call followed by the
/// one in it, and in each collecting subquery the one above its own
/// projection, as the plan holds them from its root down. A part asked for
/// nothing is "".
fn parts(text: &str) -> Vec<String> {
    fn told(asked: Option<&AskedRevisions>) -> String {
        let mut names: Vec<&str> = asked.into_iter().flat_map(|a| a.variables()).collect();
        names.sort_unstable();
        names.join(",")
    }
    fn of_op(op: &mut LogicalOp, out: &mut Vec<String>) {
        match op {
            LogicalOp::Project {
                asked_revisions, ..
            }
            | LogicalOp::Unwind {
                asked_revisions, ..
            } => out.push(told(asked_revisions.as_deref())),
            LogicalOp::CallSubquery {
                asked_revisions,
                body_revisions,
                ..
            } => {
                out.push(told(asked_revisions.as_deref()));
                out.push(told(body_revisions.as_deref()));
            }
            _ => {}
        }
        op.for_each_child_mut(&mut |child| match child {
            OpChild::Op(op) => of_op(op, out),
            OpChild::Expr(expr) => of_expr(expr, out),
        });
    }
    fn of_expr(expr: &mut Expr, out: &mut Vec<String>) {
        if let Expr::CollectSubplan {
            asked_revisions, ..
        }
        | Expr::PatternComprehension {
            asked_revisions, ..
        } = expr
        {
            out.push(told(asked_revisions.as_deref()));
        }
        expr.for_each_child_mut(&mut |child| match child {
            ExprChild::Expr(expr) => of_expr(expr, out),
            ExprChild::Plan(plan) => of_op(&mut plan.root, out),
        });
    }
    let mut parsed = CypherFrontend::new().parse(text).expect("parse");
    let mut out = vec![told(parsed.asked_revisions.as_deref())];
    of_op(&mut parsed.plan.root, &mut out);
    out
}

/// A statement that never calls the function asks for nothing, so its reads
/// are the ordinary ones.
#[test]
fn a_statement_without_the_function_asks_for_nothing() {
    let query = "MATCH (n:Item) WHERE id(n) = 1 RETURN n, labels(n)";
    assert_eq!(parts(query), ["", ""]);
}

/// Only the named node is asked for, whatever the call's spelling and
/// wherever it stands.
#[test]
fn only_the_named_node_is_asked_for() {
    let query = "MATCH (d:Definition)-[:DEFINES]->(n:Item) RETURN d.version, recordVersion(n)";
    assert_eq!(parts(query), ["", "n"]);
    assert_eq!(
        parts("MATCH (n:Item) RETURN RECORDVERSION(n) AS v"),
        ["", "n"]
    );
    let compared = "MATCH (n:Item) WHERE recordVersion(n) IS NOT NULL RETURN n.name";
    assert_eq!(parts(compared), ["", "n"]);
    let ordered = "MATCH (n:Item) RETURN n ORDER BY recordVersion(n)";
    assert_eq!(parts(ordered), ["n", "n"]);
}

/// A node read under one name and asked for under another is asked for under
/// the name it has in each part, through any number of renamings.
#[test]
fn a_renamed_node_is_asked_for_under_the_name_of_each_part() {
    let query = "MATCH (a:Item) WITH a AS b WITH b AS c RETURN recordVersion(c)";
    assert_eq!(parts(query), ["", "c", "b", "a"]);
    let swapped = "MATCH (a:Item), (b:Item) WITH a AS b, b AS a RETURN recordVersion(a)";
    assert_eq!(parts(swapped), ["", "a", "b"]);
}

/// `*` passes on every asked name but those the projection gives itself.
#[test]
fn a_copied_row_passes_on_what_is_asked() {
    let query = "MATCH (a:Item), (b:Item) WITH *, 1 AS c RETURN recordVersion(a)";
    assert_eq!(parts(query), ["", "a", "a"]);
    let named_again = "MATCH (a:Item) WITH *, a AS b RETURN recordVersion(b)";
    assert_eq!(parts(named_again), ["", "b", "a"]);
}

/// A name one part binds to something else asks nothing of the node another
/// part binds it to: not past a projection that drops it, nor in a subquery
/// that finds a node of its own.
#[test]
fn a_name_used_again_asks_nothing_of_another_node() {
    let dropped = "MATCH (a:Item)-[:NEXT*1..3]->(n) WITH count(DISTINCT n) AS k \
                   RETURN k, EXISTS { MATCH (n:Other) WHERE recordVersion(n) IS NOT NULL } AS found";
    // The answer, the count, and what the subquery reads.
    assert_eq!(parts(dropped), ["", "", "", "n"]);
    let value = "MATCH (n:Item) WITH n.rank AS n RETURN recordVersion(n)";
    assert_eq!(parts(value), ["", "n", ""]);
    let own = "MATCH (a:Item)-[:NEXT*1..3]->(n) \
               RETURN a, EXISTS { MATCH (n) WHERE recordVersion(n) IS NOT NULL } AS found";
    assert_eq!(parts(own), ["", "", "n"]);
}

/// A subquery asks for what it names: of the nodes it finds itself, and of
/// the outer row for those it does not. A node of the outer row its pattern
/// goes through is read by the subquery again, so the outer read is asked for
/// nothing.
#[test]
fn a_subquery_asks_for_its_own_nodes_and_the_outer_ones_it_reads() {
    let query = "MATCH (n:Item) RETURN COLLECT { MATCH (n)-[:HAS]->(m) RETURN recordVersion(m) }";
    // The answer, its input, the collected rows, and the subquery's input.
    assert_eq!(parts(query), ["", "", "m", "m"]);
    let correlated =
        "MATCH (n:Item) RETURN EXISTS { MATCH (m:Item) WHERE m.seen = recordVersion(n) }";
    assert_eq!(parts(correlated), ["", "n", "n"]);
    let mapped = "MATCH (n:Item) RETURN [(n)-[:HAS]->(m) | recordVersion(n)] AS v";
    // The same four parts.
    assert_eq!(parts(mapped), ["", "", "n", "n"]);
}

/// The body of a call asks the outer row only for what it is lent, and its
/// own columns for what is asked of them after it.
#[test]
fn a_called_subquery_asks_for_what_it_is_lent_and_what_it_returns() {
    let lent = "MATCH (n:Item) CALL { WITH n WITH n AS inner RETURN recordVersion(inner) AS v } \
                RETURN v";
    // The answer, its input, what the call reads, the body, and the body's
    // three projections.
    assert_eq!(parts(lent), ["", "n", "n", "", "inner", "n", "n"]);
    let returned = "MATCH (n:Item) CALL { MATCH (m:Item) RETURN m } RETURN recordVersion(m)";
    assert_eq!(parts(returned), ["", "m", "", "m", "m"]);
    let unrelated = "MATCH (a:Item)-[:NEXT*1..3]->(n) \
                     CALL { MATCH (n:Other) RETURN recordVersion(n) AS v } RETURN v, a";
    assert_eq!(parts(unrelated), ["", "", "", "", "n"]);
    let chained = "MATCH (n:Item) CALL { MATCH (m:Item) RETURN m } \
                   CALL { WITH m RETURN recordVersion(m) AS v } RETURN v";
    // The second call is lent what the first one returns, so the first and
    // its body are asked for it, but not what the first one reads.
    assert_eq!(parts(chained), ["", "m", "m", "", "", "m", "m", "m", "m"]);
}

/// A name `UNWIND` or a call gives to something else is not asked of the node
/// it named before, unless that node is read as well: by the list, by what
/// stands below, by the body, or by the answer for a row an optional call
/// found nothing for.
#[test]
fn a_hidden_node_is_asked_for_only_where_it_is_read() {
    for (query, expected) in [
        (
            "MATCH (n:Item) UNWIND [1] AS n RETURN recordVersion(n)",
            &["", "n", ""][..],
        ),
        (
            "MATCH (n:Item) UNWIND [1] AS x RETURN recordVersion(n)",
            &["", "n", "n"],
        ),
        (
            "MATCH (n:Item) UNWIND [recordVersion(n)] AS n RETURN n",
            &["", "n", "n"],
        ),
        (
            "MATCH (n:Item) WHERE recordVersion(n) IS NOT NULL UNWIND [1] AS n RETURN n",
            &["", "n", "n"],
        ),
        (
            "MATCH (n:Item) CALL { MATCH (n:Other) RETURN n LIMIT 1 } RETURN recordVersion(n)",
            &["", "n", "", "n", "n"],
        ),
        (
            "MATCH (n:Item) CALL { WITH n RETURN n } RETURN recordVersion(n)",
            &["", "n", "n", "n", "n", "n"],
        ),
        (
            "MATCH (n:Item) OPTIONAL CALL { MATCH (n:Other) RETURN n } RETURN recordVersion(n)",
            &["", "n", "n", "n", "n"],
        ),
    ] {
        assert_eq!(parts(query), expected, "{query}");
    }
}

/// A list variable is no node, whatever its name means outside: a call on it
/// asks for nothing, one on the outer name beside it still does.
#[test]
fn a_list_variable_asks_for_nothing() {
    for call in [
        "[n IN [1] WHERE recordVersion(n) IS NULL | recordVersion(n)]",
        "any(n IN [1] WHERE recordVersion(n) IS NULL)",
        "reduce(n = 1, x IN [1] | recordVersion(n))",
        "reduce(a = 1, n IN [1] | recordVersion(n))",
        "[x IN [1] | [n IN [x] | recordVersion(n)]]",
    ] {
        let query = format!("MATCH (n:Item) RETURN {call} AS v");
        assert_eq!(parts(&query), ["", ""], "{call}");
    }
    let outer = "MATCH (n:Item) RETURN [x IN [1] | recordVersion(n)] AS v";
    assert_eq!(parts(outer), ["", "n"]);
    let listed = "MATCH (n:Item) RETURN [n IN [recordVersion(n)] | n] AS v";
    assert_eq!(parts(listed), ["", "n"]);
}

/// A call takes one argument. Any other number is refused as the statement is
/// prepared, wherever the call stands and whatever a correct call beside it
/// asks for, so a query that finds nothing is refused as well.
#[test]
fn a_call_takes_one_argument() {
    for (got, query) in [
        (0, "MATCH (n:Item) RETURN recordVersion() AS v"),
        (2, "MATCH (n:Item) RETURN recordVersion(n, 1) AS v"),
        (
            2,
            "MATCH (n:Item) RETURN recordVersion(n) AS v, recordVersion(n, 1) AS bad",
        ),
        (
            2,
            "MATCH (n:Item) WHERE recordVersion(n, n) IS NULL RETURN n",
        ),
        (
            2,
            "MATCH (n:Item) WHERE EXISTS { MATCH (n)-[:HAS]->(m) WHERE recordVersion(m, 1) IS NULL } \
             RETURN n",
        ),
        (
            2,
            "MATCH (n:Item) RETURN [x IN [1] | recordVersion(x, n)] AS v",
        ),
        (0, "MATCH (n:Item) SET n.seen = recordVersion()"),
        (
            0,
            "MATCH (n:Item) RETURN recordVersion(recordVersion()) AS v",
        ),
    ] {
        let refused = CypherFrontend::new().parse(query);
        assert!(
            matches!(
                &refused,
                Err(FrontendError::Plan(PlanError::RecordVersionArity { got: counted })) if *counted == got
            ),
            "{query}: {refused:?}"
        );
    }
}

/// DISTINCT belongs to an aggregate's argument, which this call has none of;
/// over the rows of the answer it is what it always is.
#[test]
fn a_call_takes_no_distinct() {
    for query in [
        "MATCH (n:Item) RETURN recordVersion(DISTINCT n) AS v",
        "MATCH (n:Item) RETURN count(recordVersion(DISTINCT n)) AS v",
    ] {
        let refused = CypherFrontend::new().parse(query);
        assert!(
            matches!(
                &refused,
                Err(FrontendError::Plan(PlanError::RecordVersionDistinct))
            ),
            "{query}: {refused:?}"
        );
    }
    let rows = "MATCH (n:Item) RETURN DISTINCT recordVersion(n) AS v";
    assert_eq!(parts(rows), ["", "n"]);
}

/// The argument has to be a variable: nothing else names a node, and the
/// call itself refuses it.
#[test]
fn a_property_or_literal_asks_for_nothing() {
    assert_eq!(
        parts("MATCH (n:Item) RETURN recordVersion(n.name)"),
        ["", ""]
    );
    assert_eq!(parts("RETURN recordVersion(1)"), ["", ""]);
}
