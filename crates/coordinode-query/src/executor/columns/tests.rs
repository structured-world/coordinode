use super::*;
use crate::cypher::parser::parse;
use crate::planner::build_logical_plan;

fn columns(query: &str) -> Option<NodeColumns> {
    let query = parse(query).unwrap_or_else(|e| panic!("parse failed: {e}"));
    let plan = build_logical_plan(&query).unwrap_or_else(|e| panic!("plan failed: {e}"));
    NodeColumns::for_plan(&plan.root)
}

fn wanted(columns: &NodeColumns, var: &str) -> Option<Vec<String>> {
    columns.of(var).map(|set| {
        let mut names: Vec<String> = set.to_vec();
        names.sort();
        names
    })
}

/// A read of some properties keeps exactly those, the pattern's filters
/// included.
#[test]
fn a_scan_keeps_the_properties_the_statement_reads() {
    let c = columns("MATCH (n:R {layer: 'x'}) WHERE n.vtype = 1 RETURN n.key AS k").unwrap();
    assert_eq!(wanted(&c, "n").unwrap(), ["key", "layer", "vtype"]);
}

/// A node passed on under its own name keeps only what the later clauses
/// read; one renamed, returned whole or read whole keeps everything.
#[test]
fn a_node_used_whole_keeps_every_property() {
    let c = columns("MATCH (a:R) WITH a WHERE a.p = 1 RETURN a.q AS q").unwrap();
    assert_eq!(wanted(&c, "a").unwrap(), ["p", "q"]);
    for query in [
        "MATCH (a:R) RETURN a",
        "MATCH (a:R) WITH a AS b RETURN b.q AS q",
        "MATCH (a:R) RETURN properties(a) AS p",
        "MATCH (a:R) RETURN a {.q} AS m",
        "MATCH (a:R) RETURN a.q AS q, count(a) AS n",
    ] {
        let c = columns(query).unwrap();
        assert_eq!(wanted(&c, "a"), None, "{query}");
    }
}

/// The dot in a name changes nothing of what a statement keeps: without a
/// RETURN only what it reads, with `RETURN *` everything.
#[test]
fn a_dotted_name_is_cut_as_any_other() {
    for (query, kept) in [
        ("MATCH ($:R) WHERE $.p = 1", Some(vec!["p".to_owned()])),
        ("MATCH ($:R) RETURN $", None),
    ] {
        for (written, planned) in [("n", "n"), ("`n.m`", "@n`m")] {
            let query = query.replace('$', written);
            assert_eq!(wanted(&columns(&query).unwrap(), planned), kept, "{query}");
        }
    }
    for written in ["n", "`n.m`"] {
        let query = format!("MATCH ({written}:R) RETURN *");
        assert!(columns(&query).is_none(), "{query}");
    }
}

/// id() and labels() read columns every row keeps, so they leave the cut.
#[test]
fn id_and_labels_leave_the_cut() {
    let c = columns("MATCH (a:R) RETURN id(a) AS i, labels(a) AS l, a.q AS q").unwrap();
    assert_eq!(wanted(&c, "a").unwrap(), ["q"]);
}

/// A statement holding an operator the analysis does not cover keeps every
/// property of every node.
#[test]
fn an_uncovered_operator_keeps_everything() {
    for query in [
        "MATCH (a:R)-[:T]->(b:R) RETURN a.q AS q",
        "MATCH (a:R) SET a.q = 1",
        "MATCH (a:R) RETURN *",
    ] {
        assert_eq!(columns(query), None, "{query}");
    }
}

/// A SET below a property reads that property of the row, what its value reads
/// and what the statement reads around it, and is told to change nodes; a
/// reading statement is not.
/// Bug prevented: a change of one small field decoded and paid for every other
/// property of the node, whatever its size.
#[test]
fn a_change_below_a_property_keeps_what_the_statement_reads() {
    for (query, kept) in [
        ("MATCH (a:R) SET a.meta.seen = 1", vec!["meta"]),
        (
            "MATCH (a:R {p: 1}) WHERE a.q = 2 SET a.meta.seen = a.r + 1, a.meta.x.y = a.s",
            vec!["meta", "p", "q", "r", "s"],
        ),
        (
            "MATCH (a:R) SET a.meta.seen = 1 RETURN a.t AS t, id(a) AS i",
            vec!["meta", "t"],
        ),
        (
            "MATCH (a:R) SET a.meta.seen = 1 WITH a WHERE a.u = 1 RETURN a.t AS t",
            vec!["meta", "t", "u"],
        ),
    ] {
        let c = columns(query).unwrap_or_else(|| panic!("{query}: not covered"));
        assert_eq!(wanted(&c, "a").unwrap(), kept, "{query}");
        assert!(c.changes_nodes(), "{query}");
    }
    assert!(
        !columns("MATCH (a:R) RETURN a.q AS q")
            .unwrap()
            .changes_nodes()
    );
}

/// A node a statement with such a SET reads whole keeps every property, and
/// so does each of one with a SET of any other form beside it.
#[test]
fn a_change_below_a_property_does_not_cut_a_node_read_whole() {
    for query in [
        "MATCH (a:R) SET a.meta.seen = 1 RETURN a",
        "MATCH (a:R) SET a.meta.seen = size(keys(a))",
        "MATCH (a:R) SET a.meta.seen = 1 WITH a AS b RETURN b.q AS q",
    ] {
        let c = columns(query).unwrap_or_else(|| panic!("{query}: not covered"));
        assert_eq!(wanted(&c, "a"), None, "{query}");
    }
    for query in [
        "MATCH (a:R) SET a.meta.seen = 1, a.q = 1",
        "MATCH (a:R) SET a.meta.seen = 1, a:S",
        "MATCH (a:R) SET a += {q: 1}",
        "MATCH (a:R) SET a.meta.seen = 1 REMOVE a.q",
    ] {
        assert_eq!(columns(query), None, "{query}");
    }
}

/// The join of the correlated search reads each side's own properties.
#[test]
fn both_sides_of_a_join_keep_what_they_read() {
    let c = columns(
        "MATCH (s:R {layer: 'intent'}) WHERE s.vtype = 1 \
         MATCH (a:R) WHERE a.key = s.parent \
         WITH a, s WHERE a.adoption = 1 \
         RETURN DISTINCT a.key AS key ORDER BY key LIMIT 25",
    )
    .unwrap();
    assert_eq!(wanted(&c, "s").unwrap(), ["layer", "parent", "vtype"]);
    assert_eq!(wanted(&c, "a").unwrap(), ["adoption", "key"]);
}
