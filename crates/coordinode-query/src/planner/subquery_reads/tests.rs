use super::*;
use crate::planner::logical::LogicalPlan;

/// The plan of `MATCH (x:X) WHERE <condition> RETURN 1`.
fn plan_where(condition: &str) -> LogicalPlan {
    let query = format!("MATCH (x:X) WHERE {condition} RETURN 1");
    let ast = crate::cypher::parse(&query).expect("parses");
    crate::planner::build_logical_plan(&ast).expect("plans")
}

/// What the subqueries of the condition read, sorted, each once.
fn in_subqueries(condition: &str) -> Vec<String> {
    let plan = plan_where(condition);
    let mut names: Vec<_> = names_in_subqueries(&plan.root)
        .into_iter()
        .map(str::to_owned)
        .collect();
    names.sort_unstable();
    names.dedup();
    names
}

/// A name outside every subquery is left to the walk of the expression
/// itself.
#[test]
fn a_name_outside_a_subquery_is_not_one_of_its() {
    assert!(in_subqueries("x.i = s.i AND s.k IN [1, 2]").is_empty());
}

/// Each form of a subquery reads by its pattern, by the properties in it, by
/// its WHERE and by what it collects.
#[test]
fn every_part_of_a_subquery_reads() {
    for (condition, read) in [
        ("COUNT { MATCH (s)-[r:R]->(:Y) } = 1", &["r", "s"][..]),
        ("EXISTS { MATCH (y:Y {i: s.i}) }", &["s", "y"]),
        ("EXISTS { MATCH (y:Y) WHERE y.i > t.i }", &["t", "y"]),
        (
            "COLLECT { MATCH (y:Y) RETURN y.i + t.i } = [1]",
            &["t", "y"],
        ),
        ("[(s)-->(y:Y) | t.i] = [1]", &["s", "t", "y"]),
    ] {
        assert_eq!(in_subqueries(condition), read, "{condition}");
    }
}

/// A search of a subquery reads the node asked about, whether it filters the
/// rows or answers an expression. The column of an answer, a name no statement
/// can write, may be told along with it.
#[test]
fn a_text_search_reads_its_node() {
    for condition in [
        "text_match(s.t, 'a')",
        "text_match(s.t, 'a') AND y.i = 1",
        "NOT text_match(s.t, 'a')",
    ] {
        let mut read = in_subqueries(&format!("EXISTS {{ MATCH (y:Y) WHERE {condition} }}"));
        read.retain(|name| !name.starts_with("``"));
        assert_eq!(read, ["s", "y"], "{condition}");
    }
}

/// A subquery in a subquery reads for both.
#[test]
fn a_nested_subquery_reads_too() {
    let nested = "EXISTS { MATCH (y:Y) WHERE COUNT { MATCH (y)-->(s) } > 0 }";
    assert_eq!(in_subqueries(nested), ["s", "y"]);
}

/// What a list expression binds is its element inside a subquery of it, and
/// the row's variable in the list it goes over.
#[test]
fn an_element_is_not_a_variable_of_the_row() {
    let of_element = "any(s IN [1] WHERE EXISTS { MATCH (y:Y) WHERE y.i = s })";
    assert_eq!(in_subqueries(of_element), ["y"]);
    let of_list = "any(s IN [COUNT { MATCH (s)-->() }] WHERE s > 0)";
    assert_eq!(in_subqueries(of_list), ["s"]);
    let folded = "reduce(a = 0, s IN [1] | a + COUNT { MATCH (y:Y {i: s + a}) }) = 1";
    assert_eq!(in_subqueries(folded), ["y"]);
}

/// [`names_read`] takes what the expression reads itself as well.
#[test]
fn an_expression_reads_inside_its_subqueries_and_outside() {
    let plan = plan_where("t.k = COUNT { MATCH (s)-->() }");
    let mut op = &plan.root;
    let predicate = loop {
        match op {
            LogicalOp::Filter { predicate, .. } => break predicate,
            other => op = op_children(other).first().expect("a filter"),
        }
    };
    let mut names = names_read(predicate);
    names.sort_unstable();
    assert_eq!(names, ["s", "t"]);
    assert!(holds_subquery(predicate));
    assert!(!holds_subquery(&Expr::Variable("s".into())));
}

/// A property of a variable reads it; a longer name does not.
#[test]
fn a_dotted_name_reads_its_variable() {
    assert!(reads_variable("s", "s"));
    assert!(reads_variable("s.i", "s"));
    assert!(!reads_variable("step", "s"));
}
