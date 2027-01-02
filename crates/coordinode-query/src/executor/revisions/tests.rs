use coordinode_core::budget::{BudgetStop, QueryBudget};

use super::*;

const TOP_BIT: u64 = 0x8000_0000_0000_0001;

/// A row binding the node `id` to `variable`, as a read of its record at
/// `revision` binds it.
fn node_row(variable: &str, id: i64, revision: Option<u64>) -> Row {
    let mut row = Row::from([
        (variable.to_owned(), Value::Int(id)),
        (
            format!("{variable}.__label__"),
            Value::String("Item".into()),
        ),
    ]);
    if let Some(revision) = revision {
        Revision(revision).put(&mut row, variable);
    }
    row
}

fn asked(row: &Row, variable: &str) -> Result<Value, EvalError> {
    version_of(Some(variable), row.get(variable), row)
}

fn version_of(
    variable: Option<&str>,
    argument: Option<&Value>,
    row: &Row,
) -> Result<Value, EvalError> {
    let budget = QueryBudget::new(1 << 20);
    record_version(variable, argument, row.into(), &budget).map(|made| made.as_value().clone())
}

/// The token is the timestamp's eight bytes, most significant first, for any
/// value of its bits: one past `i64::MAX` is not cut or reordered.
#[test]
fn a_token_is_every_bit_of_the_revision_most_significant_first() {
    for revision in [1, 0x0102_0304_0506_0708, TOP_BIT, u64::MAX] {
        let row = node_row("n", 7, Some(revision));
        let token = asked(&row, "n").expect("a committed revision");
        assert_eq!(token, Value::Binary(revision.to_be_bytes().to_vec()));
    }
}

/// A node read where no single committed write can be named gives no token
/// rather than one of zeros, which a save would take for a condition.
#[test]
fn a_node_without_a_proved_revision_is_refused() {
    let unknown = node_row("n", 7, Some(UNKNOWN_REVISION));
    assert!(matches!(
        asked(&unknown, "n"),
        Err(EvalError::RevisionUnavailable)
    ));
    // Created by the statement, so never read.
    let created = node_row("n", 7, None);
    assert!(matches!(
        asked(&created, "n"),
        Err(EvalError::RevisionUnavailable)
    ));
}

#[test]
fn a_null_node_has_a_null_version() {
    let row = Row::from([("n".to_owned(), Value::Null)]);
    assert_eq!(asked(&row, "n").expect("null"), Value::Null);
}

/// Only what a pattern bound as a node is one: neither its id, nor a map that
/// looks like it, nor a relationship, even next to a revision column of the
/// name.
#[test]
fn what_is_not_a_bound_node_is_refused() {
    let id_alone = Row::from([("n".to_owned(), Value::Int(7))]);
    assert!(matches!(
        asked(&id_alone, "n"),
        Err(EvalError::NotANode("recordVersion"))
    ));
    let mut bound = node_row("n", 7, Some(5));
    assert!(matches!(
        version_of(None, Some(&Value::Int(7)), &bound),
        Err(EvalError::NotANode("recordVersion"))
    ));
    let shaped = [("__label__".to_owned(), Value::String("Item".into()))];
    for value in [
        Value::Map(shaped.into_iter().collect()),
        Value::String("KNOWS".into()),
    ] {
        bound.insert("n".to_owned(), value);
        assert!(matches!(
            asked(&bound, "n"),
            Err(EvalError::NotANode("recordVersion"))
        ));
    }
    assert!(matches!(
        version_of(Some("n"), None, &bound),
        Err(EvalError::NotANode("recordVersion"))
    ));
}

/// A column a statement can name is never taken for a revision.
#[test]
fn a_name_of_the_statement_is_no_revision() {
    let mut row = node_row("n", 7, Some(5));
    for name in [".recordVersion:n", "`n", "n.recordVersion", "``n"] {
        row.insert(name.to_owned(), Value::Int(9));
    }
    assert_eq!(
        asked(&row, "n").expect("its own"),
        Value::Binary(5u64.to_be_bytes().to_vec())
    );
    let revisions: Vec<&String> = row.keys().filter(|name| is_column(name)).collect();
    assert_eq!(revisions, [&column("n")]);
}

/// What the rows `query` orders are asked for.
fn asked_by(query: &str) -> std::sync::Arc<AskedRevisions> {
    use crate::frontend::{CypherFrontend, QueryFrontend as _};
    let parsed = CypherFrontend::new().parse(query).expect("parse");
    parsed.asked_revisions.expect("asks")
}

/// A revision goes to the name its node is given; a name given to a value is
/// no node, though the columns of the node it was are still in the row.
#[test]
fn a_revision_goes_with_its_node_and_not_with_the_name() {
    let budget = QueryBudget::new(1 << 20);
    let mut charge = budget.empty_charge();
    let row = node_row("a", 7, Some(5));
    let mut out = Row::new();
    pass_on(&row, "a", &mut out, "b", &mut charge).expect("fits");
    assert_eq!(out, Row::from([(column("b"), Value::Int(5))]));
    pass_on(&row, "missing", &mut out, "c", &mut charge).expect("fits");
    assert_eq!(out.len(), 1);
    // The one column made, exactly.
    assert_eq!(charge.bytes(), super::super::row::row_columns_bytes(&out));

    let mut rebound = node_row("a", 7, Some(5));
    pass_on(&row, "a", &mut rebound, "b", &mut charge).expect("fits");
    bind_value(&mut rebound, "a", &mut charge).expect("fits");
    assert!(matches!(
        asked(&rebound, "a"),
        Err(EvalError::NotANode("recordVersion"))
    ));
    assert_eq!(rebound.get(&column("b")), Some(&Value::Int(5)));
}

/// Gives `out` what `revisions` carry of `row`, as a projection does.
fn carry(revisions: &ProjectedRevisions<'_>, row: &Row, out: &mut Row) {
    let budget = QueryBudget::new(1 << 20);
    let mut found = Vec::new();
    revisions.read(row, &mut found);
    revisions
        .give(&mut found, out, &mut budget.empty_charge())
        .expect("fits");
}

/// Over a copied `*`, each name a projection gives has the revision of its own
/// value: another node's, none for a value, the last one's when given twice.
#[test]
fn a_projection_gives_each_name_the_revision_of_its_value() {
    let asked_names =
        asked_by("MATCH (a), (b) RETURN a, b ORDER BY recordVersion(a), recordVersion(b)");
    let mut row = node_row("a", 7, Some(5));
    row.extend(node_row("b", 8, Some(6)));
    let carried = |given: &[(&'static str, Option<&'static str>)]| {
        let mut out = row.clone();
        let given = given.iter().copied().map(Some).chain([None]);
        let revisions = ProjectedRevisions::of(given, Some(&asked_names), Some(&asked_names));
        carry(&revisions, &row, &mut out);
        [
            out.get(&column("a")).cloned(),
            out.get(&column("b")).cloned(),
            out.get(&column("c")).cloned(),
        ]
    };
    let int = |revision| Some(Value::Int(revision));
    assert_eq!(
        carried(&[("a", Some("b")), ("b", Some("a"))]),
        [int(6), int(5), None]
    );
    assert_eq!(carried(&[("a", None)]), [Some(Value::Null), int(6), None]);
    assert_eq!(
        carried(&[("a", Some("a")), ("a", None)]),
        [Some(Value::Null), int(6), None]
    );
    assert_eq!(
        carried(&[("a", None), ("a", Some("a"))]),
        [int(5), int(6), None]
    );
    // A node without one leaves none behind, and an unasked name none at all.
    assert_eq!(
        carried(&[("a", Some("made")), ("c", Some("b"))]),
        [None, int(6), None]
    );
}

/// A copied `*` leaves behind the revisions only the part below asked for:
/// two parts of a union that read them differently still give equal rows.
#[test]
fn a_copied_row_brings_no_revision_nobody_asks_for() {
    let below = asked_by("MATCH (a), (b) RETURN a, b ORDER BY recordVersion(a), recordVersion(b)");
    let above = asked_by("MATCH (b) RETURN b ORDER BY recordVersion(b)");
    let mut row = node_row("a", 7, Some(5));
    row.extend(node_row("b", 8, Some(6)));
    let mut out = row.clone();
    let star = || [None].into_iter();
    let part = ProjectedRevisions::of(star(), Some(&below), Some(&above));
    carry(&part, &row, &mut out);
    assert_eq!(out.get(&column("a")), None);
    assert_eq!(out.get(&column("b")), Some(&Value::Int(6)));
    let last = ProjectedRevisions::of(star(), Some(&below), None);
    carry(&last, &row, &mut out);
    assert!(!out.keys().any(|name| is_column(name)), "{out:?}");
}

/// What a subquery binds under an outer node's name is not that node: a value
/// is none, a node without a revision has none to give, and one with its own
/// brings it.
#[test]
fn a_subquery_binding_the_name_again_hides_the_outer_revision() {
    let asked_names = asked_by("MATCH (n) RETURN n ORDER BY recordVersion(n)");
    let joined = |inner: Row| {
        let mut outer = node_row("n", 7, Some(5));
        let budget = QueryBudget::new(1 << 20);
        shadow(&mut outer, &inner, &asked_names, &mut budget.empty_charge()).expect("fits");
        outer.extend(inner);
        asked(&outer, "n")
    };
    let value = Row::from([("n".to_owned(), Value::Int(1))]);
    assert!(matches!(
        joined(value),
        Err(EvalError::NotANode("recordVersion"))
    ));
    assert!(matches!(
        joined(node_row("n", 9, None)),
        Err(EvalError::RevisionUnavailable)
    ));
    let token = |revision: u64| Value::Binary(revision.to_be_bytes().to_vec());
    assert_eq!(
        joined(node_row("n", 9, Some(6))).expect("its own"),
        token(6)
    );
    let unrelated = Row::from([("m".to_owned(), Value::Int(1))]);
    assert_eq!(joined(unrelated).expect("the outer node"), token(5));
}

/// What is told of the column before it is made is what the row then holds.
#[test]
fn a_revision_is_paid_for_exactly() {
    let mut row = node_row("n", 7, None);
    let before = super::super::row::row_columns_bytes(&row);
    let growth = Revision::to_add("n").growth_of(row.len());
    Revision(5).put(&mut row, "n");
    assert_eq!(super::super::row::row_columns_bytes(&row), before + growth);
}

/// A subquery's name hiding the outer node is paid for before the column is
/// made, and a refusal leaves the row without it.
#[test]
fn a_column_the_budget_refuses_is_not_made() {
    let budget = QueryBudget::new(8);
    let from = node_row("n", 7, Some(5));
    let mut out = Row::new();
    let refused = pass_on(&from, "n", &mut out, "n", &mut budget.empty_charge());
    assert!(matches!(refused, Err(BudgetStop::Memory { .. })));
    assert!(out.is_empty());
    assert_eq!(budget.memory_used(), 0);
}

/// Nobody asked: nothing is put in the row and nothing is charged for it.
#[test]
fn an_unasked_revision_leaves_no_trace() {
    let mut row = Row::new();
    assert_eq!(<()>::to_add("n").growth_of(row.len()), 0);
    ().put(&mut row, "n");
    assert!(row.is_empty());
}

#[test]
fn an_expression_reads_the_revisions_of_the_nodes_it_asks_about() {
    let call = |name: &str, variable: &str| Expr::Call {
        name: name.to_owned(),
        args: vec![Expr::Variable(variable.to_owned())],
        distinct: false,
    };
    let expr = Expr::List(vec![call("recordVersion", "a"), call("id", "b")]);
    let mut names = Vec::new();
    add_read_columns(&expr, &mut names);
    assert_eq!(names, [column("a")]);

    let listed = Expr::ListComprehension {
        var: "x".to_owned(),
        list: Box::new(Expr::List(vec![call("recordVersion", "a")])),
        filter: Some(Box::new(call("recordVersion", "b"))),
        map: Some(Box::new(call("recordVersion", "c"))),
        elements: Default::default(),
    };
    names.clear();
    add_read_columns(&listed, &mut names);
    assert_eq!(names, [column("a"), column("b"), column("c")]);
}
