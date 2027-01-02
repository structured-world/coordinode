//! A condition on a match, judged on candidates.

use std::collections::{BTreeMap, HashSet};

use coordinode_core::graph::node::{NodeId, NodeRecord};
use coordinode_core::schema::label_id::LabelId;
use coordinode_core::schema::labels::LabelView;

use super::super::{AskedHop, AskedNode};
use super::*;
use crate::plan::Direction;

const MEBIBYTE: u64 = 1 << 20;

fn label() -> LabelId {
    LabelId::new(1).expect("a label id")
}

fn node(variable: &str) -> AskedNode<'_> {
    AskedNode {
        variable,
        labels: &[],
        filters: Vec::new(),
        index: None,
    }
}

/// `(start)-[]->(end)`.
fn hop<'p>(start: &'p str, end: &'p str) -> Asked<'p> {
    Asked {
        start: node(start),
        hops: vec![AskedHop {
            variable: None,
            types: &[],
            direction: Direction::Outgoing,
            length: 1..=1,
            filters: Vec::new(),
            end: node(end),
        }],
        ends_alone: false,
    }
}

fn read(variable: &str, key: &str) -> Expr {
    Expr::Property {
        base: Box::new(Expr::Variable(variable.into())),
        key: key.into(),
    }
}

fn sum(left: Expr, right: Expr) -> Expr {
    Expr::Binary {
        left: Box::new(left),
        op: crate::plan::expr::BinOp::Add,
        right: Box::new(right),
    }
}

/// The condition `{n: expr}` on the end of `asked`, for the row `outer`, with
/// `budget` paying for its copies.
fn on_end(
    asked: &Asked<'_>,
    expr: &Expr,
    outer: &Row,
    budget: &QueryBudget,
) -> Result<SoughtCondition, ExecutionError> {
    let bound = HashSet::new();
    let values = Values {
        row: outer,
        bound: &bound,
        joined: false,
    };
    let mut paid = budget.empty_charge();
    condition(
        asked,
        SoughtPart::Node(1),
        ("n", expr),
        values,
        0,
        &mut paid,
    )
}

fn record(properties: &[(&str, Value)]) -> NodeRecord {
    let mut record = NodeRecord::with_labels(vec![label()]);
    for (name, value) in properties {
        record.set_extra(*name, value.clone());
    }
    record
}

/// Whether `condition` holds of the nodes `records`, in the order of its
/// parts.
fn holds(
    condition: &SoughtCondition,
    records: &[&NodeRecord],
    budget: Option<&QueryBudget>,
) -> Result<bool, BudgetStop> {
    let mut labels = LabelView::default();
    labels.learn_id("L", Some(label()));
    labels.learn_name(label(), "L".into());
    let compiled =
        labels
            .implied_mut()
            .compile(label(), |_| Ok::<_, ()>(Default::default()), |_| Ok(()));
    compiled.expect("facts").expect("no cycle");
    let elements: Vec<_> = records
        .iter()
        .zip(1..)
        .map(|(record, id)| {
            Some(SoughtElement::Node {
                id: NodeId::from_raw(id),
                record,
                definition: None,
            })
        })
        .collect();
    condition.holds(&SoughtCandidate {
        elements: &elements,
        fields: &FieldInterner::new(),
        labels: &labels,
        budget,
    })
}

fn large() -> Value {
    let entries = (0..1024).map(|n| (format!("k{n}"), Value::String("x".repeat(1024))));
    Value::Map(entries.collect::<BTreeMap<_, _>>())
}

/// The match's own values win over the row's, whichever way its variable is
/// spelled, and the row is there unchanged for the next match judged.
#[test]
fn each_match_is_judged_by_its_own_values_and_the_row() {
    let budget = QueryBudget::new(MEBIBYTE);
    let outer = Row::from([
        ("k".to_owned(), Value::Int(10)),
        ("a.x".to_owned(), Value::Int(20)),
    ]);
    for start in ["a", "a.b", "a.b.c"] {
        let asked = hop(start, "end");
        let expr = sum(read(start, "n"), Expr::Variable("k".into()));
        let condition = on_end(&asked, &expr, &outer, &budget).expect("within the budget");
        assert_eq!(condition.reads, [SoughtPart::Node(0)], "{start}");
        let one = record(&[("n", Value::Int(1)), ("x", Value::Int(0))]);
        for (n, expected) in [(11, true), (1, false), (11, true)] {
            let end = record(&[("n", Value::Int(n))]);
            let judged = holds(&condition, &[&end, &one], Some(&budget));
            assert_eq!(judged, Ok(expected), "{start}, {n}");
        }
        let without = record(&[]);
        let end = record(&[("n", Value::Int(11))]);
        assert_eq!(holds(&condition, &[&end, &without], None), Ok(false));
    }
    // The row's own variable that begins as one of the match does.
    let asked = hop("a", "end");
    let expr = sum(Expr::Variable("a.x".into()), read("a", "n"));
    let condition = on_end(&asked, &expr, &outer, &budget).expect("within the budget");
    let one = record(&[("n", Value::Int(1))]);
    let end = record(&[("n", Value::Int(21))]);
    for _ in 0..2 {
        assert_eq!(holds(&condition, &[&end, &one], Some(&budget)), Ok(true));
    }
}

/// A match the filter cannot be evaluated on is told of: the statement run
/// again meets the failure itself.
#[test]
fn a_match_the_filter_fails_on_is_told_of() {
    let budget = QueryBudget::new(MEBIBYTE);
    let asked = hop("a", "end");
    let expr = sum(read("a", "n"), Expr::Literal(Value::Int(1)));
    let condition = on_end(&asked, &expr, &Row::new(), &budget).expect("within the budget");
    let most = record(&[("n", Value::Int(i64::MAX))]);
    let end = record(&[("n", Value::Int(1))]);
    assert_eq!(holds(&condition, &[&end, &most], None), Ok(true));
}

/// A large value of the row or of the match is paid for before it is copied
/// and given back after: a budget it does not fit refuses it.
#[test]
fn a_large_value_is_paid_for_before_it_is_copied() {
    let asked = hop("a", "end");
    let outer = Row::from([("m".to_owned(), large())]);
    let ours = Expr::Variable("m".into());
    let small = QueryBudget::new(MEBIBYTE / 2);
    assert!(matches!(
        on_end(&asked, &ours, &outer, &small),
        Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
    ));
    assert_eq!(small.memory_used(), 0, "given back");

    let expr = read("a", "m");
    let condition = on_end(&asked, &expr, &Row::new(), &small).expect("no value is copied");
    let one = record(&[("m", large())]);
    let end = record(&[("n", large())]);
    assert!(matches!(
        holds(&condition, &[&end, &one], Some(&small)),
        Err(BudgetStop::Memory { .. })
    ));
    assert_eq!(small.memory_used(), 0, "given back");

    let enough = QueryBudget::new(16 * MEBIBYTE);
    let other = record(&[("m", Value::Int(1))]);
    for (start, expected) in [(&one, true), (&other, false), (&one, true)] {
        let judged = holds(&condition, &[&end, start], Some(&enough));
        assert_eq!(judged, Ok(expected));
        assert_eq!(enough.memory_used(), 0, "given back");
    }
    // What the filter does not read is not copied.
    let beside = record(&[("m", Value::Int(1)), ("other", large())]);
    let end = record(&[("n", Value::Int(1))]);
    assert_eq!(holds(&condition, &[&end, &beside], Some(&small)), Ok(true));
}
