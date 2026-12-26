use std::cell::RefCell;

use super::*;
use crate::schema::definition::{LabelCandidate, LabelSchema};

fn of(name: &str, implies: &[&str]) -> LabelSchema {
    let mut schema = LabelSchema::new_node_id(name);
    schema.set_implies(implies.iter().map(ToString::to_string).collect());
    schema
}

/// `name` implying `implies`, and `next` once `operation` is done.
fn becoming(name: &str, implies: &[&str], operation: u64, next: &[&str]) -> LabelSchema {
    let mut schema = of(name, implies);
    schema.set_candidate(LabelCandidate {
        properties: schema.properties.clone(),
        mode: schema.mode,
        implies: Some(next.iter().map(ToString::to_string).collect()),
        operation: GenerationId::from_raw(operation),
    });
    schema
}

/// The cycle `asked` are on among `schemas` within `budget`, and the labels
/// read to tell, sorted.
fn cycle_of(
    asked: &[&str],
    schemas: &[LabelSchema],
    budget: &QueryBudget,
) -> (
    Result<Option<LabelDeclarationError>, BudgetStop>,
    Vec<String>,
) {
    let read = RefCell::new(Vec::new());
    let found = implication_cycle(asked.iter().copied(), budget, |name| {
        read.borrow_mut().push(name.to_string());
        // As a store holds them.
        let stored = schemas.iter().find(|schema| schema.name == name);
        Ok(stored.map(|schema| {
            LabelSchema::implication_outcomes_from_msgpack(&schema.to_msgpack().unwrap()).unwrap()
        }))
    });
    let mut read = read.into_inner();
    read.sort_unstable();
    (found, read)
}

fn cycle(schemas: &[LabelSchema]) -> Option<LabelDeclarationError> {
    cycle_of(&["A"], schemas, &QueryBudget::new(u64::MAX))
        .0
        .unwrap()
}

fn through(path: &[&str]) -> Option<LabelDeclarationError> {
    Some(LabelDeclarationError::ImpliesItself {
        label: "A".into(),
        path: path.iter().map(ToString::to_string).collect(),
    })
}

/// A label implies itself where some outcome of the candidates on the way
/// closes the way back, however long. Each label is read once however many
/// are asked of, and none they do not reach.
#[test]
fn a_cycle_is_one_some_outcome_closes() {
    // Two ways to one label, and a cycle the label is not on.
    let apart = [
        of("A", &["B", "C"]),
        of("B", &["D"]),
        of("C", &["D"]),
        of("D", &["E"]),
        of("E", &["D"]),
        of("Unrelated", &["A"]),
    ];
    let reached = ["A", "B", "C", "D", "E"].map(String::from).to_vec();
    let budget = QueryBudget::new(u64::MAX);
    assert_eq!(
        cycle_of(&["A", "B"], &apart, &budget),
        (Ok(None), reached.clone())
    );
    let on_it = LabelDeclarationError::ImpliesItself {
        label: "E".into(),
        path: vec!["D".into()],
    };
    assert_eq!(
        cycle_of(&["A", "E"], &apart, &budget),
        (Ok(Some(on_it)), reached)
    );
    assert_eq!(budget.memory_used(), 0, "all of it is given back");
    assert_eq!(cycle(&[]), None, "no definition");

    assert_eq!(cycle(&[of("A", &["A"])]), through(&[]));
    let long = [of("A", &["B"]), of("B", &["C"]), of("C", &["A"])];
    assert_eq!(cycle(&long), through(&["B", "C"]));
    // Closed only once a candidate is in force, or only until it is.
    let starting = [becoming("A", &[], 1, &["B"]), of("B", &["A"])];
    assert_eq!(cycle(&starting), through(&["B"]));
    let ending = [becoming("A", &["B"], 1, &[]), of("B", &["A"])];
    assert_eq!(cycle(&ending), through(&["B"]));
}

/// What one operation ends is never beside what it starts: an implication it
/// turns round closes no cycle, one two operations turn round does. A way
/// that does not rest on the operation closes it all the same.
#[test]
fn an_operation_never_closes_a_cycle_with_what_it_ends() {
    let turned = |second| {
        [
            becoming("A", &["B"], 1, &[]),
            becoming("B", &[], second, &["A"]),
        ]
    };
    assert_eq!(cycle(&turned(1)), None);
    assert_eq!(cycle(&turned(2)), through(&["B"]));
    // The same with the label itself unchanged, then with a second way.
    let beside = |second, implied: &[&str]| {
        [
            of("A", implied),
            becoming("B", &["C"], 1, &[]),
            becoming("C", &[], second, &["A"]),
            of("D", &["C"]),
        ]
    };
    assert_eq!(cycle(&beside(1, &["B"])), None);
    assert_eq!(cycle(&beside(2, &["B"])), through(&["B", "C"]));
    assert_eq!(cycle(&beside(1, &["B", "D"])), through(&["D", "C"]));
}

/// `count` forks one after another from `prefix`0, the way at each settled by
/// an operation of its own, numbered from 1, and joining before the next; the
/// last leads to `then`.
fn forks(prefix: &str, count: u64, then: &str) -> Vec<LabelSchema> {
    (0..count)
        .flat_map(|n| {
            let [at, left, right] = ["", "L", "R"].map(|side| format!("{prefix}{n}{side}"));
            let next = if n + 1 == count {
                then.to_string()
            } else {
                format!("{prefix}{}", n + 1)
            };
            [
                becoming(&at, &[&left], n + 1, &[&right]),
                of(&left, &[&next]),
                of(&right, &[&next]),
            ]
        })
        .collect()
}

/// Independent candidates along the way multiply its outcomes, not the
/// search: twenty of them are gone through in the memory of the labels they
/// reach, whether no way leads back or only one an operation contradicts.
/// Bug prevented: each combination of outcomes was held apart, a million at
/// one label for sixty names.
#[test]
fn independent_candidates_do_not_multiply_the_search() {
    let budget = QueryBudget::new(256 * 1024);
    let mut open = forks("X", 20, "End");
    open.push(of("A", &["X0"]));
    let (found, read) = cycle_of(&["A"], &open, &budget);
    assert_eq!(found, Ok(None));
    assert_eq!(read.len(), 62);

    // Back to the first label only once the operation that ends the way to
    // the forks is done.
    let mut contradicted = forks("X", 20, "End");
    contradicted.push(becoming("A", &["X0"], 99, &[]));
    contradicted.push(becoming("End", &[], 99, &["A"]));
    assert_eq!(cycle_of(&["A"], &contradicted, &budget).0, Ok(None));

    let mut closed = forks("X", 20, "A");
    closed.push(of("A", &["X0"]));
    let found = cycle_of(&["A"], &closed, &budget).0.unwrap();
    let Some(LabelDeclarationError::ImpliesItself { label, path }) = found else {
        unreachable!("the forks lead back: {found:?}");
    };
    assert_eq!((label.as_str(), path.len()), ("A", 40));
}

/// Operations each changing labels at both ends of the way have to be told
/// apart: the answer is exact, and where their combinations outgrow the
/// memory given, the search ends with that refusal, never with an answer.
#[test]
fn combinations_that_must_be_told_apart_are_paid_for() {
    let twice = |count| {
        let mut schemas = forks("X", count, "Y0");
        schemas.extend(forks("Y", count, "End"));
        schemas.push(becoming("A", &["X0"], 99, &[]));
        schemas.push(becoming("End", &[], 99, &["A"]));
        schemas
    };
    let budget = QueryBudget::new(256 * 1024);
    assert_eq!(cycle_of(&["A"], &twice(3), &budget).0, Ok(None));
    let refused = cycle_of(&["A"], &twice(20), &budget).0;
    assert!(
        matches!(refused, Err(BudgetStop::Memory { .. })),
        "{refused:?}"
    );
    assert!(budget.memory_peak() <= 256 * 1024);
    assert_eq!(budget.memory_used(), 0);
}
