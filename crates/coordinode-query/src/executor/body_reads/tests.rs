use coordinode_core::budget::QueryBudget;
use coordinode_core::graph::types::Value;

use super::*;
use crate::cypher::parse;
use crate::planner::{LogicalPlan, build_logical_plan};

/// The plan of `FOREACH (x IN list | body)`.
fn planned(body: &str) -> LogicalPlan {
    let query = format!("MATCH (p:Person), (q:Person) FOREACH (x IN p.tags | {body})");
    build_logical_plan(&parse(&query).expect(&query)).expect(&query)
}

/// Everything a row binding `p`, `q`, `tag`, `tags` and `_tags` holds.
const COLUMNS: [&str; 16] = [
    "__text_score__",
    "_tags",
    "`tag",
    "p",
    "p.__label__",
    "p.__note",
    "p.name",
    "p.name.first",
    "p.names",
    "p.tags",
    "q",
    "q.__label__",
    "q.name",
    "q.valid_from",
    "tag",
    "tags",
];

/// The body of a plan [`planned`] made.
fn body_of(plan: &LogicalPlan) -> &LogicalOp {
    let LogicalOp::Foreach { body, .. } = &plan.root else {
        panic!("not a FOREACH: {:?}", plan.root);
    };
    body
}

/// The columns of [`COLUMNS`] a row lent to `body` keeps, `x` being the
/// element.
fn kept(body: &str) -> Vec<String> {
    kept_beside("x", body)
}

/// The columns of [`COLUMNS`] a row lent to `body` keeps beside an element
/// bound to `hidden`.
fn kept_beside(hidden: &str, body: &str) -> Vec<String> {
    let plan = planned(body);
    let budget = QueryBudget::new(1 << 20);
    let mut paid = budget.empty_charge();
    let mut work = BatchedWork::new(&budget);
    let reads = BodyReads::of(body_of(&plan), &mut paid, &mut work).unwrap();
    let mut row: Row = COLUMNS
        .iter()
        .map(|column| ((*column).to_owned(), Value::Null))
        .collect();
    let whole = row.clone();
    let mut aside = reads
        .set_aside(hidden, &mut row, &mut paid, &mut work)
        .unwrap();
    let names = row.keys().cloned().collect();
    // Moved, none lost.
    row.append(&mut aside);
    assert_eq!(row, whole);
    names
}

/// A property read keeps the variable, its label and that property with what
/// lies inside: not one whose name begins alike, nor one that begins as an
/// engine's column does, nor the list walked.
#[test]
fn a_property_read_leaves_the_other_properties_out() {
    let read = ["p", "p.__label__", "p.name", "p.name.first"];
    assert_eq!(kept("CREATE (:Tag {n: p.name, x: x})"), read);
    assert_eq!(kept("CREATE (:Tag {n: p.name.first})"), read);
}

/// The ends of a relationship are read as the nodes they are.
#[test]
fn an_end_of_a_relationship_is_read_without_its_properties() {
    assert_eq!(
        kept("CREATE (p)-[:HAS]->(:Tag {n: x})"),
        ["p", "p.__label__"]
    );
}

/// A variable read by itself may have any of its columns looked at, and so
/// has one that is deleted.
#[test]
fn a_variable_read_whole_keeps_every_column_of_its_own() {
    let own = &COLUMNS[3..10];
    assert_eq!(kept("CREATE (:Tag {n: properties(p)})"), own);
    assert_eq!(kept("DELETE p"), own);
}

/// So has one that is changed. Another name may bind the same node, whose
/// change it then shows too: what tells that is kept of it, the node, its
/// label and the start of its version, and no property of it.
#[test]
fn a_changed_variable_keeps_what_tells_another_name_of_its_node() {
    let own = &COLUMNS[3..10];
    let kept_of = [own, &["q", "q.__label__", "q.valid_from"]].concat();
    assert_eq!(kept("SET p.last = x"), kept_of);
    assert_eq!(kept("REMOVE p.last"), kept_of);
}

/// A name another one begins with is not that one, and where a value came
/// from goes with the value.
#[test]
fn a_value_is_kept_with_its_origin_alone() {
    assert_eq!(kept("CREATE (:Tag {n: tag})"), ["`tag", "tag"]);
}

/// What a value's elements were found to be goes with the value as well, and
/// belongs to its name alone.
#[test]
fn a_value_is_kept_with_the_kinds_in_it() {
    let kinds = crate::executor::kinds::kind_column("tag");
    assert!(belongs_to(&kinds, "tag"));
    assert!(!belongs_to(&kinds, "ta") && !belongs_to(&kinds, "tags"));
    for (body, read) in [
        ("CREATE (:Tag {n: size(tag)})", true),
        ("CREATE (:Tag {n: tags})", false),
    ] {
        let plan = planned(body);
        let budget = QueryBudget::new(1 << 20);
        let mut paid = budget.empty_charge();
        let mut work = BatchedWork::new(&budget);
        let reads = BodyReads::of(body_of(&plan), &mut paid, &mut work).unwrap();
        assert_eq!(reads.covers(&kinds), read, "{body}");
    }
}

/// An underscore begins an ordinary name: such a column is kept only when it
/// is read. Bug prevented: a list named so was copied for every element.
#[test]
fn a_name_beginning_with_an_underscore_is_kept_only_when_read() {
    let none: [&str; 0] = [];
    assert_eq!(kept("CREATE (:Tag {n: x})"), none);
    assert_eq!(kept("CREATE (:Tag {n: size(_tags)})"), ["_tags"]);
}

/// A score is a column no variable names: read by the function that gives
/// it, in any case its name is written in.
#[test]
fn a_score_is_kept_for_the_function_that_reads_it() {
    assert_eq!(
        kept("CREATE (:Tag {n: TEXT_SCORE(x, 'a')})"),
        ["__text_score__"]
    );
    assert_eq!(score_columns("size"), [""; 0]);
}

/// What only the list or the body of an inner loop reads is read by the
/// outer one.
#[test]
fn an_inner_loop_reads_through_the_outer_one() {
    assert_eq!(
        kept("FOREACH (y IN tags | CREATE (:Tag {n: y, q: q.name}))"),
        ["q", "q.__label__", "q.name", "tags"]
    );
}

/// A subquery is given the whole row, so nothing is set aside from it.
#[test]
fn a_subquery_in_the_body_reads_everything() {
    assert_eq!(
        kept("CREATE (:Tag {n: COUNT { MATCH (z:Person) }})"),
        COLUMNS
    );
}

/// The list of what is read is paid for, and refused where there is no room.
#[test]
fn what_is_read_is_paid_for_before_it_is_listed() {
    let plan = planned("CREATE (:Tag {n: p.name})");
    let budget = QueryBudget::new(1);
    let mut paid = budget.empty_charge();
    let mut work = BatchedWork::new(&budget);
    assert!(matches!(
        BodyReads::of(body_of(&plan), &mut paid, &mut work),
        Err(BudgetStop::Memory { .. })
    ));
}

/// The element hides all the row has of its name, whatever the body reads:
/// the value, its properties, its label and where it came from. A name that
/// only begins alike is another's.
#[test]
fn what_the_element_hides_is_set_aside_with_all_it_has() {
    let none: [&str; 0] = [];
    assert_eq!(kept_beside("p", "CREATE (:Tag {n: p.name})"), none);
    assert_eq!(
        kept_beside("tag", "CREATE (:Tag {n: size(tags) + size(tag)})"),
        ["tags"]
    );
    let rest: Vec<_> = COLUMNS
        .into_iter()
        .filter(|column| *column != "p" && !column.starts_with("p."))
        .collect();
    assert_eq!(
        kept_beside("p", "CREATE (:Tag {n: COUNT { MATCH (z:Person) }})"),
        rest
    );
}

/// As many reads as properties a body gives, `count` of them, all different.
fn wide_body(count: usize) -> String {
    let read: Vec<_> = (0..count).map(|i| format!("n{i}: p.f{i}")).collect();
    format!("CREATE (:Tag {{{}}})", read.join(", "))
}

/// Each read is listed once, and a wide row keeps exactly what is read of it.
#[test]
fn a_wide_body_keeps_what_it_reads_of_a_wide_row() {
    let plan = planned(&wide_body(300));
    let budget = QueryBudget::new(1 << 20);
    let mut paid = budget.empty_charge();
    let mut work = BatchedWork::new(&budget);
    let reads = BodyReads::of(body_of(&plan), &mut paid, &mut work).unwrap();
    let mut row: Row = (0..600)
        .map(|i| (format!("p.f{i}"), Value::Int(i)))
        .collect();
    let read = paid.bytes();
    let aside = reads
        .set_aside("x", &mut row, &mut paid, &mut work)
        .unwrap();
    assert_eq!((row.len(), aside.len()), (300, 300));
    // The columns set aside move into nodes of their own.
    let nodes = coordinode_core::graph::types::map_nodes_bytes(300);
    assert_eq!(paid.bytes() - read, nodes);
    assert!((0..300).all(|i| row.contains_key(&format!("p.f{i}"))));
}

/// Reads added one expression after another are the same list, each once and
/// in order, and only the room it has is paid for. A subquery's plan is not
/// read beside: it is given another row.
#[test]
fn reads_are_added_to_one_list_paid_for_once() {
    let query = "MATCH (n:Item), (m:Item) SET n.a = n.y, n.b = m.z + n.x, n.c = n.y, \
                 n.d = n.x + COUNT { MATCH (n)-[:HAS]->(t) WHERE t.k = n.inner }";
    let plan = build_logical_plan(&parse(query).expect(query)).expect(query);
    let LogicalOp::Update { items, .. } = &plan.root else {
        panic!("not a SET: {:?}", plan.root);
    };
    let budget = QueryBudget::new(1 << 20);
    let mut paid = budget.empty_charge();
    let mut work = BatchedWork::new(&budget);
    let mut reads = BodyReads::none();
    for item in items {
        let value = item.value().expect("a value");
        reads = reads.with(value, &mut paid, &mut work).expect("added");
        let list = reads.reads.as_ref().expect("told");
        assert!(list.is_sorted_by(|a, b| a < b), "{list:?}");
        assert_eq!(
            paid.bytes(),
            (list.capacity() * core::mem::size_of::<Read<'_>>()) as u64
        );
    }
    for (column, read) in [
        ("n.x", true),
        ("n.y", true),
        ("m.z", true),
        ("n.z", false),
        ("n.inner", false),
    ] {
        assert_eq!(reads.covers(column), read, "{column}");
    }
}

/// Both walks count their work as they go, so a cancelled statement ends in
/// them. Bug prevented: neither counted any before the first element.
#[test]
fn a_cancelled_statement_ends_in_either_walk() {
    let wide = 2 * coordinode_core::budget::CHECK_EVERY as usize;
    let plan = planned(&wide_body(wide));
    let budget = QueryBudget::new(1 << 30);
    let mut paid = budget.empty_charge();
    let mut work = BatchedWork::new(&budget);
    let reads = BodyReads::of(body_of(&plan), &mut paid, &mut work).unwrap();
    budget.cancel();
    assert_eq!(
        BodyReads::of(body_of(&plan), &mut paid, &mut work),
        Err(BudgetStop::Cancelled)
    );
    let mut row: Row = (0..wide)
        .map(|i| (format!("p.f{i}"), Value::Null))
        .collect();
    assert_eq!(
        reads.set_aside("x", &mut row, &mut paid, &mut work),
        Err(BudgetStop::Cancelled)
    );
}
