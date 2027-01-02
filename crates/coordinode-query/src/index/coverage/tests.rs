#![allow(clippy::expect_used, clippy::panic)]

use super::*;

fn nodes(ids: impl IntoIterator<Item = u64>) -> IndexDelta {
    IndexDelta::Nodes(ids.into_iter().map(NodeId::from_raw).collect())
}

/// What the table of `delta` takes.
fn table_of(delta: &ChargedDelta<'_>) -> u64 {
    match delta.get() {
        IndexDelta::Nodes(known) if known.capacity() > 0 => table_bytes::<NodeId>(known.capacity()),
        _ => 0,
    }
}

/// However the nodes come, each is there once and the table holding them is
/// what is charged, all of it and nothing else.
#[test]
fn a_gathered_delta_is_charged_for_its_table() {
    let budget = QueryBudget::new(1 << 20);
    let mut delta = ChargedDelta::none(&budget);
    assert!(delta.get().is_empty());
    delta.add(nodes([])).expect("nothing to add");
    assert_eq!(budget.memory_used(), 0, "nothing gathered yet");

    delta.add(nodes(0..10)).expect("the first nodes");
    assert_eq!(budget.memory_used(), table_of(&delta));
    // Nodes known already, then enough others to outgrow the table.
    delta.add(nodes(5..10)).expect("known ones");
    delta.add(nodes(5..200)).expect("more nodes");
    for id in 190..400 {
        delta.add_node(NodeId::from_raw(id)).expect("one node");
        assert_eq!(budget.memory_used(), table_of(&delta), "at node {id}");
    }
    assert_eq!(*delta.get(), nodes(0..400));

    let mut other = ChargedDelta::none(&budget);
    other.add(nodes(399..500)).expect("another's nodes");
    delta.absorb(&mut other).expect("both");
    assert_eq!(*delta.get(), nodes(0..500));
    assert!(other.get().is_empty());
    assert_eq!(budget.memory_used(), table_of(&delta));

    // The charge goes on with what it pays for.
    let paid = table_of(&delta);
    let (gathered, charge) = delta.into_parts();
    assert_eq!(gathered, nodes(0..500));
    assert_eq!((charge.bytes(), budget.memory_used()), (paid, paid));
    drop(charge);
    assert_eq!(budget.memory_used(), 0);
}

/// Once it is not known which nodes changed, no list of some of them is held
/// or paid for, whatever is added after.
#[test]
fn an_unknown_delta_holds_nothing() {
    let budget = QueryBudget::new(1 << 20);
    let mut delta = ChargedDelta::none(&budget);
    delta.add(nodes(0..100)).expect("nodes");
    let mut unknown = ChargedDelta::none(&budget);
    unknown.add(IndexDelta::Unknown).expect("unknown");
    delta.absorb(&mut unknown).expect("unknown");
    assert_eq!(budget.memory_used(), 0);
    delta.add(nodes(0..100)).expect("nodes");
    delta.add_node(NodeId::from_raw(1)).expect("a node");
    assert_eq!(*delta.get(), IndexDelta::Unknown);
    assert_eq!(budget.memory_used(), 0);
}

/// A table there is no room for is refused before it is made, and what was
/// gathered stays as it was, still paid for.
#[test]
fn a_larger_table_is_refused_before_it_is_made() {
    let budget = QueryBudget::new(table_bytes::<NodeId>(100));
    let mut delta = ChargedDelta::none(&budget);
    let refused = |outcome| assert!(matches!(outcome, Err(BudgetStop::Memory { .. })));
    refused(delta.add(nodes(0..1_000)));
    assert!(delta.get().is_empty());
    assert_eq!(budget.memory_used(), 0);

    delta.add(nodes(0..3)).expect("a few");
    refused(delta.add(nodes(0..1_000)));
    let IndexDelta::Nodes(known) = delta.get() else {
        panic!("the nodes are known");
    };
    // Those there was room for were added one by one.
    assert!((3..1_000).contains(&known.len()), "{} nodes", known.len());
    assert_eq!(budget.memory_used(), table_of(&delta));
}
