//! The memory a check of label definitions about to be published holds at
//! once, counted by the allocator: it reads what the definitions they reach
//! imply, whatever else those declare. A binary of its own, since it replaces
//! the global allocator.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::schema::definition::{LabelSchema, PropertyDef, PropertyType};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_modality::{LocalSchemaStore, SchemaStore as _, StoreError};
use coordinode_storage::engine::transaction::Transaction;
use coordinode_test_fixtures::alloc_peak::peak_of;

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// What the reads around the definitions may take beside them: keys, and the
/// conditions the transaction states.
const AROUND: usize = 4 << 10;

/// `name` implying `implies`.
fn of(name: &str, implies: Vec<String>) -> LabelSchema {
    let mut schema = LabelSchema::new_node_id(name);
    schema.set_implies(implies);
    schema
}

/// The bytes held at once by the check that publishing `Task` implying
/// `Story` closes no cycle within `limit`, and what it found: `Story` is
/// stored and implies `thing`, the stored label the check has to read last.
fn checked_over(thing: &LabelSchema, limit: u64) -> (Result<bool, StoreError>, usize, QueryBudget) {
    let fx = coordinode_test_fixtures::engine_for_logic();
    let oracle = TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    store
        .save_label(&of("Story", vec![thing.name.clone()]))
        .unwrap();
    store.save_label(thing).unwrap();
    let budget = QueryBudget::new(limit);
    let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
    store
        .publish_candidate_txn(&mut txn, &of("Task", vec!["Story".into()]))
        .unwrap();
    let (found, peak) = peak_of(|| store.published_implication_cycle_txn(&mut txn, &budget));
    (found.map(|cycle| cycle.is_some()), peak, budget)
}

/// A property of a label reached costs the check nothing, large as it is: the
/// check holds as much over an ancestor with one of a megabyte as over one
/// with a short one.
/// Bug prevented: every definition reached was copied and decoded whole,
/// outside the memory limit of the restore that asked.
#[test]
fn a_property_of_an_ancestor_costs_the_check_nothing() {
    let declaring = |property: String| {
        let mut thing = of("Thing", vec!["Root".into()]);
        thing.add_property(PropertyDef::new(property, PropertyType::String));
        checked_over(&thing, 64 << 10)
    };
    let (found, small, _) = declaring("title".into());
    assert!(!found.unwrap());
    let (found, large, budget) = declaring("x".repeat(1 << 20));
    assert!(!found.unwrap());
    assert!(
        large <= small + AROUND,
        "{large} bytes over a large property, {small} over a short one"
    );
    assert_eq!(budget.memory_used(), 0, "all of it is given back");
}

/// The names an ancestor implies are paid for before they are read: a limit
/// below them ends the check with that refusal, never having held them.
/// Bug prevented: the definition was decoded first and only what the search
/// kept of it was paid for.
#[test]
fn the_names_an_ancestor_implies_are_paid_for_before_they_are_read() {
    const LIMIT: usize = 64 << 10;
    let names = (0..4_000)
        .map(|n| format!("Implied{n:04}{}", "x".repeat(40)))
        .collect();
    let (refused, peak, budget) = checked_over(&of("Thing", names), LIMIT as u64);
    assert!(
        matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
        "{refused:?}"
    );
    assert!(
        peak <= LIMIT + AROUND,
        "{peak} bytes held within a limit of {LIMIT}"
    );
    assert_eq!(budget.memory_used(), 0, "all of it is given back");
}
