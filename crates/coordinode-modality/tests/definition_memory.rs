//! The memory a check of label definitions about to be published holds at
//! once, counted by the allocator: it reads what the definitions they reach
//! imply, whatever else those declare. A binary of its own, since it replaces
//! the global allocator.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::index::identity::GenerationId;
use coordinode_core::schema::definition::{
    ConstraintKind, ConstraintState, LabelCandidate, LabelSchema, NodeConstraint, PropertyDef,
    PropertyType, SchemaMode,
};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_modality::{LocalSchemaStore, SchemaStore as _, StoreError};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::transaction::{CommitContext, Transaction};
use coordinode_test_fixtures::alloc_peak::{held_against, kept_and_left_of, peak_of};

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
/// What outlives the check is left out: the store's block cache, which its
/// own limit bounds, keeps a definition read from a flushed table, and the
/// conditions the transaction keeps are measured apart below. `before` runs
/// once both are stored, uncounted.
fn checked_over(
    thing: &LabelSchema,
    limit: u64,
    before: impl FnOnce(&StorageEngine),
) -> (Result<bool, StoreError>, usize, QueryBudget) {
    let fx = coordinode_test_fixtures::engine_for_logic();
    let oracle = TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    store
        .save_label(&of("Story", vec![thing.name.clone()]))
        .unwrap();
    store.save_label(thing).unwrap();
    before(&fx.engine);
    let budget = QueryBudget::new(limit);
    let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
    store
        .publish_candidate_txn(&mut txn, &of("Task", vec!["Story".into()]))
        .unwrap();
    let mut stated = budget.empty_charge();
    let (found, held) = held_against(std::sync::Arc::new(|| 0), || {
        store.published_implication_cycle_txn(&mut txn, &budget, &mut stated)
    });
    drop(txn);
    drop(stated);
    (found.map(|cycle| cycle.is_some()), held.transient, budget)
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
        checked_over(&thing, 64 << 10, |engine| {
            // Flushed and read once: reading it from the disk is the store's
            // cost, whoever is first to ask, and not what is compared.
            engine.persist().unwrap();
            let stored = LocalSchemaStore::new(engine).load_label("Thing").unwrap();
            assert!(stored.is_some());
        })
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
    let (refused, peak, budget) = checked_over(&of("Thing", names), LIMIT as u64, |_| ());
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

/// A definition never takes more memory decoded than is paid for before it
/// is, whichever part of it there is the most of, the empty one included.
#[test]
fn a_definition_decodes_within_its_bound() {
    const PARTS: usize = 2_000;
    let properties = |schema: &mut LabelSchema| {
        for n in 0..PARTS {
            schema.add_property(PropertyDef::new(format!("{n:x}"), PropertyType::Int));
        }
    };
    let mut declaring = of("Thing", Vec::new());
    properties(&mut declaring);
    let mut proving = declaring.clone();
    proving.set_candidate(LabelCandidate {
        properties: declaring.properties.clone(),
        mode: SchemaMode::Strict,
        implies: Some(vec![String::new(); PARTS]),
        operation: GenerationId::from_raw(1),
    });
    let mut constrained = of("Thing", Vec::new());
    for _ in 0..PARTS {
        constrained.add_constraint(NodeConstraint {
            name: String::new(),
            properties: Vec::new(),
            kind: ConstraintKind::Unique,
            state: ConstraintState::Active,
            scope: None,
        });
    }
    let implying = |names: Vec<String>| {
        let mut schema = of("Thing", Vec::new());
        schema.set_implies(names);
        schema
    };
    for (what, schema) in [
        ("nothing", of("Thing", Vec::new())),
        ("properties", declaring),
        ("a candidate", proving),
        ("constraints", constrained),
        (
            "implied labels",
            implying((0..PARTS).map(|n| format!("{n:x}")).collect()),
        ),
    ] {
        let bytes = schema.to_msgpack().unwrap();
        let bound = LabelSchema::decode_bound(&bytes);
        let (decoded, peak) = peak_of(|| LabelSchema::from_msgpack(&bytes));
        assert_eq!(decoded.unwrap(), schema, "{what}");
        assert!(
            peak <= bound,
            "{what}: {peak} bytes over a bound of {bound}"
        );
    }
}

/// What the commit depends on after the check is paid for as long as the
/// transaction holds it: a label is one condition whether it has a definition
/// or not, so a type published alone can bring any number of them.
/// Bug prevented: the search gave its memory back while the transaction kept
/// the name of every label it reached, outside the limit of the restore.
#[test]
fn what_the_commit_rests_on_is_paid_for_until_it_is_over() {
    const NAMES: usize = 4_000;
    let fx = coordinode_test_fixtures::engine_for_logic();
    let oracle = TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    // None of them has a definition.
    let names = (0..NAMES).map(|n| format!("L{n}")).collect();
    store.save_label(&of("Story", names)).unwrap();
    // Nothing read stays in the store's cache: what is kept below is the
    // transaction's.
    fx.engine.set_block_cache_bytes(0);
    let budget = QueryBudget::new(64 << 20);
    let task = of("Task", vec!["Story".into()]);

    // Given up after the check, as a refused batch is.
    let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
    store.publish_candidate_txn(&mut txn, &task).unwrap();
    let mut stated = budget.empty_charge();
    let (paid, held, left) = kept_and_left_of(
        || {
            let mut txn = txn;
            let found = store.published_implication_cycle_txn(&mut txn, &budget, &mut stated);
            assert_eq!(found.unwrap(), None);
            txn
        },
        |txn| {
            let paid = budget.memory_used();
            drop(txn);
            paid
        },
    );
    // What the store keeps of its reads outlives the transaction.
    let kept = held - left;
    assert!(kept > NAMES * 8, "{kept} bytes hold no condition per label");
    // Once in the transaction, once more in the table of attempts in flight
    // while it commits.
    assert!(
        2 * kept as u64 <= paid,
        "{kept} bytes kept by the transaction, {paid} paid for"
    );
    drop(stated);
    assert_eq!(budget.memory_used(), 0, "all of it is given back");

    // Committed: what the check stated ends with the transaction.
    let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
    store.publish_candidate_txn(&mut txn, &task).unwrap();
    let mut stated = budget.empty_charge();
    let (committed, held, left) = kept_and_left_of(
        || {
            let mut txn = txn;
            let found = store.published_implication_cycle_txn(&mut txn, &budget, &mut stated);
            assert_eq!(found.unwrap(), None);
            txn
        },
        |mut txn| {
            let committed = txn.commit(&CommitContext {
                write_concern: &WriteConcern::majority(),
                pipeline: None,
                id_gen: None,
            });
            drop(txn);
            committed.map(drop)
        },
    );
    committed.unwrap();
    let ended = held.saturating_sub(left);
    assert!(
        ended > kept / 2,
        "{ended} bytes ended with the commit, the conditions took {kept}"
    );
    drop(stated);
    assert_eq!(budget.memory_used(), 0, "all of it is given back");
}
