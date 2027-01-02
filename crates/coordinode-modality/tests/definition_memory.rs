//! The memory a check of label definitions about to be published holds at
//! once, counted by the allocator: it reads what the definitions they reach
//! imply, whatever else those declare. A binary of its own, since it replaces
//! the global allocator.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::index::identity::GenerationId;
use coordinode_core::schema::definition::{
    ConstraintKind, ConstraintState, EdgeTypeSchema, LabelCandidate, LabelSchema, NodeConstraint,
    PropertyDef, PropertyType, SchemaMode, encode_label_schema_key,
};
use coordinode_core::txn::timestamp::TimestampOracle;
use coordinode_core::txn::write_concern::WriteConcern;
use coordinode_modality::{LocalSchemaStore, SchemaStore as _, StoreError};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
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

/// Checks that reading the stored body of `label` takes nothing by itself: it
/// is lent from the memtable, so all that is held over it is the reader's.
fn assert_lent(engine: &StorageEngine, label: &LabelSchema) {
    let id = LocalSchemaStore::new(engine)
        .label_id(&label.name)
        .unwrap()
        .unwrap();
    let key = encode_label_schema_key(id, label.schema_revision);
    let (len, held) = held_against(std::sync::Arc::new(|| 0), || {
        engine.with_latest_value(Partition::Schema, &key, |body| body.map(<[u8]>::len))
    });
    assert_eq!(len.unwrap(), Some(label.encoded_len().unwrap()));
    assert!(
        held.whole <= 1 << 10,
        "the store took {} bytes to read it",
        held.whole
    );
}

/// The bytes held at once by the check that publishing `Task` implying
/// `Story` closes no cycle within `limit`, and what it found: `Story` is
/// stored and implies `thing`, the stored label the check has to read last.
/// Neither has left the memtable, so what the store takes to read a table is
/// not among them. The conditions the transaction keeps are left out and
/// measured apart below.
fn checked_over(thing: &LabelSchema, limit: u64) -> (Result<bool, StoreError>, usize, QueryBudget) {
    let fx = coordinode_test_fixtures::engine_unflushed();
    let oracle = TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    store
        .save_label(&of("Story", vec![thing.name.clone()]))
        .unwrap();
    store.save_label(thing).unwrap();
    assert_lent(&fx.engine, thing);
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
        // What it goes on holding is paid for after, and is never more than
        // was paid before.
        let (paid, held, left) = kept_and_left_of(
            || LabelSchema::from_msgpack(&bytes).unwrap(),
            |schema| schema.held_bytes(),
        );
        assert_eq!(left, 0, "{what}");
        assert!(
            held as u64 <= paid && paid <= bound as u64,
            "{what}: {held} bytes held, {paid} paid for of a bound of {bound}"
        );
    }
}

/// A definition read for a statement is paid for before it is decoded, in a
/// transaction or at a snapshot: without room it is refused with next to
/// nothing held, and with room the charge is left with what it holds.
/// Bug prevented: the value was copied out of the store and decoded first.
#[test]
fn a_definition_read_is_paid_for_before_it_is_decoded() {
    let fx = coordinode_test_fixtures::engine_unflushed();
    let oracle = TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    let mut thing = of("Thing", Vec::new());
    for n in 0..64 {
        let name = format!("{n:02}{}", "x".repeat(16 << 10));
        thing.add_property(PropertyDef::new(name, PropertyType::String));
    }
    store.save_label(&thing).unwrap();
    assert_lent(&fx.engine, &thing);
    let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
    let mut read = |by_txn: bool, limit: u64| {
        let budget = QueryBudget::new(limit);
        let mut paid = budget.empty_charge();
        let view = fx.engine.snapshot();
        let (found, held) = held_against(std::sync::Arc::new(|| 0), || {
            let found = match by_txn {
                true => store.load_label_txn(&mut txn, "Thing", Some(&mut paid)),
                false => store.load_label_at(view, "Thing", Some(&mut paid)),
            };
            found.map(|found| found.map(|schema| schema.held_bytes()))
        });
        assert_eq!(budget.memory_used(), paid.bytes());
        (found, held.transient, paid.bytes())
    };
    for by_txn in [true, false] {
        let (found, _, paid) = read(by_txn, 1 << 30);
        let holds = found.unwrap().unwrap();
        assert_eq!(paid, holds, "left with what it holds");

        let (refused, held, paid) = read(by_txn, holds);
        assert!(
            matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
            "{refused:?}"
        );
        assert!(held <= AROUND, "{held} bytes held for a refusal");
        assert_eq!(paid, 0, "nothing is paid for that was not read");
    }
}

/// What a label implies is read for the price of the names alone, however
/// large the rest of its definition is, and without room for them the read is
/// refused with next to nothing held.
/// Bug prevented: the whole definition was copied out of the store before
/// anything was paid for.
#[test]
fn what_a_label_implies_is_read_without_its_definition() {
    let fx = coordinode_test_fixtures::engine_unflushed();
    let store = LocalSchemaStore::new(&fx.engine);
    let mut thing = of("Thing", vec!["Base".into()]);
    thing.add_property(PropertyDef::new("x".repeat(1 << 20), PropertyType::String));
    store.save_label(&thing).unwrap();
    assert_lent(&fx.engine, &thing);
    let id = store.label_id("Thing").unwrap().unwrap();
    let read = |limit: u64| {
        let budget = QueryBudget::new(limit);
        let mut paid = budget.empty_charge();
        let view = fx.engine.snapshot();
        let (found, held) = held_against(std::sync::Arc::new(|| 0), || {
            store.implication_facts_at(view, id, false, &mut |bytes| Ok(paid.grow(bytes as u64)?))
        });
        (found, held.whole)
    };
    let (found, held) = read(1 << 30);
    let (name, facts) = found.unwrap();
    assert_eq!(name, "Thing");
    assert_eq!(facts.unwrap().implies, ["Base"]);
    assert!(held <= AROUND, "{held} bytes held for one name");

    // Room for the name of the label, and none for what it implies.
    let (refused, held) = read("Thing".len() as u64);
    assert!(
        matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
        "{refused:?}"
    );
    assert!(held <= AROUND, "{held} bytes held for a refusal");
}

/// What a label implied at an earlier time is read from the revision bound
/// then, for the price of the names alone, however large the rest of that
/// definition is; without room for them the read is refused with nothing of
/// the definition held. Before the first binding there is nothing to read.
/// Bug prevented: the whole revision was copied out of the store before
/// anything was paid for.
#[test]
fn what_a_label_implied_then_is_read_without_the_definition_of_then() {
    let read_then = |property: String| {
        let fx = coordinode_test_fixtures::engine_unflushed();
        let oracle = TimestampOracle::new();
        let store = LocalSchemaStore::new(&fx.engine);
        let define = |schema: &LabelSchema| {
            let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
            store.save_label_txn(&mut txn, schema).unwrap();
            // Left in the memtable: on an engine without a journal a commit
            // that asks for a synced one writes the memtables out instead.
            txn.commit(&CommitContext {
                write_concern: &WriteConcern::memory(),
                pipeline: None,
                id_gen: None,
            })
            .unwrap();
            // After this commit and before the next one.
            oracle.next()
        };
        let before = oracle.next();
        let mut first = of("Thing", vec!["Base".into()]);
        first.add_property(PropertyDef::new(property, PropertyType::String));
        let then = define(&first);
        assert_lent(&fx.engine, &first);
        let mut second = of("Thing", vec!["Other".into()]);
        second.schema_revision = first.schema_revision + 1;
        let now = define(&second);

        let id = store.label_id("Thing").unwrap().unwrap();
        let read = |known_at, limit: u64| {
            let budget = QueryBudget::new(limit);
            let mut paid = budget.empty_charge();
            let (found, held) = held_against(std::sync::Arc::new(|| 0), || {
                let mut charge = |bytes| Ok(paid.grow(bytes as u64)?);
                store.implication_facts_known_at(known_at, id, &mut charge)
            });
            (found, held.whole)
        };
        let (found, held) = read(then, 1 << 30);
        let (name, facts) = found.unwrap();
        assert_eq!(name, "Thing");
        assert_eq!(facts.unwrap().implies, ["Base"]);
        let (_, facts) = read(now, 1 << 30).0.unwrap();
        assert_eq!(facts.unwrap().implies, ["Other"]);
        let (uncovered, _) = read(before, 1 << 30);
        assert!(
            matches!(uncovered, Err(StoreError::HistoryUncovered { .. })),
            "{uncovered:?}"
        );

        // Room for the name of the label, and none for what it implied.
        let (refused, refusal) = read(then, "Thing".len() as u64);
        assert!(
            matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
            "{refused:?}"
        );
        (held, refusal)
    };
    let small = read_then("title".into());
    let large = read_then("x".repeat(1 << 20));
    assert!(
        large.0 <= small.0 + AROUND && large.1 <= small.1 + AROUND,
        "{large:?} bytes held over a large property, {small:?} over a short one"
    );
}

/// The name of a label is paid for before the one copy made of it, as the
/// catalog stands and as it stood: without room for it nothing of it is held.
/// Bug prevented: the name was copied out of the store before it was paid
/// for, and then once more.
#[test]
fn the_name_of_a_label_is_paid_for_before_it_is_read() {
    let fx = coordinode_test_fixtures::engine_unflushed();
    let oracle = TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    let name = "N".repeat(16 << 10);
    store.save_label(&of(&name, Vec::new())).unwrap();
    let id = store.label_id(&name).unwrap().unwrap();
    for known_at in [None, Some(oracle.next())] {
        let budget = QueryBudget::new(name.len() as u64 - 1);
        let mut paid = budget.empty_charge();
        let view = fx.engine.snapshot();
        let (refused, held) = held_against(std::sync::Arc::new(|| 0), || {
            let mut charge = |bytes| Ok(paid.grow(bytes as u64)?);
            match known_at {
                None => store.implication_facts_at(view, id, false, &mut charge),
                Some(at) => store.implication_facts_known_at(at, id, &mut charge),
            }
        });
        assert!(
            matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
            "{refused:?}"
        );
        assert!(
            held.whole <= AROUND,
            "{} bytes held for a refusal (as it stood: {})",
            held.whole,
            known_at.is_some()
        );
    }
}

/// A definition read to be changed is paid for before it is decoded, whether
/// the store holds it or the transaction staged it itself, and one refused
/// leaves the commit resting on nothing. Asked for its revision alone, it
/// needs no room at all.
/// Bug prevented: the read of a change took no budget.
#[test]
fn a_definition_read_to_be_changed_is_paid_for_before_it_is_decoded() {
    let fx = coordinode_test_fixtures::engine_unflushed();
    let oracle = TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    let mut thing = of("Thing", vec!["Base".into()]);
    for n in 0..64 {
        let name = format!("{n:02}{}", "x".repeat(16 << 10));
        thing.add_property(PropertyDef::new(name, PropertyType::String));
    }
    store.save_label(&thing).unwrap();
    assert_lent(&fx.engine, &thing);
    let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
    for staged in [false, true] {
        if staged {
            store.save_label_admitting_txn(&mut txn, &thing).unwrap();
        }
        let mut read = |limit: u64| {
            let budget = QueryBudget::new(limit);
            let mut paid = budget.empty_charge();
            let (found, held) = held_against(std::sync::Arc::new(|| 0), || {
                let found = store.load_label_for_update_txn(&mut txn, "Thing", Some(&mut paid));
                found.map(|found| found.map(|schema| schema.held_bytes()))
            });
            (found, held.transient, paid.bytes())
        };
        let (found, _, paid) = read(1 << 30);
        let holds = found.unwrap().unwrap();
        assert_eq!(paid, holds, "left with what it holds (staged: {staged})");
        let (refused, held, paid) = read(holds);
        assert!(
            matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
            "{refused:?}"
        );
        assert!(held <= AROUND, "{held} bytes held for a refusal");
        assert_eq!(paid, 0, "nothing is paid for that was not read");

        let (revision, held) = held_against(std::sync::Arc::new(|| 0), || {
            store.label_revision_for_update_txn(&mut txn, "Thing")
        });
        assert_eq!(revision.unwrap(), Some(thing.schema_revision));
        assert!(held.transient <= AROUND, "{} for a number", held.transient);
    }
}

/// The name of a label the commit depends on is copied once, and only with room
/// for it: stated again, or refused, it is not copied at all.
/// Bug prevented: the claim was built, name and all, to ask whether it was
/// held already, and before its room was asked for.
#[test]
fn a_definition_the_commit_depends_on_is_copied_once_it_is_admitted() {
    let fx = coordinode_test_fixtures::engine_unflushed();
    let oracle = TimestampOracle::new();
    let name = "N".repeat(1 << 20);
    let state = |txn: &mut Transaction<'_>, candidate: bool| {
        let ((), held) = held_against(std::sync::Arc::new(|| 0), || match candidate {
            true => txn.note_label_candidate_read(&name, 1),
            false => txn.note_label_schema_read(&name, 1),
        });
        held.whole
    };
    let begin = |limit: usize| {
        let budget = std::sync::Arc::new(QueryBudget::new(limit as u64));
        let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
        txn.charge_writes_to(Some(std::sync::Arc::clone(&budget)));
        (txn, budget)
    };
    for candidate in [false, true] {
        let (mut txn, budget) = begin(1 << 30);
        let first = state(&mut txn, candidate);
        assert!(
            (name.len()..name.len() + AROUND).contains(&first),
            "{first} bytes held for one name (a candidate: {candidate})"
        );
        let paid = budget.memory_used();
        assert!(paid >= name.len() as u64);
        let again = state(&mut txn, candidate);
        assert!(
            again <= AROUND,
            "{again} bytes held for a name stated already (a candidate: {candidate})"
        );
        assert_eq!(budget.memory_used(), paid);

        let (mut txn, budget) = begin(name.len() / 2);
        let refused = state(&mut txn, candidate);
        assert!(
            refused <= AROUND,
            "{refused} bytes held for a refusal (a candidate: {candidate})"
        );
        assert!(matches!(
            txn.budget_refusal(),
            Some(BudgetStop::Memory { .. })
        ));
        assert_eq!(budget.memory_used(), 0);
    }
}

/// `FOLLOWS`, whose edges one of `count` properties of `len` bytes each tells
/// apart.
fn follows(count: usize, len: usize) -> EdgeTypeSchema {
    let mut follows = EdgeTypeSchema::new("FOLLOWS");
    for n in 0..count {
        let name = format!("{n:x}{}", "x".repeat(len));
        follows.add_property(PropertyDef::new(name, PropertyType::Binary).not_null());
    }
    let first = follows.properties.keys().next().cloned();
    follows.resolve_identity(first.as_deref()).unwrap();
    follows
}

/// The definition of an edge type never takes more memory decoded than is
/// paid for before it is, and what it goes on holding is told whole, the
/// property that tells its edges apart included.
#[test]
fn an_edge_type_decodes_within_its_bound() {
    for (what, schema) in [
        ("nothing", EdgeTypeSchema::new("FOLLOWS")),
        ("short properties", follows(2_000, 0)),
        ("a long one", follows(1, 1 << 20)),
    ] {
        let bytes = schema.to_msgpack().unwrap();
        let bound = EdgeTypeSchema::decode_bound(&bytes);
        let (decoded, peak) = peak_of(|| EdgeTypeSchema::from_msgpack(&bytes));
        assert_eq!(decoded.unwrap(), schema, "{what}");
        assert!(
            peak <= bound,
            "{what}: {peak} bytes over a bound of {bound}"
        );
        let (paid, held, left) = kept_and_left_of(
            || EdgeTypeSchema::from_msgpack(&bytes).unwrap(),
            |schema| schema.held_bytes(),
        );
        assert_eq!(left, 0, "{what}");
        assert!(
            held as u64 <= paid && paid <= bound as u64,
            "{what}: {held} bytes held, {paid} paid for of a bound of {bound}"
        );
    }
}

/// The definition of an edge type is paid for before it is decoded, read for
/// a statement or to be changed: without room it is refused with next to
/// nothing held, and with room the charge is left with what it holds.
/// Bug prevented: the value was copied out of the store and decoded first,
/// outside the memory limit of the statement that asked.
#[test]
fn an_edge_type_read_is_paid_for_before_it_is_decoded() {
    let fx = coordinode_test_fixtures::engine_unflushed();
    let oracle = TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    store.save_edge_type(&follows(64, 16 << 10)).unwrap();
    let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
    let mut read = |to_change: bool, limit: u64| {
        let budget = QueryBudget::new(limit);
        let mut paid = budget.empty_charge();
        let (found, held) = held_against(std::sync::Arc::new(|| 0), || {
            let charge = Some(&mut paid);
            let found = match to_change {
                true => store.load_edge_type_for_update_txn(&mut txn, "FOLLOWS", charge),
                false => store.load_edge_type_txn(&mut txn, "FOLLOWS", charge),
            };
            found.map(|found| found.map(|schema| schema.held_bytes()))
        });
        assert_eq!(budget.memory_used(), paid.bytes());
        (found, held.transient, paid.bytes())
    };
    for to_change in [false, true] {
        let (found, _, paid) = read(to_change, 1 << 30);
        let holds = found.unwrap().unwrap();
        assert_eq!(
            paid, holds,
            "left with what it holds (to change: {to_change})"
        );

        let (refused, held, paid) = read(to_change, holds);
        assert!(
            matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
            "{refused:?} (to change: {to_change})"
        );
        assert!(
            held <= AROUND,
            "{held} bytes held for a refusal (to change: {to_change})"
        );
        assert_eq!(
            paid, 0,
            "nothing is paid for that was not read (to change: {to_change})"
        );
    }
}

/// How the edges of a type are told apart is read, the first time in a
/// transaction, for the price of the keys of its definition and of what the
/// reader keeps: whatever else is declared costs nothing. The transaction's
/// own declaration is read, and a refusal, of the keys or of the reader's
/// part, leaves nothing paid for.
/// Bug prevented: the whole definition was decoded, for some ninety times its
/// encoded size, to keep one name of it.
#[test]
fn what_tells_edges_apart_is_read_without_their_definition() {
    const NAME: usize = 16 << 10;
    let fx = coordinode_test_fixtures::engine_unflushed();
    let oracle = TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    let declared = |others: usize| {
        let mut follows = follows(1, NAME);
        for n in 0..others {
            let name = format!("{n:02}{}", "y".repeat(NAME));
            follows.add_property(PropertyDef::new(name, PropertyType::String));
        }
        follows
    };
    let told_by = |schema: &EdgeTypeSchema| schema.discriminator().unwrap().column.clone();
    let read = |txn: &mut Transaction<'_>, limit: u64| {
        let budget = std::sync::Arc::new(QueryBudget::new(limit));
        let mut paid = budget.empty_charge();
        let reserved = {
            let budget = std::sync::Arc::clone(&budget);
            std::sync::Arc::new(move || budget.memory_used())
        };
        let (found, held) = held_against(reserved, || {
            store.edge_type_identity_txn(txn, "FOLLOWS", &mut paid, |identity, paid| {
                let (column, value_type) = identity.discriminator.unwrap();
                assert_eq!(value_type, PropertyType::Binary);
                paid.grow(column.len() as u64)?;
                Ok(column.to_owned())
            })
        });
        assert_eq!(budget.memory_used(), paid.bytes());
        (found, held, paid.bytes(), budget.memory_peak())
    };
    let begin = || Transaction::begin(&fx.engine, Some(&oracle), oracle.next());

    let (none, _, paid, _) = read(&mut begin(), 1 << 30);
    assert_eq!((none.unwrap(), paid), (None, 0), "no definition");

    let mut peaks = Vec::new();
    for others in [0, 64] {
        let schema = declared(others);
        store.save_edge_type(&schema).unwrap();
        let (found, held, paid, peak) = read(&mut begin(), 1 << 30);
        assert_eq!(found.unwrap(), Some(told_by(&schema)));
        assert_eq!(paid, told_by(&schema).len() as u64, "what was kept");
        if let Some((event, held, reserved)) = held.whole_over {
            assert!(
                held as u64 <= reserved + AROUND as u64,
                "{held} bytes held with {reserved} paid for, at event {event}"
            );
        }
        peaks.push(peak);

        // Room for the keys and none for the name; none for the keys.
        for limit in [peak - 1, 1] {
            let (refused, held, paid, _) = read(&mut begin(), limit);
            assert!(
                matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
                "{refused:?}"
            );
            assert!(held.whole <= AROUND, "{} for a refusal", held.whole);
            assert_eq!(paid, 0, "nothing is paid for that was not kept");
        }
    }
    assert_eq!(peaks[0], peaks[1], "the other properties cost nothing");

    // Declared by the transaction itself, and by nobody else yet.
    let mut txn = begin();
    let mut staged = EdgeTypeSchema::new("FOLLOWS");
    staged.add_property(PropertyDef::new("own", PropertyType::Binary).not_null());
    staged.resolve_identity(Some("own")).unwrap();
    staged.schema_revision = 2;
    store.save_edge_type_txn(&mut txn, &staged).unwrap();
    assert_eq!(read(&mut txn, 1 << 30).0.unwrap().as_deref(), Some("own"));
    let committed = read(&mut begin(), 1 << 30).0.unwrap();
    assert_eq!(committed, Some(told_by(&declared(64))));
}

/// An index definition read again to propose parts on it is paid for before it
/// is decoded, and gives what the ordinary read of it gives: without room it
/// is refused with next to nothing held.
/// Bug prevented: the value was copied out of the store and decoded first,
/// outside the memory limit of the statement that asked.
#[test]
fn an_index_definition_read_for_placement_is_paid_for_before_it_is_decoded() {
    use coordinode_modality::{IndexDescriptor, IndexStore as _, LocalIndexStore};

    let fx = coordinode_test_fixtures::engine_unflushed();
    let oracle = TimestampOracle::new();
    let indexes = LocalIndexStore::new(&fx.engine);
    let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
    // A name is part of a key, which holds no more than 65535 bytes.
    let name = "x".repeat(60 << 10);
    let index = indexes
        .publish_definition_txn(&mut txn, IndexDescriptor::btree(name, "Thing", "title"))
        .unwrap();
    txn.commit(&CommitContext {
        write_concern: &WriteConcern::memory(),
        pipeline: None,
        id_gen: None,
    })
    .unwrap();
    let stored = indexes.definition_versioned(index.id).unwrap();
    assert_eq!(stored.as_ref().map(|(def, _)| def), Some(&index));

    let read = |limit: u64| {
        let budget = QueryBudget::new(limit);
        let mut paid = budget.empty_charge();
        let (found, held) = held_against(std::sync::Arc::new(|| 0), || {
            indexes.definition_for_placement_versioned(index.id, &mut paid)
        });
        (found, held, paid.bytes())
    };
    let (found, held, paid) = read(1 << 30);
    assert_eq!(found.unwrap(), stored);
    assert!(
        held.whole as u64 <= paid + AROUND as u64,
        "{} bytes held, {paid} paid for",
        held.whole
    );
    let (refused, held, paid) = read(60 << 10);
    assert!(
        matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
        "{refused:?}"
    );
    assert!(
        held.whole <= AROUND,
        "{} bytes held for a refusal",
        held.whole
    );
    assert_eq!(paid, 0, "nothing is paid for that was not read");
}

/// The whole definition of an index, the analyzers of its fields among it, is
/// paid for before it is decoded and for as long as it is held, and without
/// room for it the read is refused with next to nothing held.
/// Bug prevented: a statement dropping or altering an index decoded its whole
/// definition outside its memory limit.
#[test]
fn a_whole_index_definition_is_paid_for_before_it_is_decoded() {
    use coordinode_modality::{
        IndexDescriptor, IndexStore as _, LocalIndexStore, TextFieldConfig, TextIndexConfig,
    };

    let fx = coordinode_test_fixtures::engine_unflushed();
    let oracle = TimestampOracle::new();
    let indexes = LocalIndexStore::new(&fx.engine);
    let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
    let properties: Vec<String> = (0..64).map(|field| format!("field_{field}")).collect();
    let mut text = TextIndexConfig::default();
    for property in &properties {
        let analyzer = "a".repeat(16 << 10);
        text.fields
            .insert(property.clone(), TextFieldConfig { analyzer });
    }
    let descriptor = IndexDescriptor::text("thing_text", "Thing", properties, text);
    let index = indexes
        .publish_definition_txn(&mut txn, descriptor)
        .unwrap();
    txn.commit(&CommitContext {
        write_concern: &WriteConcern::memory(),
        pipeline: None,
        id_gen: None,
    })
    .unwrap();

    let read = |limit: u64| {
        let budget = QueryBudget::new(limit);
        let mut paid = budget.empty_charge();
        let (found, held) = held_against(std::sync::Arc::new(|| 0), || {
            indexes.definition_within(index.id, &mut paid)
        });
        let after = paid.bytes();
        drop(paid);
        (found, held, after, budget.memory_peak())
    };
    let (found, held, paid, peak) = read(1 << 30);
    assert_eq!(found.unwrap(), Some(index.clone()));
    assert!(
        held.whole as u64 <= peak + AROUND as u64,
        "{} bytes held, {peak} paid for at most",
        held.whole
    );
    assert!(
        held.kept as u64 <= paid + AROUND as u64,
        "{} bytes kept, {paid} paid for",
        held.kept
    );
    let (refused, held, paid, _) = read(1 << 20);
    assert!(
        matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
        "{refused:?}"
    );
    assert!(
        held.whole <= AROUND,
        "{} bytes held for a refusal",
        held.whole
    );
    assert_eq!(paid, 0, "nothing is paid for that was not read");
}

/// Publishing a definition pays for what it holds beside the copy the
/// transaction stages: the encoded body, and the implied names compared with
/// those in place, never the definition in place as a whole.
/// Bug prevented: both were made outside the statement's memory.
#[test]
fn a_definition_published_is_paid_for_while_it_is_staged() {
    let fx = coordinode_test_fixtures::engine_unflushed();
    let oracle = TimestampOracle::new();
    let store = LocalSchemaStore::new(&fx.engine);
    let mut thing = of("Thing", vec!["Base".into()]);
    thing.add_property(PropertyDef::new("x".repeat(1 << 20), PropertyType::String));
    store.save_label(&thing).unwrap();
    let encoded = thing.to_msgpack().unwrap();
    assert_eq!(thing.encoded_len().unwrap(), encoded.len());

    let publish = |limit: u64| {
        let budget = std::sync::Arc::new(QueryBudget::new(limit));
        let mut txn = Transaction::begin(&fx.engine, Some(&oracle), oracle.next());
        txn.charge_writes_to(Some(std::sync::Arc::clone(&budget)));
        let (staged, held) = held_against(std::sync::Arc::new(|| 0), || {
            store.publish_candidate_txn(&mut txn, &thing)
        });
        (staged, held.transient)
    };
    let (refused, held) = publish(encoded.len() as u64 / 2);
    assert!(
        matches!(refused, Err(StoreError::Budget(BudgetStop::Memory { .. }))),
        "{refused:?}"
    );
    assert!(held <= AROUND, "{held} bytes held for a refusal");
    // The copy the transaction keeps is not among what is held for a while.
    let (staged, held) = publish(1 << 30);
    staged.unwrap();
    let body = encoded.len();
    assert!(
        held <= body + AROUND,
        "{held} bytes held beside the staged copy, the body takes {body}"
    );
}

/// Asking a definition without a candidate for its candidate's interpretation
/// copies nothing of it, however large it is.
/// Bug prevented: the whole definition was cloned to find it had none.
#[test]
fn a_definition_without_a_candidate_is_not_copied_to_say_so() {
    let mut thing = of("Thing", Vec::new());
    thing.add_property(PropertyDef::new("x".repeat(1 << 20), PropertyType::String));
    let (next, peak) = peak_of(|| thing.candidate_schema());
    assert_eq!(next, None);
    assert!(peak <= AROUND, "{peak} bytes for no candidate");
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
