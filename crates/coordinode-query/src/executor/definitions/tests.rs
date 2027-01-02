use coordinode_core::budget::BudgetStop;
use coordinode_core::schema::definition::{PropertyDef, PropertyType};

use super::*;

/// A definition of `name` with `properties` of them, paid for as a store does.
fn loaded(
    name: &str,
    properties: usize,
    paid: &mut MemoryCharge<'_>,
) -> Result<Option<LabelSchema>, ExecutionError> {
    let mut schema = LabelSchema::new_node_id(name);
    for n in 0..properties {
        schema.add_property(PropertyDef::new(format!("p{n}"), PropertyType::Int));
    }
    paid.grow(schema.held_bytes())?;
    Ok(Some(schema))
}

/// Each definition is paid for while the statement keeps it: forgetting one
/// gives back what it took and no more, one never read gives back nothing,
/// and forgetting all of them gives back the table as well.
#[test]
fn a_forgotten_definition_gives_back_what_it_took() {
    let budget = Arc::new(QueryBudget::new(1 << 30));
    let mut kept = StatementDefinitions::default();
    // The table grows several times on the way.
    for n in 0..100 {
        let name = format!("L{n}");
        kept.read(&name, &budget, |paid| loaded(&name, n, paid))
            .expect("room");
    }
    kept.read("Undeclared", &budget, |_| Ok(None))
        .expect("room");
    let all = budget.memory_used();
    assert!(kept.get("Undeclared").is_some_and(|found| found.is_none()));

    let of = |kept: &StatementDefinitions, label: &str| {
        let found = kept.get(label).flatten().expect("kept");
        (label.len() + SHARED) as u64 + found.held_bytes()
    };
    let took = of(&kept, "L99");
    kept.forget("L99");
    assert!(!kept.has_read("L99"));
    assert_eq!(budget.memory_used(), all - took);
    kept.forget("L99");
    kept.forget("Never");
    assert_eq!(budget.memory_used(), all - took, "nothing was kept of them");
    kept.forget("Undeclared");
    assert_eq!(
        budget.memory_used(),
        all - took - "Undeclared".len() as u64,
        "its name alone was"
    );

    // Read again, it is paid for again: the same place is used.
    kept.read("L99", &budget, |paid| loaded("L99", 99, paid))
        .expect("room");
    assert_eq!(budget.memory_used(), all - "Undeclared".len() as u64);

    let before = budget.memory_used();
    kept.pay_for_labels(&budget, |paid| paid.grow(1_000))
        .expect("room");
    kept.labels_forgotten(400);
    assert_eq!(budget.memory_used(), before + 600);
    kept.clear();
    assert_eq!(budget.memory_used(), 0);
}

/// A definition that could not be read, for memory or otherwise, is not kept,
/// and what was paid on its account is given back whatever its load left.
#[test]
fn a_definition_that_was_not_read_is_not_kept() {
    let budget = Arc::new(QueryBudget::new(16 << 10));
    let mut kept = StatementDefinitions::default();
    kept.read("Small", &budget, |paid| loaded("Small", 1, paid))
        .expect("room");
    let before = budget.memory_used();

    let refused = kept.read("Large", &budget, |paid| loaded("Large", 10_000, paid));
    assert!(
        matches!(
            refused,
            Err(ExecutionError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
    let failed = kept.read("Broken", &budget, |paid| {
        paid.grow(100)?;
        Err(ExecutionError::Serialization("unreadable".into()))
    });
    assert!(
        matches!(&failed, Err(ExecutionError::Serialization(why)) if why == "unreadable"),
        "{failed:?}"
    );
    assert_eq!(budget.memory_used(), before);
    assert!(!kept.has_read("Large") && !kept.has_read("Broken"));
    assert!(kept.get("Small").flatten().is_some(), "the others stay");
}

/// What one part of a query read stays paid for by the query once that part
/// is over, for as long as the statement keeps it.
#[test]
fn a_definition_outlives_the_part_that_read_it() {
    let whole = Arc::new(QueryBudget::new(1 << 20));
    let mut kept = StatementDefinitions::default();
    {
        let part = Arc::new(whole.part());
        kept.read("User", &part, |paid| loaded("User", 10, paid))
            .expect("room");
    }
    let held = kept.get("User").flatten().expect("kept").held_bytes();
    assert!(whole.memory_used() >= held, "{held} bytes held");
    drop(kept);
    assert_eq!(whole.memory_used(), 0);
}
