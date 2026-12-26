//! What a dump holds of the definitions it names.

use coordinode_core::budget::{BudgetStop, QueryBudget};

use super::DumpedDefinitions;

const POINTER: &[u8] = b"schema:current_revision:edge_type:KNOWS";
const BODY: &[u8] = b"schema:edge_type:KNOWS:7";

/// A body answers for the record naming it on either side of it; another
/// revision, an empty record and a record of no definition do not.
#[test]
fn a_definition_is_held_only_by_its_own_body() {
    let budget = QueryBudget::new(1 << 20);
    let missing = |records: &[(&[u8], &[u8])], pointer_first: bool| {
        let mut dumped = DumpedDefinitions::new(&budget);
        if pointer_first {
            dumped.current(POINTER.to_vec(), BODY.to_vec()).unwrap();
        }
        for (key, value) in records {
            dumped.record(key.to_vec(), value).unwrap();
        }
        if !pointer_first {
            dumped.current(POINTER.to_vec(), BODY.to_vec()).unwrap();
        }
        dumped.whole().err()
    };
    for pointer_first in [true, false] {
        assert_eq!(missing(&[(BODY, b"x")], pointer_first), None);
        for other in [
            (BODY, b"".as_slice()),
            (b"schema:edge_type:KNOWS:8", b"x"),
            (b"schema:edge_type_name:KNOWS:7", b"x"),
        ] {
            assert_eq!(
                missing(&[other], pointer_first).as_deref(),
                Some(POINTER),
                "{other:?}"
            );
        }
    }
    assert_eq!(budget.memory_used(), 0, "all returned");
}

/// The labels a dump binds are found by name whatever order it lists them
/// in, are paid for while they are held, and are refused past the limit.
#[test]
fn the_labels_of_a_dump_are_found_by_name_within_the_budget() {
    use coordinode_core::schema::label_id::LabelId;
    let id = |raw| LabelId::new(raw).unwrap();
    let budget = QueryBudget::new(4096);
    let mut dumped = DumpedDefinitions::new(&budget);
    for (name, raw) in [("Thing", 9), ("Base", 3), ("Task", 5)] {
        dumped.label(name, id(raw)).unwrap();
    }
    let labels = dumped.whole().map_err(drop).unwrap();
    for (name, raw) in [("Base", Some(3)), ("Task", Some(5)), ("Thing", Some(9))] {
        assert_eq!(labels.id(name).map(LabelId::get), raw);
    }
    assert_eq!(labels.id("Other"), None);
    assert!(budget.memory_used() > 0);
    drop(labels);
    assert_eq!(budget.memory_used(), 0);

    let mut dumped = DumpedDefinitions::new(&budget);
    let refused = (1..).find_map(|raw| dumped.label(&format!("L{raw}"), id(raw)).err());
    assert!(
        matches!(refused, Some(BudgetStop::Memory { .. })),
        "{refused:?}"
    );
}

/// The keys are paid for as they are kept, and refused past the limit.
#[test]
fn the_keys_of_definitions_stay_within_the_budget() {
    let budget = QueryBudget::new(4096);
    let mut dumped = DumpedDefinitions::new(&budget);
    let mut keys = 0u64;
    let refused = loop {
        let key = format!("schema:edge_type:T:{keys}").into_bytes();
        match dumped.record(key, b"x") {
            Ok(()) => keys += 1,
            Err(stop) => break stop,
        }
    };
    assert!(matches!(refused, BudgetStop::Memory { .. }), "{refused:?}");
    assert!(keys > 16, "{keys}");
    assert!(budget.memory_peak() <= 4096);
}
