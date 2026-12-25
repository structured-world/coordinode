//! Whether stored relationships and a definition of their type agree.

use std::collections::BTreeMap;

use coordinode_core::budget::{BudgetStop, CHECK_EVERY};
use coordinode_core::graph::edge::{encode_edge_props, encode_edgeprop_key};
use coordinode_core::schema::definition::PropertyType;
use tempfile::TempDir;

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::merge::{encode_add, encode_remove};

const KNOWS: &str = "KNOWS";
/// The id `w` is stored under.
const W: u32 = 7;

fn engine() -> (StorageEngine, TempDir) {
    let dir = TempDir::new().unwrap();
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    let engine = StorageEngine::open(&config).unwrap();
    engine
        .put(
            Partition::Schema,
            &field_name_key("w"),
            &coordinode_core::graph::intern::encode_field_id(W),
        )
        .unwrap();
    (engine, dir)
}

fn node(id: u64) -> NodeId {
    NodeId::from_raw(id)
}

/// Store the relationship `source -> target`, with a record when it has
/// `properties`.
fn link(engine: &StorageEngine, source: u64, target: u64, properties: Option<&[(u32, Value)]>) {
    engine
        .merge(
            Partition::Adj,
            &encode_adj_key_forward(KNOWS, node(source)),
            &encode_add(target),
        )
        .unwrap();
    if let Some(properties) = properties {
        engine
            .put(
                Partition::EdgeProp,
                &encode_edgeprop_key(KNOWS, node(source), node(target)),
                &encode_edge_props(properties).unwrap(),
            )
            .unwrap();
    }
}

fn knows(rules: &[PropertyDef]) -> EdgeTypeSchema {
    let mut schema = EdgeTypeSchema::new(KNOWS);
    for rule in rules {
        schema.add_property(rule.clone());
    }
    schema.resolve_identity(None).unwrap();
    schema
}

/// Put `schema` in force as the schema store does.
fn define(engine: &StorageEngine, schema: &EdgeTypeSchema) {
    engine
        .put(
            Partition::Schema,
            &encode_edge_type_schema_key(&schema.name, schema.schema_revision),
            &schema.to_msgpack().unwrap(),
        )
        .unwrap();
    engine
        .put(
            Partition::Schema,
            &encode_edge_type_current_revision_key(&schema.name),
            &schema.schema_revision.to_be_bytes(),
        )
        .unwrap();
}

fn required() -> PropertyDef {
    PropertyDef::new("w", PropertyType::Int).not_null()
}

/// A required property is asked of every relationship, wherever the one
/// without it stands among those with a record: first, between, last or
/// alone; the refusal names its ends.
#[test]
fn a_required_property_is_asked_of_relationships_without_a_record() {
    let has = [(W, Value::Int(1))];
    for missing in [None, Some((1, 2)), Some((1, 4)), Some((3, 3)), Some((9, 9))] {
        let (engine, _dir) = engine();
        for (source, target) in [(1, 3), (1, 5), (2, 1), (3, 9)] {
            link(&engine, source, target, Some(&has));
        }
        if let Some((source, target)) = missing {
            link(&engine, source, target, None);
        }
        let found = definition_contradiction(&engine, &knows(&[required()]), None).unwrap();
        match missing {
            None => assert_eq!(found, None),
            Some((source, target)) => {
                let ends = format!("{} -> {}", node(source), node(target));
                assert!(
                    found.as_ref().is_some_and(|why| why.contains(&ends)),
                    "{ends}: {found:?}"
                );
            }
        }
    }
}

/// A record breaks a rule by its value, by a null and by lacking a required
/// property; an optional property may be missing or null.
#[test]
fn a_record_is_held_to_each_added_rule() {
    let optional = PropertyDef::new("w", PropertyType::Int);
    let text = Value::String("x".into());
    for (properties, rule, fits) in [
        (vec![(W, Value::Int(1))], required(), true),
        (vec![(W, Value::Null)], required(), false),
        (vec![(W + 1, Value::Int(1))], required(), false),
        (vec![(W, text.clone())], required(), false),
        (vec![(W, text)], optional.clone(), false),
        (vec![(W, Value::Null)], optional.clone(), true),
        (vec![(W + 1, Value::Int(1))], optional, true),
    ] {
        let (engine, _dir) = engine();
        link(&engine, 1, 2, Some(&properties));
        let found =
            definition_contradiction(&engine, &knows(std::slice::from_ref(&rule)), None).unwrap();
        assert_eq!(found.is_none(), fits, "{properties:?} {rule:?}: {found:?}");
    }
}

/// A property no record was ever written with is missing everywhere: an
/// optional one fits, a required one does not.
#[test]
fn a_property_never_written_is_missing() {
    let (engine, _dir) = engine();
    link(&engine, 1, 2, Some(&[(W, Value::Int(1))]));
    let unheard = PropertyDef::new("unheard", PropertyType::Int);
    assert_eq!(
        definition_contradiction(&engine, &knows(std::slice::from_ref(&unheard)), None).unwrap(),
        None
    );
    assert!(
        definition_contradiction(&engine, &knows(&[unheard.not_null()]), None)
            .unwrap()
            .is_some()
    );
}

/// An identity is refused over a relationship stored without it; not over
/// a list its deletions emptied, nor over another type whose name begins the
/// same.
#[test]
fn an_identity_is_held_against_stored_relationships_alone() {
    let mut temporal = EdgeTypeSchema::new(KNOWS);
    temporal.set_temporal(true);
    temporal.resolve_identity(None).unwrap();

    let (engine, _dir) = engine();
    let found = || identity_contradiction(&engine, &temporal, None).unwrap();
    assert_eq!(found(), None);
    engine
        .merge(
            Partition::Adj,
            &encode_adj_key_forward("KNOWS_OF", node(1)),
            &encode_add(2),
        )
        .unwrap();
    assert_eq!(found(), None);
    link(&engine, 1, 2, None);
    assert!(found().is_some_and(|why| why.contains("TEMPORAL")));
    engine
        .merge(
            Partition::Adj,
            &encode_adj_key_forward(KNOWS, node(1)),
            &encode_remove(2),
        )
        .unwrap();
    assert_eq!(found(), None);
}

/// Over a definition in force the identity is its, whatever is stored, and
/// only the rules that differ from its are asked of the data: a relationship
/// that broke one already in force does not refuse a change beside it.
#[test]
fn a_change_is_held_to_what_it_changes() {
    let (engine, _dir) = engine();
    define(&engine, &knows(&[required()]));
    link(&engine, 1, 2, None);

    let note = PropertyDef::new("note", PropertyType::String);
    assert_eq!(
        definition_contradiction(&engine, &knows(&[required(), note.clone()]), None).unwrap(),
        None
    );
    assert!(
        definition_contradiction(&engine, &knows(&[required(), note.not_null()]), None)
            .unwrap()
            .is_some()
    );
    let mut temporal = EdgeTypeSchema::new(KNOWS);
    temporal.set_temporal(true);
    temporal.resolve_identity(None).unwrap();
    assert!(
        identity_contradiction(&engine, &temporal, None)
            .unwrap()
            .is_some_and(|why| why.contains("in force"))
    );
}

/// A property no rule names costs a check nothing, whatever its size and
/// wherever it stands in the record: the same relationships without it take
/// the same memory. One a rule names is paid for before it is decoded: past
/// the budget the check stops with its refusal, and what it took is given
/// back.
#[test]
fn a_check_pays_for_the_properties_its_rules_name() {
    const LARGE: usize = 1 << 20;
    let large = || Value::String("x".repeat(LARGE));
    let stored = |beside: Option<Value>| {
        let (engine, dir) = engine();
        let beside = |field| beside.clone().map(|value| (field, value));
        let before = beside(W - 1).into_iter().chain([(W, Value::Int(1))]);
        let after = [(W, Value::Int(1))].into_iter().chain(beside(W + 1));
        link(&engine, 1, 9, Some(&before.collect::<Vec<_>>()));
        link(&engine, 2, 9, Some(&after.collect::<Vec<_>>()));
        (engine, dir)
    };
    let checked = |engine: &StorageEngine| {
        let budget = QueryBudget::new(LARGE as u64 / 2);
        let found = definition_contradiction(engine, &knows(&[required()]), Some(&budget));
        (found, budget)
    };
    let (small, _small_dir) = stored(None);
    let (engine, _dir) = stored(Some(large()));
    let peak = |engine| {
        let (found, budget) = checked(engine);
        assert_eq!(found.unwrap(), None);
        budget.memory_peak()
    };
    assert_eq!(peak(&engine), peak(&small));

    link(&engine, 3, 9, Some(&[(W, large())]));
    let (found, budget) = checked(&engine);
    assert!(matches!(
        found,
        Err(StorageError::Budget(BudgetStop::Memory { requested, .. }))
            if requested >= LARGE as u64
    ));
    assert_eq!(budget.memory_used(), 0);
}

/// The list of a source's targets is paid for before it is decoded.
#[test]
fn a_check_pays_for_the_targets_it_lists() {
    let (engine, _dir) = engine();
    for target in 1..=5_000 {
        link(&engine, 1, target, None);
    }
    let mut temporal = EdgeTypeSchema::new(KNOWS);
    temporal.set_temporal(true);
    temporal.resolve_identity(None).unwrap();
    let within = |limit| {
        let budget = QueryBudget::new(limit);
        let found = identity_contradiction(&engine, &temporal, Some(&budget));
        assert_eq!(budget.memory_used(), 0);
        (found, budget.memory_peak())
    };
    let (found, peak) = within(1 << 20);
    assert!(found.unwrap().is_some());
    assert!(peak >= 5_000 * size_of::<u64>() as u64, "{peak}");
    assert!(matches!(
        within(peak - 1).0,
        Err(StorageError::Budget(BudgetStop::Memory { .. }))
    ));
}

/// A cancelled statement does not check to the end: over records and over
/// relationships without one, a long check stops on its way. A short one,
/// over before it looks, is not admitted either.
#[test]
fn a_cancelled_check_stops_and_admits_nothing() {
    let has = [(W, Value::Int(1))];
    let optional = PropertyDef::new("w", PropertyType::Int);
    for (rule, count) in [(optional, 3 * CHECK_EVERY), (required(), 3 * CHECK_EVERY)] {
        let (engine, _dir) = engine();
        for source in 1..=count {
            link(&engine, source, 9, Some(&has));
        }
        let budget = QueryBudget::new(1 << 20);
        budget.cancel();
        assert!(matches!(
            definition_contradiction(&engine, &knows(&[rule]), Some(&budget)),
            Err(StorageError::Budget(BudgetStop::Cancelled))
        ));
        assert!(
            budget.work_done() <= CHECK_EVERY + 1,
            "{}",
            budget.work_done()
        );
    }

    let (engine, _dir) = engine();
    link(&engine, 1, 2, Some(&has));
    let schema = knows(&[required()]);
    engine
        .put(
            Partition::Schema,
            &encode_edge_type_schema_key(KNOWS, 1),
            &schema.to_msgpack().unwrap(),
        )
        .unwrap();
    let admits = |budget| admits_stored(&engine, KNOWS, 1, &BTreeMap::new(), Some(budget));
    let budget = QueryBudget::new(1 << 20);
    assert!(matches!(admits(&budget).unwrap(), Verdict::Holds));
    budget.cancel();
    assert!(matches!(
        admits(&budget),
        Err(StorageError::Budget(BudgetStop::Cancelled))
    ));
}

/// Activating a revision nobody wrote is not decided, so it does not commit.
#[test]
fn an_activation_of_a_missing_revision_is_undecidable() {
    let (engine, _dir) = engine();
    assert!(matches!(
        admits_stored(&engine, KNOWS, 1, &BTreeMap::new(), None).unwrap(),
        Verdict::Undecidable
    ));
}

/// A writer's dependence stands on no definition and on one its view held,
/// and falls with one published since, the first or a later one.
#[test]
fn a_definition_published_since_the_view_breaks_the_dependence() {
    let (engine, _dir) = engine();
    let now = |engine: &StorageEngine| engine.snapshot();
    let holds = |seen| {
        matches!(
            unchanged_since(&engine, KNOWS, seen).unwrap(),
            Verdict::Holds
        )
    };
    assert!(holds(now(&engine)));
    for revision in [1, 2] {
        let before = now(&engine);
        let mut schema = knows(&[]);
        schema.schema_revision = revision;
        define(&engine, &schema);
        assert!(!holds(before), "revision {revision}");
        assert!(holds(now(&engine)), "revision {revision}");
    }
}
