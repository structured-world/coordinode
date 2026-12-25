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

// ---- what an attempt writes ----

/// A staged addition (or removal) of `source -> target`, both sides, as a
/// writer stages it.
fn staged(edge_type: &str, (source, target): (u64, u64), added: bool) -> [(Vec<u8>, AdjOp); 2] {
    let op = |member| {
        if added {
            AdjOp::Add(member)
        } else {
            AdjOp::Remove(member)
        }
    };
    [
        (encode_adj_key_forward(edge_type, node(source)), op(target)),
        (
            coordinode_core::graph::edge::encode_adj_key_reverse(edge_type, node(target)),
            op(source),
        ),
    ]
}

/// The staged record of `source -> target`: `None` deletes it.
fn staged_record(
    points: &mut crate::engine::transaction::WriteBuffer,
    (source, target): (u64, u64),
    properties: Option<&[(u32, Value)]>,
) {
    points.insert(
        (
            Partition::EdgeProp,
            encode_edgeprop_key(KNOWS, node(source), node(target)),
        ),
        properties.map(|properties| encode_edge_props(properties).unwrap()),
    );
}

/// What the writes of `KNOWS` break, and the records the answer rests on.
fn judged(
    engine: &StorageEngine,
    adj: &[(Vec<u8>, AdjOp)],
    points: &crate::engine::transaction::WriteBuffer,
) -> (Option<String>, Vec<Vec<u8>>) {
    let mut written = judge_written(engine, &[KNOWS], adj, points, None).unwrap();
    assert!(written.broken.len() <= 1);
    let broken = written.broken.pop().map(|(edge_type, why)| {
        assert_eq!(edge_type, KNOWS);
        why
    });
    (broken, written.rests_on.records)
}

/// The writes of one attempt are judged by what they leave together: a
/// relationship added without its required property breaks the definition
/// unless a record comes with it, one is stored already, or the attempt
/// removes it again; one that loses its record breaks it unless it goes too.
#[test]
fn written_relationships_are_judged_as_the_attempt_leaves_them() {
    let (engine, _dir) = engine();
    define(&engine, &knows(&[required()]));
    let has = [(W, Value::Int(1))];
    link(&engine, 5, 6, Some(&has));
    let add = |pair| staged(KNOWS, pair, true);
    let remove = |pair| staged(KNOWS, pair, false);
    let none = BTreeMap::new();

    let (broken, _) = judged(&engine, &add((1, 2)), &none);
    let broken = broken.expect("nothing gives it the property");
    assert!(
        broken.starts_with(&format!("{} -> {}: ", node(1), node(2))),
        "{broken}"
    );
    assert!(broken.contains("'w'"), "{broken}");

    let mut points = BTreeMap::new();
    staged_record(&mut points, (1, 2), Some(&has));
    assert_eq!(judged(&engine, &add((1, 2)), &points), (None, vec![]));
    for wrong in [Value::Null, Value::String("text".into())] {
        staged_record(&mut points, (1, 2), Some(&[(W, wrong)]));
        assert!(judged(&engine, &add((1, 2)), &points).0.is_some());
    }

    // Created again over a stored one: it keeps its record, on which the
    // answer then rests.
    let kept = encode_edgeprop_key(KNOWS, node(5), node(6));
    assert_eq!(judged(&engine, &add((5, 6)), &none), (None, vec![kept]));

    // Added and removed, in that order alone.
    let there_and_gone: Vec<_> = [add((1, 2)), remove((1, 2))].concat();
    assert_eq!(judged(&engine, &there_and_gone, &none), (None, vec![]));
    let gone_and_there: Vec<_> = [remove((1, 2)), add((1, 2))].concat();
    assert!(judged(&engine, &gone_and_there, &none).0.is_some());

    // The record alone goes, then the relationship with it: by a removal,
    // or with the whole posting of its source.
    let mut points = BTreeMap::new();
    staged_record(&mut points, (5, 6), None);
    assert!(judged(&engine, &[], &points).0.is_some());
    assert!(judged(&engine, &add((5, 6)), &points).0.is_some());
    assert_eq!(judged(&engine, &remove((5, 6)), &points), (None, vec![]));
    points.insert(
        (Partition::Adj, encode_adj_key_forward(KNOWS, node(5))),
        None,
    );
    assert_eq!(judged(&engine, &[], &points), (None, vec![]));
}

/// Each type is held to its own definition, however many one attempt writes:
/// every one broken is named, once, and the others are not.
#[test]
fn every_type_written_is_held_to_its_own_definition() {
    let (engine, _dir) = engine();
    let names: Vec<String> = (0..20).map(|i| format!("T{i}")).collect();
    let mut adj = Vec::new();
    for (i, name) in names.iter().enumerate() {
        // Every other type requires the property, the rest leave it open.
        let rule = PropertyDef::new("w", PropertyType::Int);
        let mut schema = EdgeTypeSchema::new(name);
        schema.add_property(if i % 2 == 0 { rule.not_null() } else { rule });
        define(&engine, &schema);
        adj.extend(staged(name, (1, 2), true));
        adj.extend(staged(name, (1, 3), true));
    }
    let written: Vec<&str> = names
        .iter()
        .map(String::as_str)
        .chain(["UNKNOWN"])
        .collect();
    let found = judge_written(&engine, &written, &adj, &BTreeMap::new(), None).unwrap();
    let mut broken: Vec<&str> = found.broken.iter().map(|(name, _)| *name).collect();
    broken.sort_unstable_by_key(|name| name[1..].parse::<usize>().unwrap());
    let expected: Vec<&str> = written[..20].iter().copied().step_by(2).collect();
    assert_eq!(broken, expected);
    assert!(found.rests_on.records.is_empty());
}

/// The keys an answer rests on stay paid for after it is given, for as long
/// as they are held, over all the types together; and nothing else does.
#[test]
fn the_records_an_answer_rests_on_stay_paid_for() {
    let (engine, _dir) = engine();
    define(&engine, &knows(&[required()]));
    let mut likes = EdgeTypeSchema::new("LIKES");
    likes.add_property(required());
    define(&engine, &likes);
    let mut adj = Vec::new();
    for target in 1..=500 {
        link(&engine, 1, target, Some(&[(W, Value::Int(1))]));
        engine
            .put(
                Partition::EdgeProp,
                &encode_edgeprop_key("LIKES", node(1), node(target)),
                &encode_edge_props(&[(W, Value::Int(1))]).unwrap(),
            )
            .unwrap();
        adj.extend(staged(KNOWS, (1, target), true));
        adj.extend(staged("LIKES", (1, target), true));
    }
    let within = |limit| {
        let budget = QueryBudget::new(limit);
        let found = judge_written(
            &engine,
            &[KNOWS, "LIKES"],
            &adj,
            &BTreeMap::new(),
            Some(&budget),
        )
        .map(|found| {
            assert!(found.broken.is_empty());
            let held: usize = found
                .rests_on
                .records
                .iter()
                .map(|key| key.len() + RestsOn::SLOT)
                .sum();
            assert_eq!(found.rests_on.records.len(), 1_000);
            assert_eq!(budget.memory_used(), held as u64);
        });
        assert_eq!(budget.memory_used(), 0, "given back with the keys");
        (found, budget.memory_peak())
    };
    let (found, peak) = within(1 << 22);
    found.unwrap();
    assert!(matches!(
        within(peak - 1).0,
        Err(StorageError::Budget(BudgetStop::Memory { .. }))
    ));
}

/// A definition's own memory is paid for before it is decoded, and the list
/// of its rules with it.
#[test]
fn a_check_pays_for_the_definition_it_decodes() {
    let (engine, _dir) = engine();
    let rules: Vec<_> = (0..1_000)
        .map(|i| PropertyDef::new(format!("p{i}"), PropertyType::Int))
        .collect();
    let schema = knows(&rules);
    define(&engine, &schema);
    let mut points = BTreeMap::new();
    staged_record(&mut points, (1, 2), Some(&[(W, Value::Int(1))]));
    let budget = QueryBudget::new(1 << 22);
    judge_written(&engine, &[KNOWS], &[], &points, Some(&budget)).unwrap();
    let held = rules.len() * size_of::<(String, PropertyDef)>();
    assert!(budget.memory_peak() >= held as u64);

    let budget = QueryBudget::new(held as u64 / 2);
    assert!(matches!(
        judge_written(&engine, &[KNOWS], &[], &points, Some(&budget)),
        Err(StorageError::Budget(BudgetStop::Memory { .. }))
    ));
    assert_eq!(budget.memory_used(), 0);
}
