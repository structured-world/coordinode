//! A stored property is judged under the name its id is bound to, and under
//! no other: one whose id has no name is an error of the store.

use std::collections::BTreeMap;

use coordinode_core::graph::intern::{DictionaryError, field_id_key};
use coordinode_core::graph::node::{NodeRecord, encode_node_key};
use coordinode_core::graph::types::Value;
use coordinode_core::index::identity::GenerationId;
use coordinode_core::namespace::NamespaceId;
use coordinode_core::schema::definition::{
    ConstraintKind, ConstraintState, LabelCandidate, LabelSchema, NodeConstraint, PropertyDef,
    PropertyType, SchemaMode,
};

use super::*;
use crate::engine::config::{Durability, EndpointConfig, Media, StorageConfig, Tier};
use crate::engine::test_labels::bind;
use crate::error::StorageError;

/// The name a property without one was once taken to have. A property may
/// really be named so.
const QUESTION: &str = "?";

/// An id some test binds to [`QUESTION`].
const NAMED: u32 = 8;
/// An id nothing binds.
const UNNAMED: u32 = 9;

fn engine() -> (StorageEngine, tempfile::TempDir) {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let config = StorageConfig::with_endpoints(vec![EndpointConfig::new(
        "default",
        dir.path(),
        Media::Hdd,
        Durability::Durable,
        Tier::Warm,
    )]);
    (StorageEngine::open(&config).expect("open"), dir)
}

fn name_property(engine: &StorageEngine, id: u32, name: &str) {
    engine
        .put(Partition::Schema, &field_id_key(id), name.as_bytes())
        .expect("name of the property");
}

/// A node of `labels` holding `value` under the id `field`.
fn record(engine: &StorageEngine, labels: &[&str], field: u32, value: Value) -> NodeRecord {
    let labels = labels.iter().map(|name| bind(engine, name)).collect();
    let mut record = NodeRecord::with_labels(labels);
    record.set(field, value);
    record
}

fn store(engine: &StorageEngine, record: &NodeRecord) {
    engine
        .put(
            Partition::Node,
            &encode_node_key(0, NodeId::from_raw(1)),
            &record.to_msgpack().expect("encode"),
        )
        .expect("node");
}

/// A definition of Doc allowing one property, a text named [`QUESTION`].
fn only_a_question() -> LabelSchema {
    let mut schema = LabelSchema::new_node_id("Doc");
    schema.set_mode(SchemaMode::Strict);
    schema.add_property(PropertyDef::new(QUESTION, PropertyType::String));
    schema
}

fn judged(engine: &StorageEngine, schema: &LabelSchema) -> StorageResult<Option<String>> {
    let nothing_staged = BTreeMap::new();
    let found = first_label_schema_violation(engine, schema, &nothing_staged, None)?;
    Ok(found.map(|violation| violation.reason))
}

fn is_unnamed<T: core::fmt::Debug>(answer: &StorageResult<T>) -> bool {
    matches!(
        answer,
        Err(StorageError::FieldDictionary(DictionaryError::Unbound(
            UNNAMED
        )))
    )
}

/// A STRICT definition declaring a property named as a missing name was shown
/// does not take the value of a property nobody can name for it, wherever the
/// definition is held to stored nodes.
/// Bug prevented: such a definition was put in force over a node holding a
/// property it does not know.
#[test]
fn a_property_without_a_name_is_not_the_one_declared() {
    let (engine, _dir) = engine();
    let schema = only_a_question();
    store(
        &engine,
        &record(&engine, &["Doc"], UNNAMED, Value::String("x".into())),
    );

    let alone = judged(&engine, &schema);
    assert!(is_unnamed(&alone), "{alone:?}");
    let together = label_schema_violations(&engine, std::slice::from_ref(&schema));
    assert!(is_unnamed(&together), "{together:?}");
}

/// A constraint of a label a node carries beside its type is looked up by the
/// name of the property as well: a property without one does not stand in for
/// the one that has to be there.
#[test]
fn a_property_without_a_name_meets_no_constraint_of_a_label_beside_the_type() {
    let (engine, _dir) = engine();
    let mut tag = LabelSchema::new_node_id("Tag");
    tag.set_auxiliary();
    tag.add_constraint(NodeConstraint {
        name: "asked".into(),
        properties: vec![QUESTION.into()],
        kind: ConstraintKind::NotNull,
        state: ConstraintState::Active,
        scope: None,
    });
    store(
        &engine,
        &record(&engine, &["Doc", "Tag"], UNNAMED, Value::Int(1)),
    );
    let answer = judged(&engine, &tag);
    assert!(is_unnamed(&answer), "{answer:?}");

    // The named one does, and another named property does not.
    store(
        &engine,
        &record(&engine, &["Doc", "Tag"], NAMED, Value::Int(1)),
    );
    name_property(&engine, NAMED, QUESTION);
    assert_eq!(judged(&engine, &tag).expect("judge"), None);
    name_property(&engine, NAMED, "other");
    let missing = judged(&engine, &tag).expect("judge");
    assert!(
        missing.as_ref().is_some_and(|why| why.contains("asked")),
        "{missing:?}"
    );
}

/// A node an attempt writes while the definition is being proved is not let
/// in by a property without a name either.
#[test]
fn a_written_property_without_a_name_is_not_admitted() {
    let (engine, _dir) = engine();
    let mut schema = LabelSchema::new_node_id("Doc");
    let goal = only_a_question();
    schema.set_candidate(LabelCandidate {
        properties: goal.properties,
        mode: SchemaMode::Strict,
        implies: None,
        operation: GenerationId::from_raw(7),
    });
    super::tests::store_label_schema(&engine, &schema);
    let claim = Claim::new(
        ClaimScope::LabelSchema {
            namespace: NamespaceId::from_raw(1),
            label: "Doc".into(),
        },
        ClaimPredicate::CandidateAdmits {
            revision: schema.schema_revision,
        },
        1,
    );
    let decided = |field| {
        let written = record(&engine, &["Doc"], field, Value::String("x".into()));
        let points = BTreeMap::from([(
            (Partition::Node, encode_node_key(0, NodeId::from_raw(1))),
            Some(written.to_msgpack().expect("encode")),
        )]);
        evaluate(&engine, &claim, &[], &points, engine.snapshot())
    };
    let unnamed = decided(UNNAMED);
    assert!(is_unnamed(&unnamed), "{unnamed:?}");
    name_property(&engine, NAMED, QUESTION);
    assert_eq!(decided(NAMED).expect("decide"), Verdict::Holds);
}

/// A property really named so is judged by what is declared of it.
#[test]
fn a_property_named_by_a_question_mark_is_one_like_any_other() {
    let (engine, _dir) = engine();
    let schema = only_a_question();
    name_property(&engine, NAMED, QUESTION);

    store(
        &engine,
        &record(&engine, &["Doc"], NAMED, Value::String("x".into())),
    );
    assert_eq!(judged(&engine, &schema).expect("judge"), None);

    store(&engine, &record(&engine, &["Doc"], NAMED, Value::Int(1)));
    let broken = judged(&engine, &schema).expect("judge");
    assert!(
        broken.as_ref().is_some_and(|why| why.contains(QUESTION)),
        "{broken:?}"
    );
}

/// A property kept by its name has no id to be bound: it needs no record of
/// the dictionary and is judged by that name.
#[test]
fn a_property_kept_by_name_needs_no_record_of_its_name() {
    let (engine, _dir) = engine();
    let schema = only_a_question();
    let mut kept = NodeRecord::with_labels(vec![bind(&engine, "Doc")]);
    kept.set_extra(QUESTION, Value::String("x".into()));
    store(&engine, &kept);
    assert_eq!(judged(&engine, &schema).expect("judge"), None);

    kept.set_extra("other", Value::Int(1));
    store(&engine, &kept);
    let broken = judged(&engine, &schema).expect("judge");
    assert!(
        broken.as_ref().is_some_and(|why| why.contains("other")),
        "{broken:?}"
    );
}
