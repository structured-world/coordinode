use std::collections::HashMap;

use super::*;
use crate::graph::types::VectorMetric;
use crate::schema::definition::{ConstraintKind, ConstraintState, NodeConstraint, SchemaMode};

/// [`super::validate_properties`] of the properties `props` as a record keeps
/// them, under the ids `field_names` names, against no limit.
fn validate_properties(
    schema: &LabelSchema,
    props: &HashMap<u32, Value>,
    field_names: &HashMap<u32, String>,
) -> Result<(), ValidationError> {
    let named = props
        .iter()
        .map(|(id, v)| Ok::<_, BudgetStop>((field_names[id].as_str(), v)));
    let value_of = |name: &str| {
        let (id, _) = field_names.iter().find(|(_, known)| *known == name)?;
        props.get(id)
    };
    super::validate_properties(schema, named, value_of, None).expect("nothing limits it")
}

fn make_field_names(pairs: &[(&str, u32)]) -> HashMap<u32, String> {
    pairs
        .iter()
        .map(|&(name, id)| (id, name.to_string()))
        .collect()
}

fn user_schema() -> LabelSchema {
    let mut schema = LabelSchema::new_node_id("User");
    schema.add_property(PropertyDef::new("name", PropertyType::String).not_null());
    schema.add_property(PropertyDef::new("age", PropertyType::Int));
    schema.add_property(
        PropertyDef::new("status", PropertyType::String)
            .with_default(Value::String("active".into())),
    );
    schema
}

#[test]
fn valid_properties() {
    let schema = user_schema();
    let field_names = make_field_names(&[("name", 1), ("age", 2)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("Alice".into()));
    props.insert(2, Value::Int(30));

    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

#[test]
fn type_mismatch() {
    let schema = user_schema();
    let field_names = make_field_names(&[("name", 1), ("age", 2)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("Alice".into()));
    props.insert(2, Value::String("not an int".into())); // age should be INT

    let error = validate_properties(&schema, &props, &field_names).expect_err("should fail");
    assert_eq!(
        error,
        ValidationError::TypeMismatch {
            property: "age".into(),
            expected: "INT".into(),
            got: "STRING".into(),
        }
    );
}

#[test]
fn not_null_violation_missing() {
    let schema = user_schema();
    let field_names = make_field_names(&[("age", 2)]); // name not provided
    let mut props = HashMap::new();
    props.insert(2, Value::Int(30));

    let error = validate_properties(&schema, &props, &field_names).expect_err("should fail");
    let missing = ValidationError::NotNullViolation {
        property: "name".into(),
    };
    assert_eq!(error, missing);
}

#[test]
fn not_null_violation_explicit_null() {
    let schema = user_schema();
    let field_names = make_field_names(&[("name", 1)]);
    let mut props = HashMap::new();
    props.insert(1, Value::Null); // name is NOT NULL but set to null

    let error = validate_properties(&schema, &props, &field_names).expect_err("should fail");
    let null = ValidationError::NotNullViolation {
        property: "name".into(),
    };
    assert_eq!(error, null);
}

#[test]
fn not_null_with_default_not_required() {
    // "status" has NOT NULL=false and a default, so missing is OK
    let schema = user_schema();
    let field_names = make_field_names(&[("name", 1)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("Alice".into()));

    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

#[test]
fn vector_dims_match() {
    let mut schema = LabelSchema::new_node_id("Movie");
    schema.add_property(PropertyDef::new(
        "embedding",
        PropertyType::Vector {
            dimensions: 3,
            metric: VectorMetric::Cosine,
        },
    ));

    let field_names = make_field_names(&[("embedding", 1)]);
    let mut props = HashMap::new();
    props.insert(1, Value::Vector(vec![0.1, 0.2, 0.3]));

    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

#[test]
fn vector_dims_mismatch() {
    let mut schema = LabelSchema::new_node_id("Movie");
    schema.add_property(PropertyDef::new(
        "embedding",
        PropertyType::Vector {
            dimensions: 384,
            metric: VectorMetric::Cosine,
        },
    ));

    let field_names = make_field_names(&[("embedding", 1)]);
    let mut props = HashMap::new();
    props.insert(1, Value::Vector(vec![0.1, 0.2, 0.3])); // 3 != 384

    let error = validate_properties(&schema, &props, &field_names).expect_err("should fail");
    assert!(matches!(
        error,
        ValidationError::VectorDimsMismatch {
            expected: 384,
            got: 3,
            ..
        }
    ));
}

#[test]
fn array_homogeneous() {
    let mut schema = LabelSchema::new_node_id("User");
    schema.add_property(PropertyDef::new(
        "tags",
        PropertyType::Array(Box::new(PropertyType::String)),
    ));

    let field_names = make_field_names(&[("tags", 1)]);
    let mut props = HashMap::new();
    props.insert(
        1,
        Value::Array(vec![
            Value::String("rust".into()),
            Value::String("graph".into()),
        ]),
    );

    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

#[test]
fn array_not_homogeneous() {
    let mut schema = LabelSchema::new_node_id("User");
    schema.add_property(PropertyDef::new(
        "tags",
        PropertyType::Array(Box::new(PropertyType::String)),
    ));

    let field_names = make_field_names(&[("tags", 1)]);
    let mut props = HashMap::new();
    props.insert(
        1,
        Value::Array(vec![
            Value::String("rust".into()),
            Value::Int(42), // wrong type
        ]),
    );

    let error = validate_properties(&schema, &props, &field_names).expect_err("should fail");
    assert!(matches!(error, ValidationError::ArrayNotHomogeneous { .. }));
}

#[test]
fn array_nulls_allowed() {
    let mut schema = LabelSchema::new_node_id("User");
    schema.add_property(PropertyDef::new(
        "tags",
        PropertyType::Array(Box::new(PropertyType::String)),
    ));

    let field_names = make_field_names(&[("tags", 1)]);
    let mut props = HashMap::new();
    props.insert(
        1,
        Value::Array(vec![Value::String("rust".into()), Value::Null]),
    );

    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

#[test]
fn strict_mode_rejects_unknown() {
    let mut schema = user_schema();
    schema.set_mode(SchemaMode::Strict);

    let field_names = make_field_names(&[("name", 1), ("unknown_field", 99)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("Alice".into()));
    props.insert(99, Value::String("surprise".into()));

    let error = validate_properties(&schema, &props, &field_names).expect_err("should fail");
    let unknown = ValidationError::UnknownProperty {
        property: "unknown_field".into(),
        label: "User".into(),
    };
    assert_eq!(error, unknown);
}

#[test]
fn validated_mode_allows_unknown() {
    let mut schema = user_schema();
    schema.set_mode(SchemaMode::Validated);

    let field_names = make_field_names(&[("name", 1), ("extra", 99)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("Alice".into()));
    props.insert(99, Value::String("extra data".into()));

    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

#[test]
fn null_value_passes_type_check() {
    let schema = user_schema();
    let field_names = make_field_names(&[("name", 1), ("age", 2)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("Alice".into()));
    props.insert(2, Value::Null); // age allows null

    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

/// Of a node broken in two ways the property it has is told before the one it
/// lacks, and once that is mended the other is.
#[test]
fn what_a_node_has_is_told_before_what_it_lacks() {
    let schema = user_schema();
    let field_names = make_field_names(&[("age", 2)]); // name missing + age wrong type
    let mut props = HashMap::new();
    props.insert(2, Value::String("wrong".into()));

    let error = validate_properties(&schema, &props, &field_names).expect_err("age");
    assert!(matches!(error, ValidationError::TypeMismatch { property, .. } if property == "age"));
    props.insert(2, Value::Int(30));
    let error = validate_properties(&schema, &props, &field_names).expect_err("name");
    assert!(matches!(error, ValidationError::NotNullViolation { property } if property == "name"));
}

/// A list of unordered members is compared as an ordered copy, which the
/// budget is asked for before it is made and has back afterwards. Bug
/// prevented: a stored list copied for a statement past its limit.
#[test]
fn a_check_of_a_node_pays_for_the_members_it_compares() {
    let mut tags = PropertyDef::new("tags", PropertyType::Array(Box::new(PropertyType::String)));
    tags.unordered = vec![Vec::new()];
    let list = |last: &str| {
        let texts = ["a", "b", last].map(|text| Value::String(text.repeat(1_000)));
        Value::Array(texts.to_vec())
    };
    let needed = members_check_bytes(&list("c"), &tags);
    let mut schema = LabelSchema::new_node_id("User");
    schema.add_property(tags);
    let judged = |value: &Value, limit: u64| {
        let budget = QueryBudget::new(limit);
        let judged = super::validate_properties(
            &schema,
            core::iter::once(Ok(("tags", value))),
            |name| (name == "tags").then_some(value),
            Some(&budget),
        );
        assert_eq!(budget.memory_used(), 0, "all of it is given back");
        judged
    };
    assert_eq!(judged(&list("c"), needed), Ok(Ok(())));
    let repeated = judged(&list("a"), needed).expect("room to compare");
    assert!(
        matches!(&repeated, Err(ValidationError::DuplicateMember { .. })),
        "{repeated:?}"
    );
    let refused = judged(&list("c"), needed - 1);
    assert!(
        matches!(&refused, Err(BudgetStop::Memory { requested, .. }) if *requested == needed),
        "{refused:?}"
    );
}

#[test]
fn validation_error_display() {
    let err = ValidationError::TypeMismatch {
        property: "age".to_string(),
        expected: "INT".to_string(),
        got: "STRING".to_string(),
    };
    assert_eq!(
        err.to_string(),
        "type mismatch for 'age': expected INT, got STRING"
    );
}

#[test]
fn document_type_matches() {
    let mut schema = LabelSchema::new_node_id("Config");
    schema.add_property(PropertyDef::new("data", PropertyType::Document));

    let field_names = make_field_names(&[("data", 1)]);
    let mut props = HashMap::new();
    props.insert(
        1,
        Value::Document(rmpv::Value::Map(vec![(
            rmpv::Value::String("key".into()),
            rmpv::Value::String("value".into()),
        )])),
    );

    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

#[test]
fn document_type_mismatch() {
    let mut schema = LabelSchema::new_node_id("Config");
    schema.add_property(PropertyDef::new("data", PropertyType::Document));

    let field_names = make_field_names(&[("data", 1)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("not a document".into()));

    let error = validate_properties(&schema, &props, &field_names).expect_err("should fail");
    assert!(matches!(
        error,
        ValidationError::TypeMismatch {
            ref expected,
            ref got,
            ..
        } if expected == "DOCUMENT" && got == "STRING"
    ));
}

#[test]
fn document_size_limit_rejected() {
    let mut schema = LabelSchema::new_node_id("Config");
    schema.add_property(PropertyDef::new("data", PropertyType::Document));

    let field_names = make_field_names(&[("data", 1)]);

    // Create a document that exceeds 4MB by using a large binary blob
    let large_binary = vec![0xABu8; 5 * 1024 * 1024]; // 5MB
    let large_doc = rmpv::Value::Map(vec![(
        rmpv::Value::String("payload".into()),
        rmpv::Value::Binary(large_binary),
    )]);

    let mut props = HashMap::new();
    props.insert(1, Value::Document(large_doc));

    let error = validate_properties(&schema, &props, &field_names).expect_err("should fail");
    assert!(matches!(error, ValidationError::DocumentTooLarge { .. }));
}

#[test]
fn document_null_valid() {
    let mut schema = LabelSchema::new_node_id("Config");
    schema.add_property(PropertyDef::new("data", PropertyType::Document));

    let field_names = make_field_names(&[("data", 1)]);
    let mut props = HashMap::new();
    props.insert(1, Value::Null); // null is valid for any type

    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

#[test]
fn document_size_error_display() {
    let err = ValidationError::DocumentTooLarge {
        property: "config".to_string(),
        max_bytes: 4_194_304,
        got_bytes: 5_000_000,
    };
    assert!(err.to_string().contains("config"));
    assert!(err.to_string().contains("5000000"));
}

// --- SchemaMode validation tests ---

#[test]
fn validated_mode_accepts_unknown_properties() {
    let mut schema = LabelSchema::new_node_id("Device");
    schema.set_mode(SchemaMode::Validated);
    schema.add_property(PropertyDef::new("name", PropertyType::String));

    let field_names = make_field_names(&[("name", 1), ("custom_field", 2)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("sensor".into()));
    props.insert(2, Value::String("undeclared value".into()));

    // VALIDATED: undeclared accepted without validation
    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

#[test]
fn validated_mode_still_validates_declared() {
    let mut schema = LabelSchema::new_node_id("Device");
    schema.set_mode(SchemaMode::Validated);
    schema.add_property(PropertyDef::new("age", PropertyType::Int));

    let field_names = make_field_names(&[("age", 1)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("not an int".into()));

    // VALIDATED: declared properties still validated
    let error = validate_properties(&schema, &props, &field_names).expect_err("should fail");
    assert!(matches!(error, ValidationError::TypeMismatch { .. }));
}

#[test]
fn flexible_mode_accepts_all() {
    let mut schema = LabelSchema::new_node_id("Raw");
    schema.set_mode(SchemaMode::Flexible);

    let field_names = make_field_names(&[("anything", 1), ("whatever", 2)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("hello".into()));
    props.insert(2, Value::Int(42));

    // FLEXIBLE: all properties accepted, no validation
    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

#[test]
fn flexible_mode_skips_type_validation_for_declared() {
    let mut schema = LabelSchema::new_node_id("Raw");
    schema.set_mode(SchemaMode::Flexible);
    schema.add_property(PropertyDef::new("count", PropertyType::Int));

    let field_names = make_field_names(&[("count", 1)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("not int but flexible doesn't care".into()));

    // FLEXIBLE: even declared properties NOT validated
    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

#[test]
fn strict_mode_rejects_unknown_via_schema_mode() {
    let mut schema = LabelSchema::new_node_id("User");
    schema.set_mode(SchemaMode::Strict);
    schema.add_property(PropertyDef::new("name", PropertyType::String));

    let field_names = make_field_names(&[("name", 1), ("extra", 2)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("Alice".into()));
    props.insert(2, Value::String("undeclared".into()));

    let error = validate_properties(&schema, &props, &field_names).expect_err("should fail");
    assert!(
        matches!(&error, ValidationError::UnknownProperty { property, .. } if property == "extra"),
        "{error:?}"
    );
}

#[test]
fn computed_property_rejects_set() {
    use crate::schema::computed::{ComputedSpec, DecayFormula};

    let mut schema = LabelSchema::new_node_id("Memory");
    schema.set_mode(SchemaMode::Strict);
    schema.add_property(PropertyDef::new("content", PropertyType::String));
    schema.add_property(PropertyDef::computed(
        "relevance",
        ComputedSpec::Decay {
            formula: DecayFormula::Linear,
            initial: 1.0,
            target: 0.0,
            duration_secs: 604800,
            anchor_field: "created_at".into(),
        },
    ));

    let field_names = make_field_names(&[("content", 1), ("relevance", 2)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("hello".into()));
    props.insert(2, Value::Float(0.5)); // attempting to SET computed field

    let error = validate_properties(&schema, &props, &field_names).expect_err("should fail");
    assert!(
        matches!(&error, ValidationError::ComputedReadOnly { property } if property == "relevance"),
        "{error:?}"
    );
}

#[test]
fn computed_property_error_display() {
    let err = ValidationError::ComputedReadOnly {
        property: "relevance".into(),
    };
    let msg = err.to_string();
    assert!(msg.contains("COMPUTED"));
    assert!(msg.contains("relevance"));
    assert!(msg.contains("read-only"));
}

fn flexible_with(constraints: &[(&str, &[&str], ConstraintKind)]) -> LabelSchema {
    let mut schema = LabelSchema::new_node_id("Log");
    schema.set_mode(SchemaMode::Flexible);
    for (name, properties, kind) in constraints {
        schema.add_constraint(NodeConstraint {
            name: (*name).to_string(),
            properties: properties.iter().map(ToString::to_string).collect(),
            kind: kind.clone(),
            state: ConstraintState::Active,
            scope: None,
        });
    }
    schema
}

fn lookup<'a>(pairs: &'a [(&'a str, Value)]) -> impl Fn(&str) -> Option<Value> + 'a {
    move |name| {
        pairs
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| v.clone())
    }
}

/// Presence constraints hold on a flexible label, whose properties the
/// schema never declared: missing and null are both refused.
#[test]
fn presence_constraints_hold_without_declarations() {
    let schema = flexible_with(&[("log_at", &["at"], ConstraintKind::NotNull)]);
    assert!(check_node_constraints(&schema, lookup(&[("at", Value::Int(1))])).is_ok());
    for missing in [&[][..], &[("at", Value::Null)][..]] {
        let err = check_node_constraints(&schema, lookup(missing)).expect_err("missing");
        assert_eq!(
            err,
            ValidationError::ConstraintViolation {
                constraint: "log_at".into(),
                kind: ConstraintKind::NotNull,
                property: "at".into(),
            }
        );
    }
}

/// A node key names the first of its properties that is missing.
#[test]
fn node_key_names_the_missing_property() {
    let schema = flexible_with(&[("k", &["a", "b"], ConstraintKind::NodeKey)]);
    let err =
        check_node_constraints(&schema, lookup(&[("a", Value::Int(1))])).expect_err("b missing");
    assert!(
        matches!(&err, ValidationError::ConstraintViolation { property, .. } if property == "b"),
        "{err:?}"
    );
    assert!(
        check_node_constraints(
            &schema,
            lookup(&[("a", Value::Int(1)), ("b", Value::Int(2))])
        )
        .is_ok()
    );
}

/// A type constraint checks a present value only, and a value of a close
/// but different type is still another type.
#[test]
fn type_constraint_checks_present_values_only() {
    let schema = flexible_with(&[("qty", &["qty"], ConstraintKind::Type(PropertyType::Int))]);
    assert!(check_node_constraints(&schema, lookup(&[])).is_ok());
    assert!(check_node_constraints(&schema, lookup(&[("qty", Value::Null)])).is_ok());
    assert!(check_node_constraints(&schema, lookup(&[("qty", Value::Int(3))])).is_ok());
    let err = check_node_constraints(&schema, lookup(&[("qty", Value::Float(3.0))]))
        .expect_err("float is not int");
    assert_eq!(
        err.to_string(),
        "constraint `qty` violated: 'qty' must be of type INT"
    );
}

/// Uniqueness is decided across nodes by the constraint's index; one node on
/// its own cannot break it.
#[test]
fn uniqueness_is_not_checked_per_node() {
    let schema = flexible_with(&[("u", &["email"], ConstraintKind::Unique)]);
    assert!(check_node_constraints(&schema, lookup(&[])).is_ok());
}

/// The scan that enables a schema revision reports constraint violations
/// in every mode, on properties outside the declarations.
#[test]
fn validate_properties_reports_constraints_in_flexible_mode() {
    let schema = flexible_with(&[("log_at", &["at"], ConstraintKind::NotNull)]);
    let field_names = make_field_names(&[("msg", 1), ("at", 2)]);
    let mut props = HashMap::new();
    props.insert(1, Value::String("x".into()));
    let error = validate_properties(&schema, &props, &field_names).expect_err("at missing");
    assert!(
        matches!(&error, ValidationError::ConstraintViolation { constraint, .. } if constraint == "log_at"),
        "{error:?}"
    );
    props.insert(2, Value::Int(1));
    assert!(validate_properties(&schema, &props, &field_names).is_ok());
}

/// A MAP property takes a map in either form it reaches a write in: the
/// map itself, or the document a map is stored as. A document that holds
/// no map, or a map under a key that is no string, is not a MAP.
#[test]
fn a_map_property_takes_a_map_in_its_stored_form() {
    let def = PropertyDef::new("meta", PropertyType::Map);
    let map = Value::Map(std::collections::BTreeMap::from([(
        "a".to_string(),
        Value::Int(1),
    )]));
    assert!(validate_one("meta", &map, &def).is_ok());
    assert!(validate_one("meta", &map.clone().map_to_document(), &def).is_ok());

    let list = Value::Document(rmpv::Value::Array(vec![rmpv::Value::from(1)]));
    assert!(matches!(
        validate_one("meta", &list, &def),
        Err(ValidationError::TypeMismatch { .. })
    ));
    let keyed_by_number = Value::Document(rmpv::Value::Map(vec![(
        rmpv::Value::from(1),
        rmpv::Value::from(1),
    )]));
    assert!(matches!(
        validate_one("meta", &keyed_by_number, &def),
        Err(ValidationError::TypeMismatch { .. })
    ));
}

/// A map equals the document it is stored as, whatever order the document
/// holds its fields in, nested maps included; a different field, a missing
/// one or a list in another order does not.
#[test]
fn a_map_equals_its_stored_document_in_any_field_order() {
    use std::collections::BTreeMap;
    let inner = Value::Map(BTreeMap::from([
        ("x".to_string(), Value::Int(1)),
        ("y".to_string(), Value::Int(2)),
    ]));
    let map = Value::Map(BTreeMap::from([
        ("a".to_string(), inner),
        (
            "b".to_string(),
            Value::Array(vec![Value::Int(1), Value::Int(2)]),
        ),
    ]));
    let s = |text: &str| rmpv::Value::from(text);
    let document = |list: Vec<rmpv::Value>, y: i64| {
        Value::Document(rmpv::Value::Map(vec![
            (s("b"), rmpv::Value::Array(list)),
            (
                s("a"),
                rmpv::Value::Map(vec![
                    (s("y"), rmpv::Value::from(y)),
                    (s("x"), rmpv::Value::from(1)),
                ]),
            ),
        ]))
    };
    let in_order = vec![rmpv::Value::from(1), rmpv::Value::from(2)];
    let reversed = vec![rmpv::Value::from(2), rmpv::Value::from(1)];
    assert!(map.same_value(&document(in_order.clone(), 2)));
    assert!(document(in_order.clone(), 2).same_value(&map));
    assert!(
        !map.same_value(&document(in_order, 3)),
        "another field value"
    );
    assert!(
        !map.same_value(&document(reversed, 2)),
        "a list keeps its order"
    );
    assert!(!map.same_value(&Value::Document(rmpv::Value::Map(Vec::new()))));
}

/// A check of declared lists says what it copies before it copies it; a
/// definition that declares none, and a value that has none, take nothing.
/// The copy of a list of texts is the list and its texts, and its order is
/// found in no more room than that.
#[test]
fn a_check_of_members_tells_the_memory_it_takes() {
    let plain = PropertyDef::new("tags", PropertyType::Array(Box::new(PropertyType::String)));
    let mut declared = plain.clone();
    declared.unordered = vec![Vec::new()];
    let texts: Vec<Value> = (0..100)
        .map(|at| Value::String(format!("{at:0>1000}")))
        .collect();
    let list = Value::Array(texts);
    assert_eq!(members_check_bytes(&list, &plain), 0);
    assert_eq!(members_check_bytes(&Value::Int(1), &declared), 0);
    let copy = list.rmpv_bytes();
    assert!(copy > 100 * 1_000);
    assert_eq!(members_check_bytes(&list, &declared), 3 * copy);
    let document = Value::Document(list.to_rmpv());
    assert_eq!(members_check_bytes(&document, &declared), 2 * copy);
}

/// The size a document is limited by is that of its encoding.
#[test]
fn the_size_of_a_document_is_that_of_its_encoding() {
    let document = Value::Map([("k".to_string(), Value::Int(300))].into()).to_rmpv();
    let mut encoded = Vec::new();
    rmpv::encode::write_value(&mut encoded, &document).expect("encode");
    let size = Value::Document(document).document_serialized_size();
    assert_eq!(size, Some(encoded.len()));
}
