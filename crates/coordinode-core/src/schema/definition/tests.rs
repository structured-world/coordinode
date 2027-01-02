use super::*;

#[test]
fn property_def_builder() {
    let prop = PropertyDef::new("email", PropertyType::String)
        .not_null()
        .with_default(Value::String("unknown@example.com".into()));

    assert_eq!(prop.name, "email");
    assert!(matches!(prop.property_type, PropertyType::String));
    assert!(prop.not_null);
    assert!(prop.default.is_some());
}

/// A type constraint that names a type other than the declared one could
/// only ever hold for null, so the definition refuses it.
#[test]
fn constraint_conflict_refuses_a_type_other_than_the_declared_one() {
    let mut schema = LabelSchema::new_node_id("User");
    schema.add_property(PropertyDef::new("age", PropertyType::Int));
    let conflict = schema
        .constraint_conflict(&constraint(
            "t",
            &["age"],
            ConstraintKind::Type(PropertyType::String),
        ))
        .expect("a STRING constraint on an INT property is refused");
    assert!(conflict.contains("declared INT"), "{conflict}");
    assert_eq!(
        schema.constraint_conflict(&constraint(
            "t",
            &["age"],
            ConstraintKind::Type(PropertyType::Int)
        )),
        None
    );
}

/// A presence constraint on a property a STRICT label never stores could
/// never hold for any node; FLEXIBLE stores it, so it may.
#[test]
fn constraint_conflict_refuses_presence_of_an_undeclared_strict_property() {
    let mut strict = LabelSchema::new_node_id("User");
    strict.set_mode(SchemaMode::Strict);
    assert!(
        strict
            .constraint_conflict(&constraint("n", &["email"], ConstraintKind::NotNull))
            .is_some()
    );
    // Uniqueness of a property that is never stored is vacuous, not broken.
    assert_eq!(
        strict.constraint_conflict(&constraint("u", &["email"], ConstraintKind::Unique)),
        None
    );
    let mut flexible = LabelSchema::new_node_id("User");
    flexible.set_mode(SchemaMode::Flexible);
    assert_eq!(
        flexible.constraint_conflict(&constraint("n", &["email"], ConstraintKind::NotNull)),
        None
    );
}

/// A computed property is evaluated, never stored, so nothing can be
/// required of its stored value.
#[test]
fn constraint_conflict_refuses_a_computed_property() {
    let mut schema = LabelSchema::new_node_id("Doc");
    schema.add_property(PropertyDef::computed(
        "_ttl",
        crate::schema::computed::ComputedSpec::Ttl {
            duration_secs: 60,
            anchor_field: "created".into(),
            scope: crate::schema::computed::TtlScope::Node,
            target_field: None,
        },
    ));
    assert!(
        schema
            .constraint_conflict(&constraint("u", &["_ttl"], ConstraintKind::Unique))
            .is_some()
    );
}

#[test]
fn property_type_display() {
    assert_eq!(PropertyType::String.to_string(), "STRING");
    assert_eq!(PropertyType::Int.to_string(), "INT");
    assert_eq!(
        PropertyType::Vector {
            dimensions: 384,
            metric: VectorMetric::Cosine
        }
        .to_string(),
        "VECTOR(384, Cosine)"
    );
    assert_eq!(
        PropertyType::Array(Box::new(PropertyType::String)).to_string(),
        "ARRAY<STRING>"
    );
}

#[test]
fn label_schema_create() {
    let schema = LabelSchema::new_node_id("User");
    assert_eq!(schema.name, "User");
    assert!(schema.properties.is_empty());
    // Default schema mode is Strict — see SchemaMode::default(). Legacy
    // code returned `false` for the now-removed `strict` field because it
    // defaulted independently of `mode`; with the field gone, `is_strict`
    // is derived from `mode` which defaults to Strict.
    assert!(schema.is_strict());
    assert_eq!(schema.schema_revision, 1);
    // CE default: NodeId placement with single PRIMARY shard key.
    assert!(matches!(schema.placement, PlacementPolicy::NodeId));
    assert_eq!(schema.shard_keys.len(), 1);
    assert_eq!(schema.shard_keys[0].state, ShardKeyState::Primary);
    assert_eq!(schema.shard_keys[0].kind, PlacementKind::NodeId);
}

#[test]
fn label_schema_add_properties() {
    let mut schema = LabelSchema::new_node_id("User");
    schema.add_property(PropertyDef::new("name", PropertyType::String).not_null());
    schema.add_property(PropertyDef::new("age", PropertyType::Int));

    assert_eq!(schema.properties.len(), 2);
    // Property additions mutate the current snapshot but
    // do not bump the schema revision: only `ALTER LABEL` operations
    // affecting placement/shard_keys do.
    assert_eq!(schema.schema_revision, 1);
    assert!(schema.get_property("name").is_some());
    assert!(schema.get_property("name").is_some_and(|p| p.not_null));
}

#[test]
fn label_schema_remove_property() {
    let mut schema = LabelSchema::new_node_id("User");
    schema.add_property(PropertyDef::new("name", PropertyType::String));
    schema.add_property(PropertyDef::new("age", PropertyType::Int));

    let removed = schema.remove_property("age");
    assert!(removed.is_some());
    assert_eq!(schema.properties.len(), 1);
    assert!(schema.get_property("age").is_none());

    // Removing non-existent doesn't increment version
    let v_before = schema.schema_revision;
    assert!(schema.remove_property("nonexistent").is_none());
    assert_eq!(schema.schema_revision, v_before);
}

#[test]
fn label_schema_msgpack_roundtrip() {
    let mut schema = LabelSchema::new_node_id("Movie");
    schema.add_property(PropertyDef::new("title", PropertyType::String).not_null());
    schema.add_property(PropertyDef::new(
        "embedding",
        PropertyType::Vector {
            dimensions: 384,
            metric: VectorMetric::Cosine,
        },
    ));
    schema.add_property(PropertyDef::new(
        "tags",
        PropertyType::Array(Box::new(PropertyType::String)),
    ));
    schema.set_mode(SchemaMode::Strict);

    let bytes = schema.to_msgpack().expect("serialize");
    let restored = LabelSchema::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(schema, restored);
}

#[test]
fn edge_type_schema_create() {
    let schema = EdgeTypeSchema::new("FOLLOWS");
    assert_eq!(schema.name, "FOLLOWS");
    assert!(!schema.temporal);
    assert_eq!(schema.schema_revision, 1);
}

#[test]
fn edge_type_schema_temporal() {
    let mut schema = EdgeTypeSchema::new("WORKS_AT");
    schema.set_temporal(true);
    schema.add_property(PropertyDef::new("valid_from", PropertyType::Timestamp).not_null());
    schema.add_property(PropertyDef::new("valid_to", PropertyType::Timestamp));
    schema.add_property(PropertyDef::new("role", PropertyType::String));

    assert!(schema.temporal);
    assert_eq!(schema.properties.len(), 3);
}

/// Identity resolves once from the declared properties: a temporal type
/// naming no discriminator is start-identified, a named one identifies
/// instances whether the type is temporal or not, and a type naming none
/// that is not temporal is single-edge. The resolved discriminator survives
/// serialization.
#[test]
fn edge_identity_resolves_from_the_declaration() {
    let mut works_at = EdgeTypeSchema::new("WORKS_AT");
    works_at.set_temporal(true);
    works_at.resolve_identity(None).expect("shorthand");
    assert!(works_at.is_start_identified());
    assert_eq!(
        works_at.discriminator(),
        Some(&EdgeDiscriminator {
            column: VALID_FROM.into(),
            value_type: PropertyType::Timestamp,
        })
    );

    for (temporal, value_type) in [
        (false, PropertyType::Blob),
        (true, PropertyType::Blob),
        (false, PropertyType::Binary),
        (true, PropertyType::Binary),
    ] {
        let mut asserts = EdgeTypeSchema::new("ASSERTS");
        asserts.set_temporal(temporal);
        asserts.add_property(PropertyDef::new("key", value_type.clone()).not_null());
        asserts.resolve_identity(Some("key")).expect("explicit");
        assert_eq!(
            asserts
                .discriminator()
                .map(|d| (d.column.as_str(), &d.value_type)),
            Some(("key", &value_type))
        );
        assert!(!asserts.is_start_identified(), "temporal={temporal}");
        let restored =
            EdgeTypeSchema::from_msgpack(&asserts.to_msgpack().expect("encode")).expect("decode");
        assert_eq!(restored, asserts);
    }

    let mut likes = EdgeTypeSchema::new("LIKES");
    likes.resolve_identity(None).expect("single");
    assert_eq!(likes.discriminator(), None);
    assert!(!likes.is_start_identified());
}

/// A discriminator that cannot identify an instance is refused and leaves
/// the schema unresolved: undeclared, nullable, of a type with no single
/// comparable value, computed; and a temporal type's valid_from declared as
/// anything but a timestamp.
#[test]
fn edge_identity_refuses_what_cannot_identify_an_instance() {
    let refused = |schema: &mut EdgeTypeSchema, declared: Option<&str>, why: &str| {
        let error = schema.resolve_identity(declared).expect_err(why);
        assert!(error.contains(why), "{error}");
        assert_eq!(schema.discriminator(), None);
    };
    let mut schema = EdgeTypeSchema::new("E");
    schema.add_property(PropertyDef::new("nullable", PropertyType::String));
    schema.add_property(PropertyDef::new("map", PropertyType::Map).not_null());
    schema.add_property(
        PropertyDef::new("vector", PropertyType::Array(Box::new(PropertyType::Int))).not_null(),
    );
    refused(&mut schema, Some("missing"), "does not declare");
    refused(&mut schema, Some("nullable"), "NOT NULL");
    refused(&mut schema, Some("map"), "is MAP");
    refused(&mut schema, Some("vector"), "is ARRAY<INT>");
    // A computed value is evaluated when read, not stored: nothing to key.
    schema.add_property(
        PropertyDef::computed(
            "_ttl",
            crate::schema::computed::ComputedSpec::Ttl {
                duration_secs: 60,
                anchor_field: "created".into(),
                scope: crate::schema::computed::TtlScope::Node,
                target_field: None,
            },
        )
        .not_null(),
    );
    refused(&mut schema, Some("_ttl"), "is COMPUTED");

    let mut temporal = EdgeTypeSchema::new("T");
    temporal.set_temporal(true);
    temporal.add_property(PropertyDef::new(VALID_FROM, PropertyType::String));
    refused(&mut temporal, None, "TIMESTAMP");

    // An INT start is Unix microseconds, the shared unit: identified by it.
    let mut micros = EdgeTypeSchema::new("M");
    micros.set_temporal(true);
    micros.add_property(PropertyDef::new(VALID_FROM, PropertyType::Int));
    micros.resolve_identity(None).expect("int start");
    assert!(micros.is_start_identified());
}

/// A temporal type's bounds are times whichever property identifies its
/// edges: a BINARY `valid_from` or `valid_to` is refused named as the
/// discriminator, beside an independent one and beside none. A type that is
/// not temporal has no bounds, and there the name is any other property's.
#[test]
fn a_temporal_bound_is_never_binary() {
    let declared = |temporal: bool, bound: &str| {
        let mut schema = EdgeTypeSchema::new("ASSERTS");
        schema.set_temporal(temporal);
        schema.add_property(PropertyDef::new("key", PropertyType::Binary).not_null());
        schema.add_property(PropertyDef::new(bound, PropertyType::Binary).not_null());
        schema
    };
    for bound in ["valid_from", "valid_to"] {
        for discriminator in [Some(bound), Some("key"), None] {
            let mut schema = declared(true, bound);
            let error = schema
                .resolve_identity(discriminator)
                .expect_err("a binary bound");
            assert!(
                error.contains(&format!("'{bound}' is a TIMESTAMP")) && error.contains("BINARY"),
                "{discriminator:?}: {error}"
            );
            assert_eq!(schema.discriminator(), None);
        }
        let mut plain = declared(false, bound);
        plain.resolve_identity(Some(bound)).expect("not a bound");
        assert!(!plain.is_start_identified());
        assert_eq!(
            plain.discriminator().map(|d| &d.value_type),
            Some(&PropertyType::Binary)
        );
    }

    // Beside time bounds, an independent BINARY discriminator stands.
    let mut asserts = declared(true, "source");
    asserts.add_property(PropertyDef::new("valid_from", PropertyType::Timestamp).not_null());
    asserts.add_property(PropertyDef::new("valid_to", PropertyType::Int));
    asserts.resolve_identity(Some("key")).expect("time bounds");
    assert!(!asserts.is_start_identified());
}

/// A resolved identity is checked against the properties as they are now:
/// unchanged ones and the start shorthand pass, declared or not, and any
/// change the identity does not survive is refused.
#[test]
fn a_resolved_identity_is_checked_against_the_declaration_as_it_is() {
    let mut plain = EdgeTypeSchema::new("LIKES");
    plain.check_identity().expect("single");
    plain.set_temporal(true);
    let error = plain.check_identity().expect_err("unresolved");
    assert!(error.contains("never resolved"), "{error}");

    // The shorthand: no start declared, then a nullable one of its type, then
    // one of another time type, which an edge's key was not resolved to.
    plain.resolve_identity(None).expect("shorthand");
    plain.check_identity().expect("undeclared start");
    plain.add_property(PropertyDef::new(VALID_FROM, PropertyType::Timestamp));
    plain.check_identity().expect("nullable start");
    plain.add_property(PropertyDef::new(VALID_FROM, PropertyType::Int));
    let error = plain.check_identity().expect_err("another type");
    assert!(error.contains("another type"), "{error}");

    // No longer temporal, the start is a property like any other.
    let mut untimed = EdgeTypeSchema::new("WORKS_AT");
    untimed.set_temporal(true);
    untimed.resolve_identity(None).expect("shorthand");
    untimed.set_temporal(false);
    let error = untimed.check_identity().expect_err("not declared");
    assert!(error.contains("does not declare"), "{error}");

    let mut asserts = EdgeTypeSchema::new("ASSERTS");
    asserts.set_temporal(true);
    asserts.add_property(PropertyDef::new("key", PropertyType::Binary).not_null());
    asserts.resolve_identity(Some("key")).expect("explicit");
    asserts.check_identity().expect("unchanged");
    let resolved = asserts.clone();
    for (property, why) in [
        (PropertyDef::new("key", PropertyType::Binary), "NOT NULL"),
        (
            PropertyDef::new("key", PropertyType::String).not_null(),
            "another type",
        ),
        (
            PropertyDef::new("valid_to", PropertyType::Binary),
            "'valid_to' is a TIMESTAMP",
        ),
    ] {
        let mut changed = resolved.clone();
        changed.add_property(property);
        let error = changed.check_identity().expect_err(why);
        assert!(error.contains(why), "{error}");
        assert_eq!(changed.discriminator(), resolved.discriminator());
    }
    asserts.remove_property("key");
    let error = asserts.check_identity().expect_err("removed");
    assert!(error.contains("does not declare"), "{error}");
}

/// A BINARY discriminator is held to what every discriminator is: declared,
/// and never null.
#[test]
fn a_nullable_or_undeclared_binary_discriminator_is_refused() {
    let mut schema = EdgeTypeSchema::new("ASSERTS");
    schema.add_property(PropertyDef::new("key", PropertyType::Binary));
    for (named, why) in [("key", "NOT NULL"), ("other", "does not declare")] {
        let error = schema.resolve_identity(Some(named)).expect_err(why);
        assert!(error.contains(why), "{error}");
        assert_eq!(schema.discriminator(), None);
    }
}

#[test]
fn edge_type_schema_msgpack_roundtrip() {
    let mut schema = EdgeTypeSchema::new("KNOWS");
    schema.add_property(
        PropertyDef::new("since", PropertyType::Timestamp)
            .not_null()
            .with_default(Value::Timestamp(0)),
    );
    schema.add_property(
        PropertyDef::new("weight", PropertyType::Float).with_default(Value::Float(1.0)),
    );

    let bytes = schema.to_msgpack().expect("serialize");
    let restored = EdgeTypeSchema::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(schema, restored);
}

fn label_id(raw: u32) -> crate::schema::label_id::LabelId {
    crate::schema::label_id::LabelId::new(raw).expect("nonzero")
}

/// A definition is keyed by its label's identity, so a label dropped and
/// created again under the same name never reuses an old definition's key.
#[test]
fn label_schema_key_encoding() {
    let key = encode_label_schema_key(label_id(7), 1);
    assert_eq!(&key, b"schema:label:7:1");
    assert_ne!(key, encode_label_schema_key(label_id(8), 1));
}

#[test]
fn label_schema_key_includes_version() {
    let v1 = encode_label_schema_key(label_id(7), 1);
    let v2 = encode_label_schema_key(label_id(7), 2);
    assert_ne!(v1, v2, "different versions must produce different keys");
    assert!(
        v1 < v2,
        "version ordering preserved by string-encoded suffix"
    );
}

#[test]
fn label_current_revision_pointer_key_encoding() {
    let key = encode_label_current_revision_key("User");
    assert_eq!(&key, b"schema:current_revision:label:User");
}

#[test]
fn edge_type_schema_key_encoding() {
    let key = encode_edge_type_schema_key("FOLLOWS", 1);
    assert_eq!(&key, b"schema:edge_type:FOLLOWS:1");
}

#[test]
fn edge_type_current_revision_pointer_key_encoding() {
    let key = encode_edge_type_current_revision_key("FOLLOWS");
    assert_eq!(&key, b"schema:current_revision:edge_type:FOLLOWS");
}

#[test]
fn migration_state_key_encoding() {
    let key = encode_migration_state_key("Order", 0x42);
    let mut expected = b"schema:migration_state:Order:".to_vec();
    expected.extend_from_slice(&0x42u64.to_be_bytes());
    assert_eq!(key, expected);
}

#[test]
fn migration_state_keys_sort_by_node_id_within_label() {
    let k_low = encode_migration_state_key("Order", 1);
    let k_high = encode_migration_state_key("Order", 1000);
    assert!(
        k_low < k_high,
        "BE node_id encoding preserves numeric ordering"
    );
}

#[test]
fn migration_state_keys_separated_by_label() {
    let k_order = encode_migration_state_key("Order", 1);
    let k_user = encode_migration_state_key("User", 1);
    // Lexicographic separation: "Order" < "User", so prefix scan by label
    // returns docs grouped per label.
    assert!(k_order < k_user);
}

#[test]
fn chunk_assignments_key_encoding() {
    let key = encode_chunk_assignments_key("Order");
    assert_eq!(&key, b"schema:chunks:Order");
}

#[test]
fn edge_type_schema_default_placement_is_colocate_with_source() {
    let schema = EdgeTypeSchema::new("WORKS_AT");
    assert_eq!(schema.placement, EdgePlacement::ColocateWithSource);
    assert!(!schema.temporal);
    assert_eq!(schema.schema_revision, 1);
}

#[test]
fn migration_state_entry_roundtrips() {
    let entry = MigrationStateEntry {
        current_shard: 1,
        target_shard: 5,
        state: MigrationDocState::Migrating,
        enqueued_at: 1_700_000_000_000,
    };
    let bytes = rmp_serde::to_vec(&entry).expect("encode");
    let decoded: MigrationStateEntry = rmp_serde::from_slice(&bytes).expect("decode");
    assert_eq!(decoded, entry);
}

#[test]
fn label_schema_with_hash_placement_msgpack_roundtrip() {
    // Hash placement carries a property name in the variant payload.
    // Ensure the variant + payload survive msgpack encoding without
    // collapsing to the default NodeId placement.
    let mut schema = LabelSchema::new("User", PlacementPolicy::Hash("tenant_id".to_string()));
    schema.add_property(PropertyDef::new("tenant_id", PropertyType::String).not_null());
    let bytes = schema.to_msgpack().expect("encode");
    let decoded = LabelSchema::from_msgpack(&bytes).expect("decode");
    assert!(matches!(
        decoded.placement,
        PlacementPolicy::Hash(ref p) if p == "tenant_id"
    ));
    assert_eq!(decoded.shard_keys.len(), 1);
    assert_eq!(decoded.shard_keys[0].property, "tenant_id");
    assert_eq!(decoded.shard_keys[0].kind, PlacementKind::Hash);
    assert_eq!(decoded.shard_keys[0].state, ShardKeyState::Primary);
}

#[test]
fn label_schema_with_range_placement_msgpack_roundtrip() {
    let mut schema = LabelSchema::new("Event", PlacementPolicy::Range("occurred_at".to_string()));
    schema.add_property(PropertyDef::new("occurred_at", PropertyType::Timestamp).not_null());
    let bytes = schema.to_msgpack().expect("encode");
    let decoded = LabelSchema::from_msgpack(&bytes).expect("decode");
    assert!(matches!(
        decoded.placement,
        PlacementPolicy::Range(ref p) if p == "occurred_at"
    ));
    assert_eq!(decoded.shard_keys[0].kind, PlacementKind::Range);
}

#[test]
fn edge_type_schema_with_target_colocation_msgpack_roundtrip() {
    let mut schema = EdgeTypeSchema::new("OWNED_BY");
    schema.placement = EdgePlacement::ColocateWithTarget;
    let bytes = schema.to_msgpack().expect("encode");
    let decoded = EdgeTypeSchema::from_msgpack(&bytes).expect("decode");
    assert_eq!(decoded.placement, EdgePlacement::ColocateWithTarget);
}

#[test]
fn edge_type_schema_with_replicated_placement_msgpack_roundtrip() {
    let mut schema = EdgeTypeSchema::new("MENTIONS");
    schema.placement = EdgePlacement::Replicated;
    let bytes = schema.to_msgpack().expect("encode");
    let decoded = EdgeTypeSchema::from_msgpack(&bytes).expect("decode");
    assert_eq!(decoded.placement, EdgePlacement::Replicated);
}

#[test]
fn migration_state_entry_legacy_and_migrated_states_roundtrip() {
    // The enum has three states; existing tests cover Migrating —
    // exercise the other two so all variants are wire-stable.
    for state in [MigrationDocState::Legacy, MigrationDocState::Migrated] {
        let entry = MigrationStateEntry {
            current_shard: 2,
            target_shard: 7,
            state,
            enqueued_at: 1_700_000_000_000,
        };
        let bytes = rmp_serde::to_vec(&entry).expect("encode");
        let decoded: MigrationStateEntry = rmp_serde::from_slice(&bytes).expect("decode");
        assert_eq!(decoded, entry);
    }
}

#[test]
fn property_with_default_value() {
    let prop = PropertyDef::new("status", PropertyType::String)
        .with_default(Value::String("active".into()));
    assert_eq!(prop.default, Some(Value::String("active".into())));
}

#[test]
fn schema_version_stable_across_property_mutations() {
    // Schema revision is bumped only by `ALTER LABEL` operations
    // affecting placement/shard_keys. Property additions and removals
    // mutate the current snapshot in place without bumping it.
    let mut schema = LabelSchema::new_node_id("Test");
    assert_eq!(schema.schema_revision, 1);
    schema.add_property(PropertyDef::new("a", PropertyType::Int));
    assert_eq!(schema.schema_revision, 1);
    schema.add_property(PropertyDef::new("b", PropertyType::String));
    assert_eq!(schema.schema_revision, 1);
    schema.remove_property("a");
    assert_eq!(schema.schema_revision, 1);
}

#[test]
fn schema_mode_default_is_strict() {
    assert_eq!(SchemaMode::default(), SchemaMode::Strict);
    let schema = LabelSchema::new_node_id("Test");
    assert_eq!(schema.mode, SchemaMode::Strict);
}

#[test]
fn schema_mode_properties() {
    assert!(SchemaMode::Strict.rejects_unknown());
    assert!(SchemaMode::Strict.full_interning());
    assert!(SchemaMode::Strict.validates_declared());

    assert!(!SchemaMode::Validated.rejects_unknown());
    assert!(!SchemaMode::Validated.full_interning());
    assert!(SchemaMode::Validated.validates_declared());

    assert!(!SchemaMode::Flexible.rejects_unknown());
    assert!(!SchemaMode::Flexible.full_interning());
    assert!(!SchemaMode::Flexible.validates_declared());
}

#[test]
fn schema_mode_display() {
    assert_eq!(SchemaMode::Strict.to_string(), "STRICT");
    assert_eq!(SchemaMode::Validated.to_string(), "VALIDATED");
    assert_eq!(SchemaMode::Flexible.to_string(), "FLEXIBLE");
}

#[test]
fn set_mode() {
    let mut schema = LabelSchema::new_node_id("Test");
    assert_eq!(schema.mode, SchemaMode::Strict);

    schema.set_mode(SchemaMode::Validated);
    assert_eq!(schema.mode, SchemaMode::Validated);
    assert!(!schema.is_strict());

    schema.set_mode(SchemaMode::Strict);
    assert_eq!(schema.mode, SchemaMode::Strict);
    assert!(schema.is_strict());
}

#[test]
fn schema_mode_msgpack_roundtrip() {
    let mut schema = LabelSchema::new_node_id("Flexible");
    schema.set_mode(SchemaMode::Flexible);
    schema.add_property(PropertyDef::new("name", PropertyType::String));

    let bytes = schema.to_msgpack().expect("serialize");
    let restored = LabelSchema::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(restored.mode, SchemaMode::Flexible);
    assert_eq!(restored.name, "Flexible");
}

// ── COMPUTED properties ───────────────────────────────

#[test]
fn computed_property_def() {
    use crate::schema::computed::{ComputedSpec, DecayFormula};

    let prop = PropertyDef::computed(
        "relevance",
        ComputedSpec::Decay {
            formula: DecayFormula::Linear,
            initial: 1.0,
            target: 0.0,
            duration_secs: 604800,
            anchor_field: "created_at".into(),
        },
    );
    assert!(prop.is_computed());
    assert!(!prop.not_null);
    assert!(prop.default.is_none());
}

#[test]
fn computed_property_display() {
    use crate::schema::computed::{ComputedSpec, DecayFormula};

    let pt = PropertyType::Computed(ComputedSpec::Decay {
        formula: DecayFormula::Exponential { lambda: 0.693 },
        initial: 1.0,
        target: 0.0,
        duration_secs: 86400,
        anchor_field: "created_at".into(),
    });
    let s = format!("{pt}");
    assert!(s.starts_with("COMPUTED("));
}

#[test]
fn schema_with_computed_msgpack_roundtrip() {
    use crate::schema::computed::{ComputedSpec, DecayFormula, TtlScope};

    let mut schema = LabelSchema::new_node_id("Memory");
    schema.add_property(PropertyDef::new("content", PropertyType::String));
    schema.add_property(PropertyDef::new("created_at", PropertyType::Timestamp));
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
    schema.add_property(PropertyDef::computed(
        "_ttl",
        ComputedSpec::Ttl {
            duration_secs: 2592000,
            anchor_field: "created_at".into(),
            scope: TtlScope::Node,
            target_field: None,
        },
    ));

    let bytes = schema.to_msgpack().expect("serialize");
    let restored = LabelSchema::from_msgpack(&bytes).expect("deserialize");

    assert_eq!(restored.name, "Memory");
    assert_eq!(restored.properties.len(), 4);

    let rel = restored.get_property("relevance").expect("relevance prop");
    assert!(rel.is_computed());

    let ttl = restored.get_property("_ttl").expect("_ttl prop");
    assert!(ttl.is_computed());
}

#[test]
fn table_schema_round_trip_with_primary_key_and_layout() {
    let mut schema = LabelSchema::new("Trade", PlacementPolicy::NodeId);
    schema.add_property(PropertyDef::new("trade_id", PropertyType::Int).not_null());
    schema.add_property(PropertyDef::new("symbol", PropertyType::String).not_null());
    schema.make_table(vec!["trade_id".into()]);
    schema.set_storage_layout(StorageLayout::Columnar);

    assert!(schema.is_table());
    assert!(schema.is_columnar());

    let bytes = schema.to_msgpack().expect("serialize");
    let restored = LabelSchema::from_msgpack(&bytes).expect("deserialize");

    let key = ["trade_id".to_string()];
    assert_eq!(restored.table_key(), Some(TableKey::Columns(&key)));
    assert_eq!(restored.storage_layout, StorageLayout::Columnar);
    assert!(restored.is_columnar());
}

/// A table without declared key columns is keyed by row id, and stays a
/// table through a round trip: an empty key list alone would read back as a
/// plain graph label.
#[test]
fn a_table_keyed_by_row_id_round_trips() {
    let mut schema = LabelSchema::new("Event", PlacementPolicy::NodeId);
    schema.make_table(Vec::new());
    assert_eq!(schema.table_key(), Some(TableKey::RowId));

    let bytes = schema.to_msgpack().expect("serialize");
    let restored = LabelSchema::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(restored.table_key(), Some(TableKey::RowId));
    assert!(restored.key_columns().is_empty());
}

#[test]
fn plain_label_is_not_a_table_and_defaults_to_row() {
    let schema = LabelSchema::new("User", PlacementPolicy::NodeId);
    assert!(!schema.is_table());
    assert!(!schema.is_columnar());
    assert_eq!(schema.storage_layout, StorageLayout::Row);
    assert_eq!(schema.table_key(), None);
}

fn constraint(name: &str, properties: &[&str], kind: ConstraintKind) -> NodeConstraint {
    NodeConstraint {
        name: name.to_string(),
        properties: properties.iter().map(ToString::to_string).collect(),
        kind,
        state: ConstraintState::Active,
        scope: None,
    }
}

/// Constraints are part of the stored schema: every kind survives a round
/// trip in order, and the accessors find and remove them by name.
#[test]
fn constraints_round_trip_and_are_found_by_name() {
    let mut schema = LabelSchema::new_node_id("User");
    schema.add_constraint(constraint("u_email", &["email"], ConstraintKind::Unique));
    schema.add_constraint(constraint("u_name", &["name"], ConstraintKind::NotNull));
    schema.add_constraint(constraint(
        "u_key",
        &["first", "last"],
        ConstraintKind::NodeKey,
    ));
    schema.add_constraint(constraint(
        "u_age",
        &["age"],
        ConstraintKind::Type(PropertyType::Int),
    ));

    let bytes = schema.to_msgpack().expect("serialize");
    let mut restored = LabelSchema::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(restored, schema);
    let names: Vec<&str> = restored
        .constraints()
        .iter()
        .map(|c| c.name.as_str())
        .collect();
    assert_eq!(names, ["u_email", "u_name", "u_key", "u_age"]);
    assert_eq!(
        restored.constraint("u_key").map(|c| &c.kind),
        Some(&ConstraintKind::NodeKey)
    );

    let removed = restored.remove_constraint("u_name").expect("present");
    assert_eq!(removed.kind, ConstraintKind::NotNull);
    assert!(restored.constraint("u_name").is_none());
    assert!(restored.remove_constraint("u_name").is_none());

    // A state change survives the round trip too: a validating constraint
    // never reads back as active.
    restored.constraint_mut("u_key").expect("present").state = ConstraintState::Validating;
    let bytes = restored.to_msgpack().expect("serialize");
    let again = LabelSchema::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(
        again.constraint("u_key").map(|c| c.state),
        Some(ConstraintState::Validating)
    );
}

/// A schema stored before labels carried constraints decodes with none:
/// the field is the last one of the record and defaults when absent.
#[test]
fn a_schema_record_without_constraints_decodes_with_none() {
    let mut schema = LabelSchema::new_node_id("User");
    schema.add_property(PropertyDef::new("name", PropertyType::String).not_null());
    schema.add_constraint(constraint("u_name", &["name"], ConstraintKind::NotNull));
    let bytes = schema.to_msgpack().expect("serialize");

    let mut fields = rmpv::decode::read_value(&mut bytes.as_slice())
        .expect("decode as a value")
        .as_array()
        .cloned()
        .expect("a label schema is stored as an array of its fields");
    // The last field: the history layout, which defaults to entity.
    fields.pop();
    let mut without_layout = Vec::new();
    rmpv::encode::write_value(&mut without_layout, &rmpv::Value::Array(fields.clone()))
        .expect("re-encode");
    let restored = LabelSchema::from_msgpack(&without_layout).expect("decode");
    assert_eq!(
        restored.history_layout(),
        crate::graph::node_history::HistoryLayout::Entity
    );
    assert_eq!(restored.constraints(), schema.constraints());
    // Then the implied labels and the kind, which default to a type label
    // implying nothing.
    fields.pop();
    fields.pop();
    let mut without_kind = Vec::new();
    rmpv::encode::write_value(&mut without_kind, &rmpv::Value::Array(fields.clone()))
        .expect("re-encode");
    let restored = LabelSchema::from_msgpack(&without_kind).expect("decode");
    assert_eq!(restored.kind(), LabelKind::Type);
    assert!(restored.implies().is_empty());
    assert_eq!(restored.constraints(), schema.constraints());
    // Then the candidate, then the constraints.
    fields.pop();
    let mut without_candidate = Vec::new();
    rmpv::encode::write_value(&mut without_candidate, &rmpv::Value::Array(fields.clone()))
        .expect("re-encode");
    let restored = LabelSchema::from_msgpack(&without_candidate).expect("decode");
    assert!(restored.candidate().is_none());
    assert_eq!(restored.constraints(), schema.constraints());

    fields.pop();
    let mut older = Vec::new();
    rmpv::encode::write_value(&mut older, &rmpv::Value::Array(fields)).expect("re-encode");
    let restored = LabelSchema::from_msgpack(&older).expect("decode the older record");
    assert!(restored.constraints().is_empty());
    assert!(restored.candidate().is_none());
    assert_eq!(restored.properties, schema.properties);
}

/// A candidate stays beside the facts in force until it is put in force:
/// the schema it would make is the facts swapped, constraints kept, and
/// putting it in force leaves no candidate behind.
#[test]
fn a_candidate_is_put_in_force_in_place_of_the_facts() {
    use crate::index::identity::GenerationId;
    let mut schema = LabelSchema::new_node_id("User");
    schema.set_mode(SchemaMode::Flexible);
    schema.add_constraint(constraint("u_name", &["name"], ConstraintKind::NotNull));
    let mut declared = std::collections::BTreeMap::new();
    declared.insert(
        "name".to_string(),
        PropertyDef::new("name", PropertyType::String),
    );
    schema.set_candidate(super::LabelCandidate {
        properties: declared.clone(),
        mode: SchemaMode::Strict,
        implies: None,
        operation: GenerationId::from_raw(3),
    });
    let bytes = schema.to_msgpack().expect("serialize");
    let restored = LabelSchema::from_msgpack(&bytes).expect("deserialize");
    assert_eq!(restored, schema, "the candidate round-trips");
    assert_eq!(schema.declared_facts(), (&declared, SchemaMode::Strict));

    let would = schema.candidate_schema().expect("a candidate");
    assert_eq!(would.mode, SchemaMode::Strict);
    assert!(would.candidate().is_none());
    assert_eq!(would.constraints(), schema.constraints());
    assert_eq!(schema.mode, SchemaMode::Flexible, "the facts in force stay");

    assert!(schema.activate_candidate());
    assert_eq!(schema.mode, SchemaMode::Strict);
    assert!(schema.candidate().is_none());
    assert!(!schema.activate_candidate());
}

/// A definition is declared by the facts it is published with, its candidate's
/// while they are being proved; what a declaration does not state, the
/// constraints and the revision, tells nothing apart.
#[test]
fn a_definition_is_declared_by_the_facts_last_published() {
    use crate::index::identity::GenerationId;
    let declared = |property: &str, implies: &[&str]| {
        let mut schema = LabelSchema::new_node_id("User");
        schema.set_mode(SchemaMode::Flexible);
        schema.add_property(PropertyDef::new(property, PropertyType::String));
        schema.set_implies(implies.iter().map(|&l| l.into()).collect());
        schema
    };
    let mut current = declared("name", &["Thing"]);
    current.schema_revision = 7;
    current.add_constraint(constraint("u_name", &["name"], ConstraintKind::NotNull));
    assert!(current.is_declared_by(&declared("name", &["Thing"])));
    assert!(!current.is_declared_by(&declared("nick", &["Thing"])));
    assert!(!current.is_declared_by(&declared("name", &[])));
    let mut strict = declared("name", &["Thing"]);
    strict.set_mode(SchemaMode::Strict);
    assert!(!current.is_declared_by(&strict));
    let mut other = declared("name", &["Thing"]);
    other.name = "Role".into();
    assert!(!current.is_declared_by(&other));

    let candidate = |implies| super::LabelCandidate {
        properties: declared("nick", &[]).properties,
        mode: SchemaMode::Flexible,
        implies,
        operation: GenerationId::from_raw(3),
    };
    current.set_candidate(candidate(None));
    assert!(current.is_declared_by(&declared("nick", &["Thing"])));
    assert!(
        !current.is_declared_by(&declared("name", &["Thing"])),
        "the facts in force are being replaced"
    );
    current.set_candidate(candidate(Some(Vec::new())));
    assert!(current.is_declared_by(&declared("nick", &[])));
    assert!(!current.is_declared_by(&declared("nick", &["Thing"])));
}

/// A declaration replacing a definition takes over what it does not state
/// itself, and nothing else.
#[test]
fn a_declaration_takes_over_the_constraints_of_the_definition_it_replaces() {
    let mut earlier = LabelSchema::new_node_id("User");
    earlier.add_property(PropertyDef::new("name", PropertyType::String));
    earlier.add_constraint(constraint("u_name", &["name"], ConstraintKind::NotNull));
    let expected = earlier.clone();
    let mut declared = LabelSchema::new_node_id("User");
    declared.add_property(PropertyDef::new("nick", PropertyType::Int));
    let facts = declared.properties.clone();
    declared.succeed(&mut earlier);
    assert_eq!(declared.constraints(), expected.constraints());
    assert_eq!(declared.placement, expected.placement);
    assert_eq!(declared.shard_keys, expected.shard_keys);
    assert_eq!(declared.properties, facts);
}

/// A definition only settles another's candidate when it is that one with the
/// candidate in force, or without it, the checks proved with it established
/// or gone. One still carrying a candidate, or changing anything besides,
/// does more; without a candidate there is nothing to settle.
#[test]
fn a_definition_only_settles_a_candidate_put_in_force_or_withdrawn() {
    let constraint = |name: &str, kind, state| NodeConstraint {
        name: name.into(),
        properties: vec!["title".into()],
        kind,
        state,
        scope: None,
    };
    let mut plain = LabelSchema::new_node_id("Doc");
    plain.add_property(PropertyDef::new("title", PropertyType::String));
    // Settled by an index build, not with the candidate.
    plain.constraints = vec![constraint(
        "title_unique",
        ConstraintKind::Unique,
        ConstraintState::Validating,
    )];
    let mut earlier = plain.clone();
    earlier.constraints.push(constraint(
        "title_present",
        ConstraintKind::NotNull,
        ConstraintState::Validating,
    ));
    let mut properties = earlier.properties.clone();
    properties.insert(
        "note".into(),
        PropertyDef::new("note", PropertyType::String),
    );
    earlier.set_candidate(super::LabelCandidate {
        properties,
        mode: SchemaMode::Strict,
        implies: Some(vec!["Thing".into()]),
        operation: crate::index::identity::GenerationId::from_raw(4),
    });

    let settles =
        |now: &LabelSchema, earlier: &LabelSchema| now.clone().only_settles(earlier.clone());
    let mut withdrawn = plain.clone();
    withdrawn.schema_revision = earlier.schema_revision + 1;
    assert!(settles(&withdrawn, &earlier));
    let mut kept = withdrawn.clone();
    kept.constraints = earlier.constraints.clone();
    assert!(!settles(&kept, &earlier), "its check left behind");

    let mut activated = earlier.clone();
    activated.activate_candidate();
    activated.schema_revision += 1;
    assert!(
        !settles(&activated, &earlier),
        "a proved check left unestablished"
    );
    activated.constraints[1].state = ConstraintState::Active;
    assert!(settles(&activated, &earlier));

    let mut indexed = activated.clone();
    indexed.constraints[0].state = ConstraintState::Active;
    assert!(!settles(&indexed, &earlier), "an index build as well");
    let mut further = activated.clone();
    further.add_property(PropertyDef::new("due", PropertyType::Int).not_null());
    assert!(!settles(&further, &earlier), "another change as well");
    let mut mixed = withdrawn;
    mixed.constraints = activated.constraints;
    assert!(!settles(&mixed, &earlier), "one outcome's checks alone");
    assert!(!settles(&earlier, &earlier), "nothing decided");
    assert!(!settles(&plain, &plain), "nothing to decide");
}

/// A candidate changing what a type implies keeps the implications in force
/// until it is activated, then replaces them; one leaving them out changes
/// none, and one naming the same set is no change.
#[test]
fn a_candidate_replaces_the_implications_only_when_activated() {
    let mut schema = LabelSchema::new_node_id("Goal");
    schema.set_implies(vec!["Thing".into()]);
    let candidate = |implies: Option<Vec<String>>| super::LabelCandidate {
        properties: std::collections::BTreeMap::new(),
        mode: schema.mode,
        implies,
        operation: crate::index::identity::GenerationId::from_raw(4),
    };

    let mut unchanged = schema.clone();
    unchanged.set_candidate(candidate(None));
    assert!(!unchanged.candidate_changes_implies());
    let mut same = schema.clone();
    same.set_candidate(candidate(Some(vec!["Thing".into()])));
    assert!(!same.candidate_changes_implies());

    schema.set_candidate(candidate(Some(vec!["Work".into(), "Thing".into()])));
    assert!(schema.candidate_changes_implies());
    assert_eq!(schema.implies(), ["Thing"], "in force until activated");
    let would = schema.candidate_schema().expect("a candidate");
    assert_eq!(would.implies(), ["Thing", "Work"], "sorted, as declared");
    let bytes = schema.to_msgpack().expect("serialize");
    assert_eq!(LabelSchema::from_msgpack(&bytes).expect("decode"), schema);

    // Both interpretations' implications are recorded, the shared one as in
    // force; one the candidate drops stays until it is activated.
    let operation = crate::index::identity::GenerationId::from_raw(4);
    let recorded = |schema: &LabelSchema| -> Vec<(String, ImplicationState)> {
        schema
            .implications()
            .into_iter()
            .map(|(label, state)| (label.to_string(), state))
            .collect()
    };
    assert_eq!(
        recorded(&schema),
        [
            ("Thing".to_string(), ImplicationState::Active),
            ("Work".to_string(), ImplicationState::Candidate(operation)),
        ]
    );
    let mut dropping = same.clone();
    dropping.take_candidate();
    dropping.set_candidate(super::LabelCandidate {
        properties: std::collections::BTreeMap::new(),
        mode: dropping.mode,
        implies: Some(Vec::new()),
        operation,
    });
    assert_eq!(
        recorded(&dropping),
        [("Thing".to_string(), ImplicationState::Active)]
    );
    assert!(dropping.activate_candidate());
    assert!(recorded(&dropping).is_empty());

    assert!(schema.activate_candidate());
    assert_eq!(schema.implies(), ["Thing", "Work"]);
    unchanged.activate_candidate();
    assert_eq!(
        unchanged.implies(),
        ["Thing"],
        "a candidate without implies keeps them"
    );
}

/// Replacing the implications hands back those before as they were held, and
/// holds the new ones sorted, each once; none at all replaces them too.
#[test]
fn replaced_implications_are_handed_back() {
    let mut schema = LabelSchema::new_node_id("Goal");
    let list = |names: &[&str]| names.iter().map(|n| (*n).to_string()).collect::<Vec<_>>();
    assert!(
        schema
            .replace_implies(list(&["Work", "Thing", "Work"]))
            .is_empty()
    );
    assert_eq!(schema.implies(), ["Thing", "Work"]);
    assert_eq!(schema.replace_implies(Vec::new()), ["Thing", "Work"]);
    assert!(schema.implies().is_empty());
}

/// The implication facts read from an encoded definition are the full
/// decode's: its kind and implications in force, or with its candidate in
/// force, falling back to those in force for a candidate leaving them as
/// they are and for a definition without one; for a type and an auxiliary
/// label, with properties and constraints skipped.
#[test]
fn the_implication_facts_read_alone_match_the_full_definition() {
    let mut base = LabelSchema::new_node_id("Goal");
    for n in 0..50 {
        base.add_property(PropertyDef::new(format!("p{n}"), PropertyType::String));
    }
    base.set_implies(vec!["Thing".into()]);
    let candidate = |implies: Option<Vec<String>>| super::LabelCandidate {
        properties: std::collections::BTreeMap::new(),
        mode: base.mode,
        implies,
        operation: crate::index::identity::GenerationId::from_raw(4),
    };
    let mut leaving = base.clone();
    leaving.set_candidate(candidate(None));
    let mut changing = base.clone();
    changing.set_candidate(candidate(Some(vec!["Work".into(), "Thing".into()])));
    let mut auxiliary = LabelSchema::new_node_id("Tag");
    auxiliary.kind = LabelKind::Auxiliary;
    // Every field the definition holds is read past, its last one included.
    let mut timed = changing.clone();
    timed.set_history_layout(crate::graph::node_history::HistoryLayout::Time);

    for schema in [base, leaving, changing, auxiliary, timed] {
        let bytes = schema.to_msgpack().expect("encode");
        LabelSchema::implication_facts_bound(&bytes).expect("bound");
        for candidate in [false, true] {
            let full = match candidate {
                true => schema.candidate_schema().unwrap_or_else(|| schema.clone()),
                false => schema.clone(),
            };
            let facts =
                LabelSchema::implication_facts_from_msgpack(&bytes, candidate).expect("facts");
            assert_eq!(facts.kind, full.kind());
            assert_eq!(facts.implies, full.implies(), "{} {candidate}", schema.name);
        }
    }
}

/// What a definition implies under each outcome of its candidate is read from
/// its encoding alone: an implication the candidate keeps has no condition,
/// one it ends or starts names its operation, and a candidate that leaves
/// the implications as they are is told from no candidate.
#[test]
fn the_implications_under_each_outcome_are_read_alone() {
    let operation = crate::index::identity::GenerationId::from_raw(4);
    let read = |candidate: Option<Option<&[&str]>>| {
        let mut schema = LabelSchema::new_node_id("Goal");
        schema.add_property(PropertyDef::new("title", PropertyType::String));
        schema.set_implies(vec!["Old".into(), "Thing".into()]);
        if let Some(implies) = candidate {
            schema.set_candidate(super::LabelCandidate {
                properties: schema.properties.clone(),
                mode: schema.mode,
                implies: implies.map(|names| names.iter().map(ToString::to_string).collect()),
                operation,
            });
        }
        let bytes = schema.to_msgpack().expect("encode");
        let outcomes = LabelSchema::implication_outcomes_from_msgpack(&bytes).expect("outcomes");
        let implied: Vec<_> = outcomes
            .by_outcome()
            .map(|(label, when)| (label.to_string(), when))
            .collect();
        (outcomes.has_candidate(), implied)
    };
    let kept = vec![("Old".to_string(), None), ("Thing".to_string(), None)];
    assert_eq!(read(None), (false, kept.clone()));
    assert_eq!(read(Some(None)), (true, kept));
    assert_eq!(
        read(Some(Some(&["New", "Thing"]))),
        (
            true,
            vec![
                ("Old".to_string(), Some((operation, false))),
                ("Thing".to_string(), None),
                ("New".to_string(), Some((operation, true))),
            ]
        )
    );
    LabelSchema::implication_outcomes_from_msgpack(b"\x01").expect_err("no definition");
}

/// How a label's rows are kept is read alone as the whole definition says it,
/// in every combination, past every other field.
#[test]
fn the_row_facts_read_alone_match_the_full_definition() {
    for temporal in [false, true] {
        for columnar in [false, true] {
            let mut schema = LabelSchema::new_node_id("Goal");
            schema.add_property(PropertyDef::new("title", PropertyType::String));
            schema.set_implies(vec!["Thing".into()]);
            schema.set_temporal(temporal);
            if columnar {
                schema.storage_layout = StorageLayout::Columnar;
            }
            let bytes = schema.to_msgpack().expect("encode");
            let facts = LabelSchema::row_facts_from_msgpack(&bytes).expect("facts");
            let whole = LabelSchema::from_msgpack(&bytes).expect("decode");
            assert_eq!(facts.temporal, whole.temporal);
            assert_eq!(facts.columnar, whole.is_columnar());
            assert_eq!((facts.temporal, facts.columnar), (temporal, columnar));
            let cut = &bytes[..bytes.len() / 2];
            assert!(LabelSchema::row_facts_from_msgpack(cut).is_err(), "cut off");
        }
    }
}

/// The kinds tell apart what each one checks: presence, per-node checking
/// and index ownership.
#[test]
fn constraint_kinds_say_what_they_check() {
    let unique = constraint("a", &["x"], ConstraintKind::Unique);
    let not_null = constraint("b", &["x"], ConstraintKind::NotNull);
    let key = constraint("c", &["x", "y"], ConstraintKind::NodeKey);
    let typed = constraint("d", &["x"], ConstraintKind::Type(PropertyType::String));

    assert!(unique.owns_index() && !unique.checks_each_node() && !unique.requires_presence());
    assert!(!not_null.owns_index() && not_null.checks_each_node() && not_null.requires_presence());
    assert!(key.owns_index() && key.checks_each_node() && key.requires_presence());
    assert!(!typed.owns_index() && typed.checks_each_node() && !typed.requires_presence());

    assert!(not_null.same_requirement(&constraint("other", &["x"], ConstraintKind::NotNull)));
    assert!(!not_null.same_requirement(&constraint("b", &["y"], ConstraintKind::NotNull)));
    assert!(!key.same_requirement(&constraint("c", &["y", "x"], ConstraintKind::NodeKey)));
    assert_eq!(typed.kind.to_string(), "TYPE STRING");
}

#[test]
fn constraint_name_key_encoding() {
    assert_eq!(
        encode_constraint_name_key("user_email"),
        b"schema:constraint:user_email".to_vec()
    );
}

fn owns(
    direction: crate::graph::cardinality::Direction,
    measure: crate::graph::cardinality::CardinalityMeasure,
) -> crate::graph::cardinality::CardinalityDescriptor {
    crate::graph::cardinality::CardinalityDescriptor {
        edge_type: "OWNS".into(),
        direction,
        measure,
        bound: crate::graph::cardinality::CardinalityBound::AtMostOne,
        schema_generation: 1,
    }
}

/// A type declares at most one constraint per direction and measure, both
/// measures may constrain one side, and the declaration survives the
/// definition's encoding into the profile a commit reads.
#[test]
fn cardinality_is_declared_per_direction_and_measure() {
    use crate::graph::cardinality::{CardinalityMeasure as M, Direction as D};

    let mut schema = EdgeTypeSchema::new("OWNS");
    assert_eq!(schema.cardinality_profile(), None, "nothing declared");
    schema
        .declare_cardinality(owns(D::Outgoing, M::EdgeInstances))
        .expect("instances");
    schema
        .declare_cardinality(owns(D::Outgoing, M::DistinctNeighbours))
        .expect("neighbours, on the same side");
    assert!(
        schema
            .declare_cardinality(owns(D::Outgoing, M::EdgeInstances))
            .is_err(),
        "a second constraint over one side and measure"
    );
    let mut other = owns(D::Incoming, M::EdgeInstances);
    other.edge_type = "KNOWS".into();
    assert!(schema.declare_cardinality(other).is_err(), "another type");

    let restored =
        EdgeTypeSchema::from_msgpack(&schema.to_msgpack().expect("encode")).expect("decode");
    assert_eq!(restored.cardinality(), schema.cardinality());
    let profile = restored.cardinality_profile().expect("declared");
    assert!(!profile.discriminated);
    assert_eq!(profile.descriptors.len(), 2);

    assert_eq!(
        schema.withdraw_cardinality(D::Outgoing, M::EdgeInstances),
        Some(owns(D::Outgoing, M::EdgeInstances))
    );
    assert_eq!(
        schema.withdraw_cardinality(D::Outgoing, M::EdgeInstances),
        None
    );
    assert_eq!(schema.cardinality().len(), 1);
}

/// A temporal type's bound holds at every valid-time instant, which a count
/// of its current edges does not decide, so it is refused here.
#[test]
fn a_temporal_type_declares_no_counted_cardinality() {
    use crate::graph::cardinality::{CardinalityMeasure as M, Direction as D};

    let mut schema = EdgeTypeSchema::new("OWNS");
    schema.set_temporal(true);
    schema.resolve_identity(None).expect("start-identified");
    assert!(
        schema
            .declare_cardinality(owns(D::Outgoing, M::EdgeInstances))
            .is_err()
    );
}

/// The identity shape follows the resolved definition: no definition and an
/// undiscriminated one are single-edge, a discriminator makes instances, a
/// temporal type is temporal whatever identifies it.
#[test]
fn the_identity_shape_follows_the_definition() {
    use crate::graph::cardinality::IdentityShape;

    assert_eq!(IdentityShape::of(None), IdentityShape::Single);
    let mut single = EdgeTypeSchema::new("OWNS");
    single.resolve_identity(None).expect("single");
    assert_eq!(IdentityShape::of(Some(&single)), IdentityShape::Single);

    let mut discriminated = EdgeTypeSchema::new("KNOWS");
    discriminated.add_property(PropertyDef::new("context", PropertyType::String).not_null());
    discriminated
        .resolve_identity(Some("context"))
        .expect("discriminated");
    assert_eq!(
        IdentityShape::of(Some(&discriminated)),
        IdentityShape::Discriminated
    );
    assert!(discriminated.cardinality_profile().is_none());

    let mut temporal = EdgeTypeSchema::new("WORKS_AT");
    temporal.set_temporal(true);
    temporal.resolve_identity(None).expect("temporal");
    assert_eq!(IdentityShape::of(Some(&temporal)), IdentityShape::Temporal);
}

/// How the edges of a type are told apart is read alone as the whole
/// definition says it, for every type that can identify one, past every other
/// field; a definition cut off, or identified by a type that cannot, is
/// refused.
#[test]
fn the_identity_read_alone_matches_the_full_definition() {
    use crate::graph::cardinality::{CardinalityMeasure as M, Direction as D};

    let mut constrained = EdgeTypeSchema::new("OWNS");
    constrained.add_property(PropertyDef::new("since", PropertyType::Map));
    constrained
        .declare_cardinality(owns(D::Outgoing, M::EdgeInstances))
        .expect("declared");
    let mut schemas = vec![EdgeTypeSchema::new("OWNS"), constrained];
    for value_type in [
        PropertyType::String,
        PropertyType::Int,
        PropertyType::Float,
        PropertyType::Bool,
        PropertyType::Timestamp,
        PropertyType::Blob,
        PropertyType::Binary,
    ] {
        for temporal in [false, true] {
            let mut schema = EdgeTypeSchema::new("KNOWS");
            schema.set_temporal(temporal);
            schema.add_property(PropertyDef::new("k", value_type.clone()).not_null());
            schema.resolve_identity(Some("k")).expect("identity");
            schemas.push(schema);
        }
    }
    for start in [None, Some(PropertyType::Timestamp), Some(PropertyType::Int)] {
        let mut schema = EdgeTypeSchema::new("WORKS_AT");
        schema.set_temporal(true);
        if let Some(start) = start {
            schema.add_property(PropertyDef::new(VALID_FROM, start));
        }
        schema.resolve_identity(None).expect("by its start");
        schemas.push(schema);
    }
    for schema in &schemas {
        let bytes = schema.to_msgpack().expect("encode");
        let identity = EdgeTypeSchema::identity_from_msgpack(&bytes).expect("identity");
        let whole = EdgeTypeSchema::from_msgpack(&bytes).expect("decode");
        let told_by = whole.discriminator();
        let told_by = told_by.map(|told_by| (told_by.column.as_str(), told_by.value_type.clone()));
        assert_eq!(identity.discriminator, told_by, "{schema:?}");
        assert_eq!(identity.temporal, whole.temporal, "{schema:?}");
        assert_eq!(
            identity.is_start_identified(),
            whole.is_start_identified(),
            "{schema:?}"
        );
        let cut = &bytes[..bytes.len() - 1];
        EdgeTypeSchema::identity_from_msgpack(cut).expect_err("cut off");
    }

    let mut unidentifying = EdgeTypeSchema::new("KNOWS");
    unidentifying.discriminator = Some(EdgeDiscriminator {
        column: "k".into(),
        value_type: PropertyType::Map,
    });
    let bytes = unidentifying.to_msgpack().expect("encode");
    let refused = EdgeTypeSchema::identity_from_msgpack(&bytes).expect_err("a map");
    assert!(refused.to_string().contains("Map"), "{refused}");
}

/// Each record that names a relationship type decodes to that name, and no
/// other catalog record does.
#[test]
fn a_record_names_its_relationship_type() {
    for name in ["KNOWS", "name", "Тип"] {
        for key in [
            encode_edge_type_name_key(name),
            encode_edge_type_schema_key(name, 12),
        ] {
            assert!(key.starts_with(EDGE_TYPE_RECORDS_KEY_PREFIX));
            assert_eq!(decode_edge_type_record_name(&key), Some(name));
        }
    }
    for other in [
        encode_edge_type_current_revision_key("KNOWS"),
        b"schema:edge_type:KNOWS".to_vec(),
        b"schema:edge_type_name:\xff".to_vec(),
        b"schema:edge_types".to_vec(),
    ] {
        assert_eq!(decode_edge_type_record_name(&other), None);
    }
}
