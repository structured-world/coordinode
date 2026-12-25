//! Schema management over gRPC: label and edge type definitions, and the
//! named constraints over them.
//!
//! A definition carries type facts only. Constraints are separate objects
//! that go through the same catalog and admission as `CREATE CONSTRAINT` and
//! `DROP CONSTRAINT` in a query.

use core::time::Duration;
use std::collections::HashSet;
use std::sync::Arc;

// no-std: spin::RwLock (drop-in).
use parking_lot::RwLock;

use tonic::{Request, Response, Status};

use coordinode_core::graph::types::VectorMetric;
use coordinode_core::schema::computed::{ComputedSpec, DecayFormula, TtlScope};
use coordinode_core::schema::definition::{
    ConstraintKind, ConstraintState, EdgeTypeSchema, LabelKind, LabelSchema, MAX_ARRAY_NESTING,
    PropertyDef, PropertyType, SchemaMode,
};
use coordinode_embed::{
    AdmittedRun, CatalogObject, ConstraintDeclaration, Database, Disposition, EdgeTypeDeclaration,
    Intent, LabelConstraint, LabelDeclaration, MAX_SCHEMA_PACKAGE_DECLARATIONS, PackageConstraint,
    PublishedObject, Readiness, SchemaPackage, StatementCalls,
};
use coordinode_query::index::definition::PartialFilter;
use coordinode_query::index::{BuildPhase, BuildState, BuildStatus, GenerationId};

use crate::proto::v1::query::DistanceMetric;
use crate::proto::v2::graph as schema;
use crate::services::cypher::{db_error_to_status, proto_to_value, value_to_proto_pub};
use crate::services::error_details::{Reason, catalog_object_status, invalid_field};

/// The largest vector a property may declare.
const MAX_VECTOR_DIMENSIONS: u32 = 65_536;

/// The engine type a wire type names. `field` is the request path of the
/// type, for the refusal. Arrays are unwrapped in a loop and counted against
/// [`MAX_ARRAY_NESTING`] before the base type is read: no recursion, and no
/// type past the bound is built.
fn property_type_from_proto(
    field: &str,
    t: Option<&schema::PropertyType>,
) -> Result<PropertyType, Status> {
    use schema::property_type::Type;
    let mut field = field.to_owned();
    let mut t = t;
    let mut depth = 0;
    while let Some(Type::Array(a)) = t.and_then(|t| t.r#type.as_ref()) {
        if depth == MAX_ARRAY_NESTING {
            return Err(invalid_field(
                field,
                format!("arrays nest at most {MAX_ARRAY_NESTING} deep"),
            ));
        }
        depth += 1;
        field.push_str(".array.element");
        t = a.element.as_deref();
    }
    let base = base_type_from_proto(&field, t)?;
    Ok(PropertyType::in_arrays(base, depth))
}

/// The engine type a wire type that is not an array names.
fn base_type_from_proto(
    field: &str,
    t: Option<&schema::PropertyType>,
) -> Result<PropertyType, Status> {
    use schema::property_type::Type;
    let Some(kind) = t.and_then(|t| t.r#type.as_ref()) else {
        return Err(invalid_field(field, "a property type is required"));
    };
    match kind {
        Type::Scalar(s) => {
            use schema::ScalarType as S;
            let Ok(scalar) = S::try_from(*s) else {
                return Err(invalid_field(field, format!("unknown scalar type {s}")));
            };
            Ok(match scalar {
                S::Unspecified => {
                    return Err(invalid_field(field, "the scalar type is unspecified"));
                }
                S::String => PropertyType::String,
                S::Int64 => PropertyType::Int,
                S::Float64 => PropertyType::Float,
                S::Bool => PropertyType::Bool,
                S::Timestamp => PropertyType::Timestamp,
                S::Blob => PropertyType::Blob,
                S::Binary => PropertyType::Binary,
                S::Map => PropertyType::Map,
                S::Geo => PropertyType::Geo,
                S::Document => PropertyType::Document,
            })
        }
        Type::Vector(v) => {
            if v.dimensions > MAX_VECTOR_DIMENSIONS {
                return Err(invalid_field(
                    format!("{field}.vector.dimensions"),
                    format!("at most {MAX_VECTOR_DIMENSIONS} dimensions"),
                ));
            }
            let Ok(metric) = DistanceMetric::try_from(v.metric) else {
                return Err(invalid_field(
                    format!("{field}.vector.metric"),
                    format!("unknown metric {}", v.metric),
                ));
            };
            let metric = match metric {
                DistanceMetric::Unspecified | DistanceMetric::Cosine => VectorMetric::Cosine,
                DistanceMetric::L2 => VectorMetric::L2,
                DistanceMetric::Dot => VectorMetric::DotProduct,
                DistanceMetric::L1 => VectorMetric::L1,
            };
            Ok(PropertyType::Vector {
                dimensions: v.dimensions,
                metric,
            })
        }
        // The caller unwraps every array before reading the base.
        Type::Array(_) => Err(invalid_field(field, "an array is not a base type")),
    }
}

/// The wire form of a stored property type. Computed properties are listed
/// apart and never reach here.
fn property_type_to_proto(t: &PropertyType) -> schema::PropertyType {
    use schema::property_type::Type;
    let scalar = |s: schema::ScalarType| Type::Scalar(s as i32);
    let kind = match t {
        PropertyType::String => scalar(schema::ScalarType::String),
        PropertyType::Int => scalar(schema::ScalarType::Int64),
        PropertyType::Float => scalar(schema::ScalarType::Float64),
        PropertyType::Bool => scalar(schema::ScalarType::Bool),
        PropertyType::Timestamp => scalar(schema::ScalarType::Timestamp),
        PropertyType::Blob => scalar(schema::ScalarType::Blob),
        PropertyType::Binary => scalar(schema::ScalarType::Binary),
        PropertyType::Map => scalar(schema::ScalarType::Map),
        PropertyType::Geo => scalar(schema::ScalarType::Geo),
        PropertyType::Document => scalar(schema::ScalarType::Document),
        PropertyType::Vector { dimensions, metric } => Type::Vector(schema::VectorType {
            dimensions: *dimensions,
            metric: match metric {
                VectorMetric::Cosine => DistanceMetric::Cosine,
                VectorMetric::L2 => DistanceMetric::L2,
                VectorMetric::DotProduct => DistanceMetric::Dot,
                VectorMetric::L1 => DistanceMetric::L1,
            } as i32,
        }),
        PropertyType::Array(element) => Type::Array(Box::new(schema::ArrayType {
            element: Some(Box::new(property_type_to_proto(element))),
        })),
        // A computed property is listed apart; never a stored type.
        PropertyType::Computed(_) => scalar(schema::ScalarType::Unspecified),
    };
    schema::PropertyType { r#type: Some(kind) }
}

/// The stored properties a request declares, refusing a nameless or repeated
/// one. `field` is the request path of the list.
fn properties_from_proto(
    field: &str,
    properties: &[schema::PropertyDefinition],
    names: &mut HashSet<String>,
) -> Result<Vec<PropertyDef>, Status> {
    let mut out = Vec::with_capacity(properties.len());
    for (i, p) in properties.iter().enumerate() {
        let at = format!("{field}[{i}]");
        if p.name.is_empty() {
            return Err(invalid_field(format!("{at}.name"), "a name is required"));
        }
        if !names.insert(p.name.clone()) {
            return Err(invalid_field(
                format!("{at}.name"),
                format!("property `{}` is declared twice", p.name),
            ));
        }
        let property_type = property_type_from_proto(&format!("{at}.type"), p.r#type.as_ref())?;
        let mut def = PropertyDef::new(&p.name, property_type);
        if p.required {
            def = def.not_null();
        }
        if let Some(default) = &p.default_value {
            let value = proto_to_value(default)
                .map_err(|problem| invalid_field(format!("{at}.default_value"), problem))?;
            def = def.with_default(value);
        }
        out.push(def);
    }
    Ok(out)
}

fn property_to_proto(p: &PropertyDef) -> schema::PropertyDefinition {
    schema::PropertyDefinition {
        name: p.name.clone(),
        r#type: Some(property_type_to_proto(&p.property_type)),
        required: p.not_null,
        default_value: p.default.as_ref().map(value_to_proto_pub),
    }
}

/// The engine form of a wire computed property. `field` is its request path.
fn computed_from_proto(
    field: &str,
    def: &schema::ComputedPropertyDefinition,
) -> Result<ComputedSpec, Status> {
    use schema::{ComputedType, DecayFormulaType, TtlScopeType};

    let formula = match DecayFormulaType::try_from(def.formula_type) {
        Ok(DecayFormulaType::Unspecified | DecayFormulaType::Linear) => DecayFormula::Linear,
        Ok(DecayFormulaType::Exponential) => DecayFormula::Exponential { lambda: def.lambda },
        Ok(DecayFormulaType::PowerLaw) => DecayFormula::PowerLaw {
            tau: def.tau,
            alpha: def.alpha,
        },
        Ok(DecayFormulaType::Step) => DecayFormula::Step,
        Err(_) => {
            return Err(invalid_field(
                format!("{field}.formula_type"),
                format!("unknown decay formula {}", def.formula_type),
            ));
        }
    };
    if def.anchor_field.is_empty() {
        return Err(invalid_field(
            format!("{field}.anchor_field"),
            "an anchor property is required",
        ));
    }
    if def.duration_secs == 0 {
        return Err(invalid_field(
            format!("{field}.duration_secs"),
            "the duration must be greater than 0",
        ));
    }
    let anchor_field = def.anchor_field.clone();
    match ComputedType::try_from(def.computed_type) {
        Ok(ComputedType::Ttl) => {
            let scope = match TtlScopeType::try_from(def.scope) {
                Ok(TtlScopeType::Unspecified | TtlScopeType::Node) => TtlScope::Node,
                Ok(TtlScopeType::Field) => TtlScope::Field,
                Ok(TtlScopeType::Subtree) => TtlScope::Subtree,
                Err(_) => {
                    return Err(invalid_field(
                        format!("{field}.scope"),
                        format!("unknown TTL scope {}", def.scope),
                    ));
                }
            };
            Ok(ComputedSpec::Ttl {
                duration_secs: def.duration_secs,
                anchor_field,
                scope,
                target_field: (!def.target_field.is_empty()).then(|| def.target_field.clone()),
            })
        }
        Ok(ComputedType::Decay) => Ok(ComputedSpec::Decay {
            formula,
            initial: def.initial,
            target: def.target,
            duration_secs: def.duration_secs,
            anchor_field,
        }),
        Ok(ComputedType::VectorDecay) => Ok(ComputedSpec::VectorDecay {
            formula,
            duration_secs: def.duration_secs,
            anchor_field,
        }),
        Ok(ComputedType::Unspecified) => Err(invalid_field(
            format!("{field}.computed_type"),
            "the computed type is unspecified",
        )),
        Err(_) => Err(invalid_field(
            format!("{field}.computed_type"),
            format!("unknown computed type {}", def.computed_type),
        )),
    }
}

fn computed_to_proto(name: &str, spec: &ComputedSpec) -> schema::ComputedPropertyDefinition {
    let mut def = schema::ComputedPropertyDefinition {
        name: name.to_string(),
        ..Default::default()
    };
    match spec {
        ComputedSpec::Ttl {
            duration_secs,
            anchor_field,
            scope,
            target_field,
        } => {
            def.computed_type = schema::ComputedType::Ttl as i32;
            def.duration_secs = *duration_secs;
            def.anchor_field = anchor_field.clone();
            def.scope = match scope {
                TtlScope::Field => schema::TtlScopeType::Field,
                TtlScope::Subtree => schema::TtlScopeType::Subtree,
                TtlScope::Node => schema::TtlScopeType::Node,
            } as i32;
            def.target_field = target_field.clone().unwrap_or_default();
        }
        ComputedSpec::Decay {
            formula,
            initial,
            target,
            duration_secs,
            anchor_field,
        } => {
            def.computed_type = schema::ComputedType::Decay as i32;
            def.duration_secs = *duration_secs;
            def.anchor_field = anchor_field.clone();
            def.initial = *initial;
            def.target = *target;
            set_formula(&mut def, formula);
        }
        ComputedSpec::VectorDecay {
            formula,
            duration_secs,
            anchor_field,
        } => {
            def.computed_type = schema::ComputedType::VectorDecay as i32;
            def.duration_secs = *duration_secs;
            def.anchor_field = anchor_field.clone();
            set_formula(&mut def, formula);
        }
    }
    def
}

fn set_formula(def: &mut schema::ComputedPropertyDefinition, formula: &DecayFormula) {
    use schema::DecayFormulaType as F;
    let wire = match formula {
        DecayFormula::Linear => F::Linear,
        DecayFormula::Exponential { lambda } => {
            def.lambda = *lambda;
            F::Exponential
        }
        DecayFormula::PowerLaw { tau, alpha } => {
            def.tau = *tau;
            def.alpha = *alpha;
            F::PowerLaw
        }
        DecayFormula::Step => F::Step,
    };
    def.formula_type = wire as i32;
}

fn schema_mode_from_proto(field: &str, v: i32) -> Result<SchemaMode, Status> {
    use schema::SchemaMode as M;
    match M::try_from(v) {
        Ok(M::Unspecified | M::Strict) => Ok(SchemaMode::Strict),
        Ok(M::Validated) => Ok(SchemaMode::Validated),
        Ok(M::Flexible) => Ok(SchemaMode::Flexible),
        Err(_) => Err(invalid_field(field, format!("unknown schema mode {v}"))),
    }
}

/// The request path of `field` under `at`, the path of the message holding
/// it (empty for a top-level request).
fn path(at: &str, field: &str) -> String {
    if at.is_empty() {
        field.to_string()
    } else {
        format!("{at}.{field}")
    }
}

/// The fields a label declaration carries, in CreateLabelRequest and in a
/// PublishSchema label alike.
struct LabelFields<'a> {
    name: &'a str,
    properties: &'a [schema::PropertyDefinition],
    computed_properties: &'a [schema::ComputedPropertyDefinition],
    schema_mode: i32,
    temporal: bool,
    kind: i32,
    implies: &'a [String],
}

/// The label definition a message declares: the shared reading of
/// CreateLabelRequest and of a PublishSchema label. `at` is the message's
/// request path.
fn label_from_proto(at: &str, fields: LabelFields<'_>) -> Result<LabelSchema, Status> {
    let LabelFields {
        name,
        properties,
        computed_properties,
        schema_mode,
        temporal,
        kind,
        implies,
    } = fields;
    if name.is_empty() {
        return Err(invalid_field(path(at, "name"), "a label name is required"));
    }
    let mut definition = LabelSchema::new_node_id(name);
    definition.set_mode(schema_mode_from_proto(
        &path(at, "schema_mode"),
        schema_mode,
    )?);
    definition.set_temporal(temporal);
    match schema::LabelKind::try_from(kind) {
        Ok(schema::LabelKind::Unspecified | schema::LabelKind::Type) => {}
        Ok(schema::LabelKind::Auxiliary) => definition.set_auxiliary(),
        Err(_) => {
            return Err(invalid_field(
                path(at, "kind"),
                format!("unknown label kind {kind}"),
            ));
        }
    }
    if let Some(at_empty) = implies.iter().position(String::is_empty) {
        return Err(invalid_field(
            path(at, &format!("implies[{at_empty}]")),
            "a label name is required",
        ));
    }
    definition.set_implies(implies.to_vec());
    let mut names = HashSet::new();
    for p in properties_from_proto(&path(at, "properties"), properties, &mut names)? {
        definition.add_property(p);
    }
    for (i, cp) in computed_properties.iter().enumerate() {
        let field = path(at, &format!("computed_properties[{i}]"));
        if cp.name.is_empty() {
            return Err(invalid_field(format!("{field}.name"), "a name is required"));
        }
        if !names.insert(cp.name.clone()) {
            return Err(invalid_field(
                format!("{field}.name"),
                format!("property `{}` is declared twice", cp.name),
            ));
        }
        definition.add_property(PropertyDef::computed(
            &cp.name,
            computed_from_proto(&field, cp)?,
        ));
    }
    Ok(definition)
}

/// The edge type definition a message declares: the shared reading of
/// CreateEdgeTypeRequest and of a PublishSchema edge type.
fn edge_type_from_proto(
    at: &str,
    name: &str,
    properties: &[schema::PropertyDefinition],
    temporal: bool,
    discriminator: &str,
) -> Result<EdgeTypeSchema, Status> {
    if name.is_empty() {
        return Err(invalid_field(
            path(at, "name"),
            "an edge type name is required",
        ));
    }
    let mut definition = EdgeTypeSchema::new(name);
    definition.set_temporal(temporal);
    for p in properties_from_proto(&path(at, "properties"), properties, &mut HashSet::new())? {
        definition.add_property(p);
    }
    definition
        .resolve_identity(Some(discriminator).filter(|d| !d.is_empty()))
        .map_err(|why| invalid_field(path(at, "discriminator"), why))?;
    Ok(definition)
}

fn schema_mode_to_proto(mode: SchemaMode) -> i32 {
    let wire = match mode {
        SchemaMode::Strict => schema::SchemaMode::Strict,
        SchemaMode::Validated => schema::SchemaMode::Validated,
        SchemaMode::Flexible => schema::SchemaMode::Flexible,
    };
    wire as i32
}

/// The stored and the computed properties of `properties`, in wire form.
fn properties_to_proto(
    properties: &std::collections::BTreeMap<String, PropertyDef>,
) -> (
    Vec<schema::PropertyDefinition>,
    Vec<schema::ComputedPropertyDefinition>,
) {
    let mut stored = Vec::new();
    let mut computed = Vec::new();
    for p in properties.values() {
        match &p.property_type {
            PropertyType::Computed(spec) => computed.push(computed_to_proto(&p.name, spec)),
            _ => stored.push(property_to_proto(p)),
        }
    }
    (stored, computed)
}

fn label_to_proto(s: &LabelSchema) -> schema::Label {
    let (properties, computed_properties) = properties_to_proto(&s.properties);
    schema::Label {
        name: s.name.clone(),
        declared: true,
        properties,
        computed_properties,
        schema_mode: schema_mode_to_proto(s.mode),
        temporal: s.temporal,
        schema_revision: s.schema_revision,
        candidate: s.candidate().map(|c| {
            let (properties, computed_properties) = properties_to_proto(&c.properties);
            schema::LabelCandidate {
                properties,
                computed_properties,
                schema_mode: schema_mode_to_proto(c.mode),
                operation: c.operation.as_raw(),
                implies: c
                    .implies
                    .as_ref()
                    .map(|labels| schema::LabelCandidateImplies {
                        labels: labels.clone(),
                    }),
            }
        }),
        kind: label_kind_to_proto(s.kind()),
        implies: s.implies().to_vec(),
    }
}

fn label_kind_to_proto(kind: LabelKind) -> i32 {
    let wire = match kind {
        LabelKind::Type => schema::LabelKind::Type,
        LabelKind::Auxiliary => schema::LabelKind::Auxiliary,
    };
    wire as i32
}

fn edge_type_to_proto(s: &EdgeTypeSchema) -> schema::EdgeType {
    schema::EdgeType {
        name: s.name.clone(),
        declared: true,
        properties: s.properties.values().map(property_to_proto).collect(),
        temporal: s.temporal,
        schema_revision: s.schema_revision,
        discriminator: s
            .discriminator()
            .map(|d| d.column.clone())
            .unwrap_or_default(),
    }
}

/// An index build as the wire shows it.
fn build_to_proto(status: &BuildStatus) -> schema::IndexBuild {
    use schema::{IndexBuildPhase as P, IndexBuildState as S};
    let state = match status.record.as_ref().map(|r| &r.state) {
        Some(BuildState::Accepted) => S::Accepted,
        // A build a member runs for itself keeps no record.
        Some(BuildState::Running { .. }) | None => S::Running,
        Some(BuildState::Published) => S::Published,
        Some(BuildState::Failed { .. }) => S::Failed,
        Some(BuildState::Cancelled) => S::Cancelled,
    };
    let phase = match status.phase {
        None => P::Unspecified,
        Some(BuildPhase::AwaitingSeat) => P::AwaitingSeat,
        Some(BuildPhase::AwaitingOlderTransactions) => P::AwaitingOlderTransactions,
        Some(BuildPhase::Indexing { .. }) => P::Indexing,
    };
    let index = status.index.as_ref();
    schema::IndexBuild {
        operation: status.generation.as_raw(),
        index: index.and_then(|i| i.name.clone()).unwrap_or_default(),
        label: index.map(|i| i.label.clone()).unwrap_or_default(),
        state: state as i32,
        phase: phase as i32,
        indexed: status.indexed().unwrap_or(0),
        failure: status.failure().unwrap_or_default().to_string(),
        rename_property: status
            .record
            .as_ref()
            .and_then(|r| r.on_duplicate.as_ref())
            .map(|r| r.property.clone())
            .unwrap_or_default(),
        repaired: status.record.as_ref().map_or(0, |r| r.repaired),
    }
}

/// `NOT_FOUND` for an index build operation no build has.
fn unknown_build(operation: GenerationId) -> Status {
    let operation = operation.as_raw().to_string();
    catalog_object_status(
        tonic::Code::NotFound,
        format!("no index build has operation {operation}"),
        Reason::CatalogObjectNotFound,
        "index_build",
        &operation,
    )
}

/// The wait a request names, refusing a negative one.
fn wait_from_proto(
    field: &str,
    wait: Option<prost_types::Duration>,
) -> Result<Option<Duration>, Status> {
    wait.map(|w| {
        Duration::try_from(w).map_err(|_| invalid_field(field, "a wait is a non-negative duration"))
    })
    .transpose()
}

/// The build operation a request names. Operation 0 is a real build, so an
/// absent field is refused rather than read as it.
fn operation_from_proto(operation: Option<u64>) -> Result<GenerationId, Status> {
    operation
        .map(GenerationId::from_raw)
        .ok_or_else(|| invalid_field("operation", "an operation is required"))
}

/// A constraint's scope as the wire shows it.
fn scope_to_proto(scope: &PartialFilter) -> schema::ConstraintScope {
    use schema::constraint_scope::Test;
    let (property, test) = match scope {
        PartialFilter::PropertyEquals { property, value } => {
            (property, Test::EqualsString(value.clone()))
        }
        PartialFilter::PropertyEqualsInt { property, value } => (property, Test::EqualsInt(*value)),
        PartialFilter::PropertyEqualsBool { property, value } => {
            (property, Test::EqualsBool(*value))
        }
        PartialFilter::PropertyExists { property } => (property, Test::Present(())),
    };
    schema::ConstraintScope {
        property: property.clone(),
        test: Some(test),
    }
}

/// The scope a message declares, refusing one without a property or a test.
/// `at` is the message's request path.
fn scope_from_proto(
    at: &str,
    scope: Option<schema::ConstraintScope>,
) -> Result<Option<PartialFilter>, Status> {
    use schema::constraint_scope::Test;
    let Some(scope) = scope else {
        return Ok(None);
    };
    if scope.property.is_empty() {
        return Err(invalid_field(
            path(at, "scope.property"),
            "a property is required",
        ));
    }
    let property = scope.property;
    Ok(Some(match scope.test {
        Some(Test::EqualsString(value)) => PartialFilter::PropertyEquals { property, value },
        Some(Test::EqualsInt(value)) => PartialFilter::PropertyEqualsInt { property, value },
        Some(Test::EqualsBool(value)) => PartialFilter::PropertyEqualsBool { property, value },
        Some(Test::Present(())) => PartialFilter::PropertyExists { property },
        None => return Err(invalid_field(path(at, "scope.test"), "a test is required")),
    }))
}

fn constraint_to_proto(c: &LabelConstraint, build: Option<&BuildStatus>) -> schema::Constraint {
    use schema::ConstraintKind as K;
    let (kind, property_type) = match &c.constraint.kind {
        ConstraintKind::Unique => (K::Unique, None),
        ConstraintKind::NotNull => (K::NotNull, None),
        ConstraintKind::NodeKey => (K::NodeKey, None),
        ConstraintKind::Type(t) => (K::PropertyType, Some(property_type_to_proto(t))),
    };
    schema::Constraint {
        name: c.constraint.name.clone(),
        target: Some(schema::constraint::Target::Label(c.label.clone())),
        properties: c.constraint.properties.clone(),
        kind: kind as i32,
        property_type,
        state: match c.constraint.state {
            ConstraintState::Validating => schema::ConstraintState::Validating,
            ConstraintState::Active => schema::ConstraintState::Active,
        } as i32,
        backing_index: c.backing_index.clone().unwrap_or_default(),
        build: build.map(build_to_proto),
        scope: c.constraint.scope.as_ref().map(scope_to_proto),
    }
}

/// The fields of a constraint as a message declares them, before reading.
struct ConstraintFields {
    name: String,
    label: Option<String>,
    properties: Vec<String>,
    kind: i32,
    property_type: Option<schema::PropertyType>,
    on_duplicate_rename: String,
    scope: Option<schema::ConstraintScope>,
}

/// The constraint a message declares, refusing one whose shape its kind
/// does not allow: the shared reading of CreateConstraintRequest and of a
/// PublishSchema constraint. `at` is the message's request path.
fn constraint_from_proto(at: &str, c: ConstraintFields) -> Result<PackageConstraint, Status> {
    use schema::ConstraintKind as K;
    let label = match c.label {
        Some(label) if !label.is_empty() => label,
        _ => {
            return Err(invalid_field(
                path(at, "label"),
                "the constrained label is required",
            ));
        }
    };
    let wire_kind = match K::try_from(c.kind) {
        Ok(K::Unspecified) => {
            return Err(invalid_field(
                path(at, "kind"),
                "the constraint kind is unspecified",
            ));
        }
        Err(_) => {
            return Err(invalid_field(
                path(at, "kind"),
                format!("unknown constraint kind {}", c.kind),
            ));
        }
        Ok(kind) => kind,
    };
    if c.properties.is_empty() {
        return Err(invalid_field(
            path(at, "properties"),
            "at least one property is required",
        ));
    }
    if let Some((i, _)) = c.properties.iter().enumerate().find(|(_, p)| p.is_empty()) {
        return Err(invalid_field(
            path(at, &format!("properties[{i}]")),
            "a name is required",
        ));
    }
    let mut seen = HashSet::new();
    if let Some((i, p)) = c
        .properties
        .iter()
        .enumerate()
        .find(|(_, p)| !seen.insert(p.as_str()))
    {
        return Err(invalid_field(
            path(at, &format!("properties[{i}]")),
            format!("property `{p}` is named twice"),
        ));
    }
    if matches!(wire_kind, K::NotNull | K::PropertyType) && c.properties.len() != 1 {
        return Err(invalid_field(
            path(at, "properties"),
            "this kind constrains exactly one property",
        ));
    }
    if wire_kind != K::PropertyType && c.property_type.is_some() {
        return Err(invalid_field(
            path(at, "property_type"),
            "only a PROPERTY_TYPE constraint names a type",
        ));
    }
    let kind = match wire_kind {
        K::PropertyType => ConstraintKind::Type(property_type_from_proto(
            &path(at, "property_type"),
            c.property_type.as_ref(),
        )?),
        K::NotNull => ConstraintKind::NotNull,
        K::NodeKey => ConstraintKind::NodeKey,
        // UNSPECIFIED was refused when the kind was read.
        K::Unique | K::Unspecified => ConstraintKind::Unique,
    };
    Ok(PackageConstraint {
        scope: scope_from_proto(at, c.scope)?,
        on_duplicate_rename: (!c.on_duplicate_rename.is_empty()).then_some(c.on_duplicate_rename),
        name: (!c.name.is_empty()).then_some(c.name),
        label,
        properties: c.properties,
        kind,
    })
}

/// The constraint a CreateConstraintRequest declares.
fn declaration_from_proto(
    req: schema::CreateConstraintRequest,
) -> Result<ConstraintDeclaration, Status> {
    let wait = wait_from_proto("wait", req.wait)?;
    let label = req.target.map(|t| match t {
        schema::create_constraint_request::Target::Label(label) => label,
    });
    let c = constraint_from_proto(
        "",
        ConstraintFields {
            name: req.name,
            label,
            properties: req.properties,
            kind: req.kind,
            property_type: req.property_type,
            on_duplicate_rename: req.on_duplicate_rename,
            scope: req.scope,
        },
    )?;
    Ok(ConstraintDeclaration {
        name: c.name,
        label: c.label,
        properties: c.properties,
        kind: c.kind,
        if_not_exists: req.if_not_exists,
        wait,
        on_duplicate_rename: c.on_duplicate_rename,
        scope: c.scope,
    })
}

/// The package a PublishSchema request declares, every declaration read
/// before anything is published.
fn package_from_proto(req: schema::PublishSchemaRequest) -> Result<SchemaPackage, Status> {
    let total = req.labels.len() + req.edge_types.len() + req.constraints.len();
    if total > MAX_SCHEMA_PACKAGE_DECLARATIONS {
        return Err(invalid_field(
            "constraints",
            format!(
                "a request carries at most {MAX_SCHEMA_PACKAGE_DECLARATIONS} declarations, this \
                 one {total}"
            ),
        ));
    }
    let intent = |expected_revision: Option<u64>| match expected_revision {
        Some(expected_revision) => Intent::Change { expected_revision },
        None => Intent::Ensure,
    };
    let mut package = SchemaPackage::default();
    for (i, l) in req.labels.into_iter().enumerate() {
        let at = format!("labels[{i}]");
        package.labels.push(LabelDeclaration {
            schema: label_from_proto(
                &at,
                LabelFields {
                    name: &l.name,
                    properties: &l.properties,
                    computed_properties: &l.computed_properties,
                    schema_mode: l.schema_mode,
                    temporal: l.temporal,
                    kind: l.kind,
                    implies: &l.implies,
                },
            )?,
            intent: intent(l.expected_revision),
        });
    }
    for (i, e) in req.edge_types.into_iter().enumerate() {
        let at = format!("edge_types[{i}]");
        package.edge_types.push(EdgeTypeDeclaration {
            schema: edge_type_from_proto(
                &at,
                &e.name,
                &e.properties,
                e.temporal,
                &e.discriminator,
            )?,
            intent: intent(e.expected_revision),
        });
    }
    for (i, c) in req.constraints.into_iter().enumerate() {
        let label = c.target.map(|t| match t {
            schema::constraint_declaration::Target::Label(label) => label,
        });
        package.constraints.push(constraint_from_proto(
            &format!("constraints[{i}]"),
            ConstraintFields {
                name: c.name,
                label,
                properties: c.properties,
                kind: c.kind,
                property_type: c.property_type,
                on_duplicate_rename: c.on_duplicate_rename,
                scope: c.scope,
            },
        )?);
    }
    Ok(package)
}

/// The wire form of one published object.
fn published_to_proto(o: &PublishedObject) -> schema::PublishedSchemaObject {
    use schema::{PublicationDisposition as D, SchemaObjectKind as K};
    schema::PublishedSchemaObject {
        kind: match o.object {
            CatalogObject::Label => K::Label,
            CatalogObject::EdgeType => K::EdgeType,
            CatalogObject::Constraint => K::Constraint,
            // A package declares nothing else.
            CatalogObject::Index | CatalogObject::Trigger => K::Unspecified,
        } as i32,
        name: o.name.clone(),
        disposition: match o.disposition {
            Disposition::Created => D::Created,
            Disposition::Retained => D::Retained,
            Disposition::Changed => D::Changed,
        } as i32,
        revision: o.revision,
        constraint_state: match o.state {
            None => schema::ConstraintState::Unspecified,
            Some(ConstraintState::Validating) => schema::ConstraintState::Validating,
            Some(ConstraintState::Active) => schema::ConstraintState::Active,
        } as i32,
        operation: o.operation.map(GenerationId::as_raw),
        // Filled in by the caller once the readiness is known.
        readiness: schema::SchemaReadinessState::Unspecified as i32,
        failure: String::new(),
    }
}

/// Where `o` stands in `readiness`, in an answer that carries a causal
/// receipt taken after it. An object with no work left is in force; when it
/// is pending only for a view to hold it, it is READY here, since the receipt
/// covers its commit and bounds the caller's next operation.
fn readiness_of(
    o: &PublishedObject,
    readiness: &coordinode_embed::SchemaReadiness,
) -> (schema::SchemaReadinessState, String) {
    use schema::SchemaReadinessState as S;
    match readiness
        .objects
        .iter()
        .find(|(object, name, _)| *object == o.object && *name == o.name)
        .map(|(_, _, state)| state)
    {
        Some(Readiness::Ready) => (S::Ready, String::new()),
        Some(Readiness::Pending) if o.awaited_operation().is_none() => (S::Ready, String::new()),
        Some(Readiness::Pending) => (S::Pending, String::new()),
        Some(Readiness::Failed(why)) => (S::Failed, why.clone()),
        // Every published object is reported.
        None => (S::Pending, String::new()),
    }
}

/// What a catalog call run here keeps to.
pub(crate) struct ChangeBounds<'b> {
    /// Whether this member still decides catalog changes: asked before every
    /// attempt at a change, since the lead may move while a call waits.
    pub(crate) decides: &'b dyn Fn() -> Result<(), coordinode_embed::DatabaseError>,
    /// When the call must have finished.
    pub(crate) deadline: Option<std::time::Instant>,
    /// Thrown when its caller cancels it or goes away.
    pub(crate) cancel: &'b coordinode_core::budget::CancelFlag,
}

/// Whether this member decides catalog changes: it leads, by the account of
/// `leading`, or serves no group (`None`).
///
/// # Errors
///
/// [`NotLeader`](coordinode_embed::DatabaseError::NotLeader) naming the
/// member that does, or why none could be found.
pub(crate) fn decides_here(
    leading: Option<&super::statement::StatementExecutor>,
) -> Result<(), coordinode_embed::DatabaseError> {
    match leading {
        Some(executor) => match executor.transaction_leader()? {
            Some(leader) => Err(coordinode_embed::DatabaseError::NotLeader {
                leader_id: Some(leader),
            }),
            None => Ok(()),
        },
        None => Ok(()),
    }
}

/// The schema calls of a request over `database`, locked for each step and
/// for none of their waits. Shared: a change commits through the catalog's own
/// guards, and the database serves everyone else meanwhile. Neither an attempt
/// nor an answer starts once the time is out, the wait for the database
/// included.
fn schema_calls<'c>(
    database: &'c RwLock<Database>,
    bounds: &'c ChangeBounds<'_>,
) -> coordinode_embed::SchemaCalls<
    impl Fn(
        coordinode_embed::LentFor,
    ) -> Result<parking_lot::RwLockReadGuard<'c, Database>, coordinode_embed::DatabaseError>,
> {
    coordinode_embed::SchemaCalls::lent(move |purpose| {
        if purpose == coordinode_embed::LentFor::Attempt {
            (bounds.decides)()?;
        }
        super::read_by(database, bounds.deadline)
    })
    .ending(bounds.deadline, Some(bounds.cancel.clone()))
}

/// A publication request, decoded and checked: what it publishes, under
/// which operation, and how long it waits for readiness.
pub(crate) struct ParsedPublication {
    package: coordinode_embed::SchemaPackage,
    operation: Option<coordinode_embed::operation::OperationDescriptor>,
    ready_wait: Option<Duration>,
}

impl ParsedPublication {
    /// Decode `request`.
    ///
    /// # Errors
    ///
    /// `INVALID_ARGUMENT` naming the field that does not decode.
    pub(crate) fn from_proto(mut request: schema::PublishSchemaRequest) -> Result<Self, Status> {
        let operation =
            super::operation::optional_descriptor("operation", request.operation.take().as_ref())?;
        let ready_wait = wait_from_proto("ready_wait", request.ready_wait.take())?;
        Ok(Self {
            package: package_from_proto(request)?,
            operation,
            ready_wait,
        })
    }
}

/// Publish `publication` in `database`, the namespace's, acting for `actor`,
/// then wait for readiness as it asks within `bounds`: the answer a client
/// gets from the member that decides the publication. One cancelled before it
/// was handed to its commit publishes nothing; cancelled later, it undoes
/// nothing and only stops waiting. The
/// database is free for everyone else through both waits, for an earlier
/// change to be folded back and for readiness. Blocking.
///
/// # Errors
///
/// Why the publication or the wait failed.
pub(crate) fn publish_here(
    database: &RwLock<Database>,
    actor: coordinode_core::txn::command::ActingContext,
    publication: ParsedPublication,
    bounds: &ChangeBounds<'_>,
) -> Result<schema::PublishSchemaResponse, coordinode_embed::DatabaseError> {
    let ParsedPublication {
        package,
        operation,
        ready_wait,
    } = publication;
    let options = coordinode_embed::PublishOptions {
        operation,
        actor: Some(actor),
    };
    let calls = schema_calls(database, bounds);
    let published = calls.publish_schema(package, &options)?;
    // Outside the publication, which has committed: a wait that runs out
    // leaves it standing and cancels nothing. Zero reports where each object
    // stands now.
    let readiness = calls.await_schema(&published, ready_wait.unwrap_or(Duration::ZERO))?;
    // Taken after the readiness was established, as a read taken then would
    // be answered: the activation of each object reported READY is under it.
    let receipt = super::read_by(database, bounds.deadline)?.causal_receipt();
    Ok(schema::PublishSchemaResponse {
        committed: published.committed,
        objects: published
            .objects
            .iter()
            .map(|o| {
                let mut object = published_to_proto(o);
                let (state, failure) = readiness_of(o, &readiness);
                object.readiness = state as i32;
                object.failure = failure;
                object
            })
            .collect(),
        receipt: Some(crate::proto::replication::CausalReceipt {
            operation_time: receipt,
            position: None,
        }),
    })
}

/// How a catalog change of `actor` runs.
fn change_of(
    actor: coordinode_core::txn::command::ActingContext,
) -> coordinode_embed::CatalogOptions {
    coordinode_embed::CatalogOptions { actor: Some(actor) }
}

pub struct SchemaServiceImpl {
    /// The database of the namespace each call names: every namespace has a
    /// schema of its own.
    databases: super::namespace::Databases,
    /// What finds the leader and reaches it, for a publication this member
    /// does not decide; `None` for a server outside a group.
    leading: Option<super::statement::StatementExecutor>,
}

impl SchemaServiceImpl {
    /// A service answering from `database`'s deployment, each call in the
    /// namespace it names.
    pub fn new(database: Arc<RwLock<Database>>) -> Self {
        Self::serving(super::namespace::Databases::of(database))
    }

    /// A service answering from `databases`, each call in the namespace it
    /// names.
    pub fn serving(databases: super::namespace::Databases) -> Self {
        Self {
            databases,
            leading: None,
        }
    }

    /// The same service carrying a publication it does not decide to the
    /// leader `executor` finds, as statements go there.
    pub(crate) fn routing_through(self, executor: super::statement::StatementExecutor) -> Self {
        Self {
            leading: Some(executor),
            ..self
        }
    }

    /// The router to the leader when this member does not lead; `None` when
    /// it does, or serves no group.
    ///
    /// # Errors
    ///
    /// `UNAVAILABLE` during an election, when no member leads, or when the
    /// leader cannot be reached.
    fn leader_router(
        &self,
    ) -> Result<Option<coordinode_embed::replication::routing::CommandRouter>, Status> {
        let Some(executor) = &self.leading else {
            return Ok(None);
        };
        match executor.transaction_leader().map_err(db_error_to_status)? {
            None => Ok(None),
            Some(leader) => executor
                .router(leader)
                .map(Some)
                .map_err(db_error_to_status),
        }
    }

    /// Wait, before the database is locked, until this member may decide a
    /// catalog change ([`Databases::await_write_authority`]).
    ///
    /// [`Databases::await_write_authority`]: super::namespace::Databases::await_write_authority
    async fn await_write_authority(
        &self,
        deadline: Option<std::time::Instant>,
    ) -> Result<(), Status> {
        self.databases
            .await_write_authority(deadline)
            .await
            .map_err(db_error_to_status)
    }

    /// Run `call`, a blocking catalog call that may wait, on the blocking
    /// pool within `deadline`: off the handler, so the client leaving drops
    /// the handler, which ends the call's waits and refuses a change not yet
    /// handed to its commit.
    async fn bounded<T: Send + 'static>(
        &self,
        deadline: Option<std::time::Instant>,
        call: impl FnOnce(&ChangeBounds<'_>) -> Result<T, Status> + Send + 'static,
    ) -> Result<T, Status> {
        let cancel = coordinode_core::budget::CancelFlag::new();
        let _cancel_on_drop = super::cypher::CancelOnDrop(cancel.clone());
        let leading = self.leading.clone();
        tokio::task::spawn_blocking(move || {
            call(&ChangeBounds {
                decides: &|| decides_here(leading.as_ref()),
                deadline,
                cancel: &cancel,
            })
        })
        .await
        .map_err(|e| Status::internal(format!("the catalog call was lost: {e}")))?
    }

    /// The database a test's calls reach, for the test to read and write
    /// beside the service.
    #[cfg(test)]
    pub(crate) fn database(&self) -> &Arc<RwLock<Database>> {
        self.databases.served_primary()
    }
}

#[tonic::async_trait]
impl schema::schema_service_server::SchemaService for SchemaServiceImpl {
    async fn create_label(
        &self,
        request: Request<schema::CreateLabelRequest>,
    ) -> Result<Response<schema::Label>, Status> {
        let (database, actor) = self
            .databases
            .admitted_acting(&request, coordinode_embed::CallPurpose::ChangeSchema)?;
        let deadline = super::cypher::grpc_deadline(request.metadata());
        let req = request.into_inner();
        let definition = label_from_proto(
            "",
            LabelFields {
                name: &req.name,
                properties: &req.properties,
                computed_properties: &req.computed_properties,
                schema_mode: req.schema_mode,
                temporal: req.temporal,
                kind: req.kind,
                implies: &req.implies,
            },
        )?;

        self.await_write_authority(deadline).await?;
        self.bounded(deadline, move |bounds| {
            // The definition commits as the caller's, checked where the log
            // applies it, and is answered as this call left it: the name may
            // stand for another one already.
            schema_calls(&database, bounds)
                .define_label(definition, &change_of(actor))
                .map(|defined| label_to_proto(&defined))
                .map_err(db_error_to_status)
        })
        .await
        .map(Response::new)
    }

    async fn publish_schema(
        &self,
        request: Request<schema::PublishSchemaRequest>,
    ) -> Result<Response<schema::PublishSchemaResponse>, Status> {
        // Published by the caller its credentials prove, in the namespace it
        // names. Nothing of the namespace is opened here yet: a member that
        // has not applied its creation still carries the call to the leader
        // that created it.
        let (namespace, actor) = self.databases.acting_in(&request)?;
        // The wait after the publication spends what is left of the call's
        // own deadline, counted from its receipt.
        let deadline = super::cypher::grpc_deadline(request.metadata());
        let request = request.into_inner();
        // A member that does not lead carries the whole request to the
        // leader before it reads the catalog or binds a name: the leader
        // decides the publication, a package in place included, and its
        // answer is this call's.
        let router = self.leader_router()?;
        let routed = router
            .as_ref()
            .map(|_| prost::Message::encode_to_vec(&request));
        // Checked here, whoever publishes it, so a request that does not
        // decode is refused with the field it names and goes nowhere.
        let parsed = ParsedPublication::from_proto(request)?;
        if let (Some(router), Some(request)) = (router, routed) {
            let answer = router
                .publish_schema(coordinode_embed::replication::routing::RoutedPublication {
                    namespace,
                    actor,
                    request,
                    deadline: deadline
                        .map(|end| end.saturating_duration_since(std::time::Instant::now())),
                })
                .await
                .map_err(db_error_to_status)?;
            return prost::Message::decode(answer.as_slice())
                .map(Response::new)
                .map_err(|e| Status::internal(format!("the leader's publication answer: {e}")));
        }
        // This member decides it: the namespace is opened where it runs.
        self.await_write_authority(deadline).await?;
        let database = self.databases.database_of(&namespace)?;
        self.bounded(deadline, move |bounds| {
            publish_here(&database, actor, parsed, bounds).map_err(db_error_to_status)
        })
        .await
        .map(Response::new)
    }

    async fn await_schema(
        &self,
        request: Request<schema::AwaitSchemaRequest>,
    ) -> Result<Response<schema::AwaitSchemaResponse>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::Read)?;
        let deadline = super::cypher::grpc_deadline(request.metadata());
        let req = request.into_inner();
        let wait = wait_from_proto("wait", req.wait)?.unwrap_or(Duration::ZERO);
        let operations: Vec<GenerationId> = req
            .operations
            .into_iter()
            .map(GenerationId::from_raw)
            .collect();
        let waited = self
            .bounded(deadline, move |bounds| {
                schema_calls(&database, bounds)
                    .await_operations(&operations, wait)
                    .map_err(db_error_to_status)
            })
            .await?;
        use schema::SchemaReadinessState as S;
        Ok(Response::new(schema::AwaitSchemaResponse {
            operations: waited
                .into_iter()
                .map(|(operation, readiness)| {
                    let (state, failure) = match readiness {
                        Readiness::Ready => (S::Ready, String::new()),
                        // The answer carries no receipt to bound the next
                        // operation by, so READY is said once it needs none.
                        Readiness::Pending => (S::Pending, String::new()),
                        Readiness::Failed(why) => (S::Failed, why),
                    };
                    schema::OperationReadiness {
                        operation: operation.as_raw(),
                        state: state as i32,
                        failure,
                    }
                })
                .collect(),
        }))
    }

    async fn list_labels(
        &self,
        request: Request<schema::ListLabelsRequest>,
    ) -> Result<Response<schema::ListLabelsResponse>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::Read)?;
        let labels = super::blocking(|| -> Result<Vec<schema::Label>, Status> {
            let db = database.read();
            let mut labels: std::collections::BTreeMap<String, schema::Label> = db
                .label_schemas()
                .map_err(db_error_to_status)?
                .iter()
                .map(|s| (s.name.clone(), label_to_proto(s)))
                .collect();
            // Labels the stored nodes carry without a definition, from the
            // per-label node counters rather than a scan of every node.
            for name in db.label_counts().map_err(db_error_to_status)?.into_keys() {
                labels.entry(name.clone()).or_insert_with(|| schema::Label {
                    name,
                    ..Default::default()
                });
            }
            Ok(labels.into_values().collect())
        })?;
        Ok(Response::new(schema::ListLabelsResponse { labels }))
    }

    async fn create_edge_type(
        &self,
        request: Request<schema::CreateEdgeTypeRequest>,
    ) -> Result<Response<schema::EdgeType>, Status> {
        let (database, actor) = self
            .databases
            .admitted_acting(&request, coordinode_embed::CallPurpose::ChangeSchema)?;
        let deadline = super::cypher::grpc_deadline(request.metadata());
        let req = request.into_inner();
        let definition = edge_type_from_proto(
            "",
            &req.name,
            &req.properties,
            req.temporal,
            &req.discriminator,
        )?;

        self.await_write_authority(deadline).await?;
        self.bounded(deadline, move |bounds| {
            // Answered as this call left it, as a label is.
            schema_calls(&database, bounds)
                .define_edge_type(definition, &change_of(actor))
                .map(|defined| edge_type_to_proto(&defined))
                .map_err(db_error_to_status)
        })
        .await
        .map(Response::new)
    }

    async fn list_edge_types(
        &self,
        request: Request<schema::ListEdgeTypesRequest>,
    ) -> Result<Response<schema::ListEdgeTypesResponse>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::Read)?;
        let edge_types = super::blocking(|| -> Result<Vec<schema::EdgeType>, Status> {
            let db = database.read();
            let mut types: std::collections::BTreeMap<String, schema::EdgeType> = db
                .edge_type_schemas()
                .map_err(db_error_to_status)?
                .iter()
                .map(|s| (s.name.clone(), edge_type_to_proto(s)))
                .collect();
            // Edge types the stored edges carry without a definition.
            for name in db.edge_type_names().map_err(db_error_to_status)? {
                types
                    .entry(name.clone())
                    .or_insert_with(|| schema::EdgeType {
                        name,
                        ..Default::default()
                    });
            }
            Ok(types.into_values().collect())
        })?;
        Ok(Response::new(schema::ListEdgeTypesResponse { edge_types }))
    }

    async fn create_constraint(
        &self,
        request: Request<schema::CreateConstraintRequest>,
    ) -> Result<Response<schema::Constraint>, Status> {
        let (database, actor) = self
            .databases
            .admitted_acting(&request, coordinode_embed::CallPurpose::ChangeSchema)?;
        let deadline = super::cypher::grpc_deadline(request.metadata());
        let declaration = declaration_from_proto(request.into_inner())?;
        let options = change_of(actor);
        loop {
            self.await_write_authority(deadline).await?;
            let (database, declaration) = (Arc::clone(&database), declaration.clone());
            let options = options.clone();
            let ran = self
                .bounded(deadline, move |bounds| {
                    // The database is locked for none of the call's waits, so
                    // it serves everyone else meanwhile, the transactions the
                    // build waits for included.
                    let created = match StatementCalls::sharing(&database, bounds.deadline)
                        .create_constraint(declaration, &options, Some(bounds.cancel.clone()))
                        .map_err(db_error_to_status)?
                    {
                        AdmittedRun::Done(created) => created,
                        AdmittedRun::AdmitAgain(()) => return Ok(AdmittedRun::AdmitAgain(())),
                    };
                    let build = match created.operation {
                        Some(operation) => super::read_by(&database, bounds.deadline)
                            .and_then(|db| db.index_build(operation, Duration::ZERO))
                            .map_err(db_error_to_status)?,
                        None => None,
                    };
                    Ok(AdmittedRun::Done(constraint_to_proto(
                        &created,
                        build.as_ref(),
                    )))
                })
                .await?;
            if let AdmittedRun::Done(created) = ran {
                return Ok(Response::new(created));
            }
        }
    }

    async fn drop_constraint(
        &self,
        request: Request<schema::DropConstraintRequest>,
    ) -> Result<Response<()>, Status> {
        let (database, actor) = self
            .databases
            .admitted_acting(&request, coordinode_embed::CallPurpose::ChangeSchema)?;
        let deadline = super::cypher::grpc_deadline(request.metadata());
        let req = request.into_inner();
        if req.name.is_empty() {
            return Err(invalid_field("name", "a constraint name is required"));
        }
        let options = change_of(actor);
        loop {
            self.await_write_authority(deadline).await?;
            let ran = super::blocking(|| {
                let ran = super::write_by(&database, deadline)?.drop_admitted_constraint(
                    &req.name,
                    req.if_exists,
                    &options,
                )?;
                // The database is unlocked again: the wait holds up nobody.
                Ok(match ran {
                    AdmittedRun::Done(dropped) => {
                        AdmittedRun::Done(dropped.when_in_view(deadline)?)
                    }
                    AdmittedRun::AdmitAgain(()) => AdmittedRun::AdmitAgain(()),
                })
            })
            .map_err(db_error_to_status)?;
            if let AdmittedRun::Done(_) = ran {
                return Ok(Response::new(()));
            }
        }
    }

    async fn list_constraints(
        &self,
        request: Request<schema::ListConstraintsRequest>,
    ) -> Result<Response<schema::ListConstraintsResponse>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::Read)?;
        let constraints = super::blocking(|| -> Result<Vec<schema::Constraint>, Status> {
            let db = database.read();
            let constraints = db.constraints().map_err(db_error_to_status)?;
            let builds: rustc_hash::FxHashMap<GenerationId, BuildStatus> = db
                .index_build_status()
                .map_err(db_error_to_status)?
                .into_iter()
                .map(|s| (s.generation, s))
                .collect();
            Ok(constraints
                .iter()
                .map(|c| constraint_to_proto(c, c.operation.and_then(|op| builds.get(&op))))
                .collect())
        })?;
        Ok(Response::new(schema::ListConstraintsResponse {
            constraints,
        }))
    }

    async fn list_index_builds(
        &self,
        request: Request<schema::ListIndexBuildsRequest>,
    ) -> Result<Response<schema::ListIndexBuildsResponse>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::Read)?;
        let builds = super::blocking(|| {
            database
                .read()
                .index_build_status()
                .map_err(db_error_to_status)
        })?;
        Ok(Response::new(schema::ListIndexBuildsResponse {
            builds: builds.iter().map(build_to_proto).collect(),
        }))
    }

    async fn get_index_build(
        &self,
        request: Request<schema::GetIndexBuildRequest>,
    ) -> Result<Response<schema::IndexBuild>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::Read)?;
        let req = request.into_inner();
        let operation = operation_from_proto(req.operation)?;
        let wait = wait_from_proto("wait", req.wait)?.unwrap_or(Duration::ZERO);
        let build = super::blocking(|| {
            database
                .read()
                .index_build(operation, wait)
                .map_err(db_error_to_status)
        })?
        .ok_or_else(|| unknown_build(operation))?;
        Ok(Response::new(build_to_proto(&build)))
    }

    async fn cancel_index_build(
        &self,
        request: Request<schema::CancelIndexBuildRequest>,
    ) -> Result<Response<schema::IndexBuild>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::ChangeSchema)?;
        let req = request.into_inner();
        let operation = operation_from_proto(req.operation)?;
        let build = super::blocking(|| -> Result<schema::IndexBuild, Status> {
            let db = database.read();
            let cancelled = db
                .cancel_index_build(operation)
                .map_err(db_error_to_status)?;
            match db
                .index_build(operation, Duration::ZERO)
                .map_err(db_error_to_status)?
            {
                Some(status) => Ok(build_to_proto(&status)),
                // A vector build keeps no record: stopped here, nothing of
                // it remains to inspect but the cancellation itself.
                None if cancelled => Ok(schema::IndexBuild {
                    operation: operation.as_raw(),
                    state: schema::IndexBuildState::Cancelled as i32,
                    ..Default::default()
                }),
                None => Err(unknown_build(operation)),
            }
        })?;
        Ok(Response::new(build))
    }

    async fn list_index_build_repairs(
        &self,
        request: Request<schema::ListIndexBuildRepairsRequest>,
    ) -> Result<Response<schema::ListIndexBuildRepairsResponse>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::Read)?;
        let operation = operation_from_proto(request.into_inner().operation)?;
        let repairs = super::blocking(|| {
            let db = database.read();
            if db
                .index_build(operation, Duration::ZERO)
                .map_err(db_error_to_status)?
                .is_none()
            {
                return Err(unknown_build(operation));
            }
            db.index_build_repairs(operation)
                .map_err(db_error_to_status)
        })?;
        Ok(Response::new(schema::ListIndexBuildRepairsResponse {
            repairs: repairs
                .into_iter()
                .map(|r| schema::IndexBuildRepair {
                    element_id: coordinode_core::graph::node::NodeId::from_raw(r.node)
                        .to_element_id(),
                    property: r.property,
                    old_value: r.old,
                    new_value: r.new,
                })
                .collect(),
        }))
    }

    async fn check_index(
        &self,
        request: Request<schema::CheckIndexRequest>,
    ) -> Result<Response<schema::IndexCheck>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::ChangeSchema)?;
        let selector = check_selector(request.into_inner().index)?;
        let check = super::blocking(|| -> Result<schema::IndexCheck, Status> {
            let db = database.read();
            let operation = db.check_index(&selector).map_err(db_error_to_status)?;
            check_of(&db, operation, Duration::ZERO)
        })?;
        Ok(Response::new(check))
    }

    async fn list_index_checks(
        &self,
        request: Request<schema::ListIndexChecksRequest>,
    ) -> Result<Response<schema::ListIndexChecksResponse>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::Read)?;
        let checks = super::blocking(|| -> Result<Vec<schema::IndexCheck>, Status> {
            Ok(database
                .read()
                .index_checks()
                .map_err(db_error_to_status)?
                .iter()
                .map(|status| check_to_proto(status, None))
                .collect())
        })?;
        Ok(Response::new(schema::ListIndexChecksResponse { checks }))
    }

    async fn get_index_check(
        &self,
        request: Request<schema::GetIndexCheckRequest>,
    ) -> Result<Response<schema::IndexCheck>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::Read)?;
        let req = request.into_inner();
        let operation = operation_from_proto(req.operation)?;
        let wait = wait_from_proto("wait", req.wait)?.unwrap_or(Duration::ZERO);
        let check = super::blocking(|| check_of(&database.read(), operation, wait))?;
        Ok(Response::new(check))
    }

    async fn cancel_index_check(
        &self,
        request: Request<schema::CancelIndexCheckRequest>,
    ) -> Result<Response<schema::IndexCheck>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::ChangeSchema)?;
        let operation = operation_from_proto(request.into_inner().operation)?;
        let check = super::blocking(|| -> Result<schema::IndexCheck, Status> {
            let db = database.read();
            db.cancel_index_check(operation)
                .map_err(db_error_to_status)?;
            check_of(&db, operation, Duration::ZERO)
        })?;
        Ok(Response::new(check))
    }

    async fn reindex(
        &self,
        request: Request<schema::ReindexRequest>,
    ) -> Result<Response<schema::IndexBuild>, Status> {
        let database = self
            .databases
            .admitted(&request, coordinode_embed::CallPurpose::ChangeSchema)?;
        let req = request.into_inner();
        let selector = reindex_selector(req.index)?;
        let wait = wait_from_proto("wait", req.wait)?.unwrap_or(Duration::ZERO);
        let build = super::blocking(|| -> Result<schema::IndexBuild, Status> {
            let db = database.read();
            let operation = db.reindex(&selector, wait).map_err(db_error_to_status)?;
            db.index_build(operation, Duration::ZERO)
                .map_err(db_error_to_status)?
                .map(|status| build_to_proto(&status))
                .ok_or_else(|| unknown_build(operation))
        })?;
        Ok(Response::new(build))
    }
}

/// The index a check request selects, by identity or by name; one is
/// required.
fn check_selector(
    index: Option<schema::check_index_request::Index>,
) -> Result<coordinode_query::index::IndexSelector, Status> {
    use schema::check_index_request::Index;
    selector(match index {
        Some(Index::IndexId(id)) => Some(Ok(id)),
        Some(Index::IndexName(name)) => Some(Err(name)),
        None => None,
    })
}

/// The index a rebuild request selects, by identity or by name; one is
/// required.
fn reindex_selector(
    index: Option<schema::reindex_request::Index>,
) -> Result<coordinode_query::index::IndexSelector, Status> {
    use schema::reindex_request::Index;
    selector(match index {
        Some(Index::IndexId(id)) => Some(Ok(id)),
        Some(Index::IndexName(name)) => Some(Err(name)),
        None => None,
    })
}

/// An identity (`Ok`) or a name (`Err`) as a selector.
fn selector(
    index: Option<Result<u64, String>>,
) -> Result<coordinode_query::index::IndexSelector, Status> {
    use coordinode_query::index::{IndexId, IndexSelector};
    match index {
        Some(Ok(id)) => Ok(IndexSelector::Id(IndexId::from_raw(id))),
        Some(Err(name)) => Ok(IndexSelector::Name(name)),
        None => Err(invalid_field("index", "an index id or name is required")),
    }
}

/// The check `operation` as the wire shows it, after waiting up to `wait`
/// for its outcome.
fn check_of(
    db: &coordinode_embed::Database,
    operation: GenerationId,
    wait: Duration,
) -> Result<schema::IndexCheck, Status> {
    let (status, outcome) = db
        .index_check(operation, wait)
        .map_err(db_error_to_status)?
        .ok_or_else(|| unknown_check(operation))?;
    Ok(check_to_proto(&status, outcome.as_ref()))
}

/// No check has `operation`.
fn unknown_check(operation: GenerationId) -> Status {
    let operation = operation.as_raw().to_string();
    catalog_object_status(
        tonic::Code::NotFound,
        format!("no index check has operation {operation}"),
        Reason::CatalogObjectNotFound,
        "index_check",
        &operation,
    )
}

/// One generation's integrity and latest check as the wire shows it.
fn check_to_proto(
    status: &coordinode_query::index::CheckStatus,
    outcome: Option<&coordinode_query::index::CheckOutcome>,
) -> schema::IndexCheck {
    use coordinode_query::index::{CheckOutcome, CheckState, Integrity, Mismatch};
    let record = &status.record;
    let check = record.check.as_ref();
    schema::IndexCheck {
        operation: status.generation.as_raw(),
        index_id: record.index.as_raw(),
        index: status
            .index
            .as_ref()
            .and_then(|i| i.name.clone())
            .unwrap_or_default(),
        label: status
            .index
            .as_ref()
            .map(|i| i.label.clone())
            .unwrap_or_default(),
        integrity: match record.integrity {
            Integrity::Unchecked => schema::IndexIntegrity::Unchecked,
            Integrity::Suspect => schema::IndexIntegrity::Suspect,
            Integrity::Verified => schema::IndexIntegrity::Verified,
        } as i32,
        state: check.map_or(schema::IndexCheckState::Unspecified, |c| match c.state {
            CheckState::Accepted => schema::IndexCheckState::Accepted,
            CheckState::Running { .. } => schema::IndexCheckState::Running,
            CheckState::Done => schema::IndexCheckState::Done,
            CheckState::Failed { .. } => schema::IndexCheckState::Failed,
            CheckState::Cancelled => schema::IndexCheckState::Cancelled,
        }) as i32,
        passes: check.map_or(0, |c| c.passes),
        checked: check.map_or(0, |c| c.checked),
        mismatches: check.map_or(0, |c| c.mismatches),
        repaired: check.map_or(0, |c| c.repaired),
        conflicts: record
            .evidence
            .iter()
            .filter_map(|m| match m {
                Mismatch::SourceDuplicate { nodes, .. } => Some(schema::IndexSourceConflict {
                    element_ids: nodes
                        .iter()
                        .map(|n| coordinode_core::graph::node::NodeId::from_raw(*n).to_element_id())
                        .collect(),
                }),
                _ => None,
            })
            .collect(),
        rebuilt_into: check.and_then(|c| c.rebuilt_into).map(|g| g.as_raw()),
        failure: match (check.map(|c| &c.state), outcome) {
            (Some(CheckState::Failed { reason }), _) => reason.clone(),
            (_, Some(CheckOutcome::Failed(reason))) => reason.clone(),
            _ => String::new(),
        },
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod package_tests;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod client_session_tests;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod fold_wait_tests;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod alter_wait_tests;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod build_wait_tests;
