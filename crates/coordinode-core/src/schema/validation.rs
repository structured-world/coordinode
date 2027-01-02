//! Write-time type validation for node and edge properties.
//!
//! Validates property values against schema declarations before mutations
//! enter the Raft log. Catches type mismatches, NOT NULL violations,
//! vector dimension errors, and array homogeneity violations.

use core::borrow::Borrow;

use crate::budget::{BudgetStop, QueryBudget};
use crate::graph::types::Value;
use crate::schema::definition::{
    ConstraintKind, EdgeTypeSchema, LabelSchema, NodeConstraint, PropertyDef, PropertyType,
};
use crate::schema::members::MemberError;

/// Validation error for property values.
#[derive(Debug, Clone, PartialEq)]
pub enum ValidationError {
    /// Property value type doesn't match schema declaration.
    TypeMismatch {
        property: String,
        expected: String,
        got: String,
    },

    /// Required property (NOT NULL) is missing or null.
    NotNullViolation { property: String },

    /// Vector dimensions don't match schema declaration.
    VectorDimsMismatch {
        property: String,
        expected: u32,
        got: usize,
    },

    /// Array elements are not all the same type as declared.
    ArrayNotHomogeneous {
        property: String,
        expected_element: String,
        got_element: String,
    },

    /// Unschematized property in strict mode.
    UnknownProperty { property: String, label: String },

    /// DOCUMENT property exceeds maximum size limit.
    DocumentTooLarge {
        property: String,
        max_bytes: usize,
        got_bytes: usize,
    },

    /// Attempt to SET a COMPUTED (read-only) property.
    ComputedReadOnly { property: String },

    /// A list the property declares as unordered members holds one twice.
    DuplicateMember {
        property: String,
        /// The fields leading to the list below the property, joined by
        /// `.`; empty when the property itself is the list.
        path: String,
    },

    /// What stands where the property declares a list of unordered members
    /// is neither a list nor absent.
    MembersNotAList {
        property: String,
        /// As for [`Self::DuplicateMember`].
        path: String,
    },

    /// A node breaks a named constraint of its label.
    ConstraintViolation {
        /// The constraint name.
        constraint: String,
        /// What it requires.
        kind: ConstraintKind,
        /// The property that breaks it.
        property: String,
    },
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TypeMismatch {
                property,
                expected,
                got,
            } => write!(
                f,
                "type mismatch for '{property}': expected {expected}, got {got}"
            ),
            Self::NotNullViolation { property } => {
                write!(f, "NOT NULL violation: '{property}' is required")
            }
            Self::VectorDimsMismatch {
                property,
                expected,
                got,
            } => write!(
                f,
                "vector dimension mismatch for '{property}': expected {expected}, got {got}"
            ),
            Self::ArrayNotHomogeneous {
                property,
                expected_element,
                got_element,
            } => write!(
                f,
                "array not homogeneous for '{property}': expected {expected_element}, got {got_element}"
            ),
            Self::UnknownProperty { property, label } => {
                write!(
                    f,
                    "unknown property '{property}' for strict label '{label}'"
                )
            }
            Self::DocumentTooLarge {
                property,
                max_bytes,
                got_bytes,
            } => write!(
                f,
                "DOCUMENT property '{property}' exceeds size limit: {got_bytes} bytes > {max_bytes} bytes"
            ),
            Self::ComputedReadOnly { property } => {
                write!(f, "cannot SET COMPUTED property '{property}' (read-only)")
            }
            Self::DuplicateMember { property, path } => write!(
                f,
                "duplicate member in '{}': a list of unordered members holds each member once",
                member_path(property, path)
            ),
            Self::MembersNotAList { property, path } => write!(
                f,
                "'{}' is declared a list of unordered members and holds another kind of value",
                member_path(property, path)
            ),
            Self::ConstraintViolation {
                constraint,
                kind: ConstraintKind::Type(expected),
                property,
            } => write!(
                f,
                "constraint `{constraint}` violated: '{property}' must be of type {expected}"
            ),
            Self::ConstraintViolation {
                constraint,
                kind,
                property,
            } => write!(
                f,
                "constraint `{constraint}` ({kind}) violated: '{property}' is required"
            ),
        }
    }
}

impl std::error::Error for ValidationError {}

/// The property and the path below it, as one dotted name.
fn member_path(property: &str, path: &str) -> String {
    match path {
        "" => property.to_string(),
        path => format!("{property}.{path}"),
    }
}

/// Check if a `Value` matches a `PropertyType`.
fn value_matches_type(value: &Value, expected: &PropertyType) -> bool {
    match (value, expected) {
        (Value::Null, _) => true, // null is always valid (NOT NULL checked separately)
        (Value::String(_), PropertyType::String) => true,
        (Value::Int(_), PropertyType::Int) => true,
        (Value::Float(_), PropertyType::Float) => true,
        (Value::Bool(_), PropertyType::Bool) => true,
        (Value::Timestamp(_), PropertyType::Timestamp) => true,
        (Value::Vector(_), PropertyType::Vector { .. }) => true, // dims checked separately
        (Value::Blob(_), PropertyType::Blob) => true,
        (Value::Array(_), PropertyType::Array(_)) => true, // homogeneity checked separately
        (Value::Map(_), PropertyType::Map) => true,
        // A map is stored as a document: a write hands it over in that form.
        (document @ Value::Document(_), PropertyType::Map) => document.is_map_document(),
        (Value::Geo(_), PropertyType::Geo) => true,
        (Value::Binary(_), PropertyType::Binary) => true,
        (Value::Document(_), PropertyType::Document) => true,
        // Computed properties never match any value — they are read-only.
        (_, PropertyType::Computed(_)) => false,
        _ => false,
    }
}

/// Validate a single property value against its schema definition.
///
/// Called per-property at write time in STRICT and VALIDATED modes. Checks type
/// compatibility, NOT NULL constraints, vector dimensions, and array homogeneity.
/// Returns the first validation error found for this property.
pub fn validate_one(
    prop_name: &str,
    value: &Value,
    def: &PropertyDef,
) -> Result<(), ValidationError> {
    validate_property(prop_name, value, def)
}

/// Validate the value a relationship of the type `schema` defines has, or
/// NULL when it has none, against `def`, one of its declared properties:
/// [`validate_one`], with a validity bound of a temporal type taken in either
/// of the types a bound is written in.
///
/// # Errors
///
/// What the value breaks.
pub fn validate_edge_property(
    schema: &EdgeTypeSchema,
    def: &PropertyDef,
    value: &Value,
) -> Result<(), ValidationError> {
    if matches!(value, Value::Int(_) | Value::Timestamp(_)) && schema.is_validity_bound(&def.name) {
        return Ok(());
    }
    validate_one(&def.name, value, def)
}

/// Check a property value against the unordered members its definition
/// declares, and nothing else of it: every declared list holds each member
/// once. This holds in every schema mode, a FLEXIBLE one included, where
/// the rest of a definition is not enforced.
pub fn validate_members(
    prop_name: &str,
    value: &Value,
    def: &PropertyDef,
) -> Result<(), ValidationError> {
    if def.unordered.is_empty() {
        return Ok(());
    }
    let document = match value {
        Value::Document(document) => std::borrow::Cow::Borrowed(document),
        Value::Map(_) | Value::Array(_) => std::borrow::Cow::Owned(value.to_rmpv()),
        _ => return Ok(()),
    };
    let paths: Vec<&[String]> = def.unordered.iter().map(Vec::as_slice).collect();
    crate::schema::members::check_members(&document, &paths).map_err(|e| {
        let property = prop_name.to_string();
        match e {
            MemberError::Repeated { path } => ValidationError::DuplicateMember { property, path },
            MemberError::NotAList { path } => ValidationError::MembersNotAList { property, path },
        }
    })
}

/// Memory a check of `value` against `def` takes until it ends, for a query
/// budget to charge before it: the members of the declared lists are compared
/// as an ordered copy, made of the value as a document. Nothing for a
/// definition that declares none.
pub fn members_check_bytes(value: &Value, def: &PropertyDef) -> u64 {
    if def.unordered.is_empty() {
        return 0;
    }
    // The ordered copy, and as much again at most to sort its lists in.
    match value {
        Value::Document(document) => 2 * crate::graph::types::document_copied_bytes(document),
        Value::Map(_) | Value::Array(_) => 3 * value.rmpv_bytes(),
        _ => 0,
    }
}

/// Validate a single property value against its definition.
fn validate_property(
    prop_name: &str,
    value: &Value,
    def: &PropertyDef,
) -> Result<(), ValidationError> {
    // COMPUTED properties are read-only — reject any attempt to SET them.
    if def.is_computed() {
        return Err(ValidationError::ComputedReadOnly {
            property: prop_name.to_string(),
        });
    }

    // NOT NULL check
    if def.not_null && value.is_null() {
        return Err(ValidationError::NotNullViolation {
            property: prop_name.to_string(),
        });
    }

    // Null is always valid type-wise (NOT NULL already checked above)
    if value.is_null() {
        return Ok(());
    }

    // Type check
    if !value_matches_type(value, &def.property_type) {
        return Err(ValidationError::TypeMismatch {
            property: prop_name.to_string(),
            expected: def.property_type.to_string(),
            got: value.type_name().to_string(),
        });
    }

    // Vector dimension check.
    // dimensions=0 means "unset" (e.g. gRPC proto PropertyDefinition has no dimensions
    // field — SchemaService/CreateLabel always writes 0). Treat 0 as "any dimension".
    if let (Value::Vector(vec), PropertyType::Vector { dimensions, .. }) =
        (value, &def.property_type)
        && *dimensions != 0
        && vec.len() != *dimensions as usize
    {
        return Err(ValidationError::VectorDimsMismatch {
            property: prop_name.to_string(),
            expected: *dimensions,
            got: vec.len(),
        });
    }

    // Array homogeneity check
    if let (Value::Array(elements), PropertyType::Array(elem_type)) = (value, &def.property_type) {
        for elem in elements {
            if !elem.is_null() && !value_matches_type(elem, elem_type) {
                return Err(ValidationError::ArrayNotHomogeneous {
                    property: prop_name.to_string(),
                    expected_element: elem_type.to_string(),
                    got_element: elem.type_name().to_string(),
                });
            }
        }
    }

    validate_members(prop_name, value, def)?;

    // Document size check (4MB default limit)
    if let Value::Document(_) = value
        && let Some(size) = value.document_serialized_size()
        && size > Value::DOCUMENT_MAX_SIZE
    {
        return Err(ValidationError::DocumentTooLarge {
            property: prop_name.to_string(),
            max_bytes: Value::DOCUMENT_MAX_SIZE,
            got_bytes: size,
        });
    }

    Ok(())
}

/// Validate the `properties` of a node, by name, against the schema of its
/// type, telling the first thing they break: a property of another type than
/// declared (vector dimensions and array elements included), one a strict
/// schema does not know, a broken constraint, a required property missing.
///
/// Nothing of a value is copied but the lists declared as unordered members,
/// which are compared as an ordered copy: `budget` pays for it before it is
/// made. `value_of` finds a property among `properties` by its name: it is
/// asked for every name the schema constrains.
///
/// # Errors
///
/// The outer error is the refusal of the budget, or the first one
/// `properties` yields; the inner one is what the properties break.
pub fn validate_properties<'v, E: From<BudgetStop>>(
    schema: &LabelSchema,
    properties: impl Iterator<Item = Result<(&'v str, &'v Value), E>>,
    value_of: impl Fn(&str) -> Option<&'v Value>,
    budget: Option<&QueryBudget>,
) -> Result<Result<(), ValidationError>, E> {
    for property in properties {
        let (name, value) = property?;
        if let Some(def) = schema.get_property(name) {
            let _compared = budget
                .map(|budget| budget.reserve(members_check_bytes(value, def)))
                .transpose()?;
            let checked = if schema.mode.validates_declared() {
                validate_property(name, value, def)
            } else {
                validate_members(name, value, def)
            };
            if let Err(e) = checked {
                return Ok(Err(e));
            }
        } else if schema.mode.rejects_unknown() {
            return Ok(Err(ValidationError::UnknownProperty {
                property: name.to_string(),
                label: schema.name.clone(),
            }));
        }
    }

    // Constraints hold in every schema mode, on declared and undeclared
    // properties alike.
    if schema
        .constraints()
        .iter()
        .any(NodeConstraint::checks_each_node)
        && let Err(e) = check_node_constraints(schema, &value_of)
    {
        return Ok(Err(e));
    }
    let missing = schema.properties.iter().find(|(name, def)| {
        def.not_null && def.default.is_none() && value_of(name.as_str()).is_none()
    });
    Ok(match missing {
        Some((name, _)) => Err(ValidationError::NotNullViolation {
            property: name.clone(),
        }),
        None => Ok(()),
    })
}

/// Check a node whose properties `value_of` answers, lent or its own, against
/// the presence and type constraints of its label, returning the first one it
/// breaks. Uniqueness is the constraint's index's to decide, across nodes.
pub fn check_node_constraints<V: Borrow<Value>>(
    schema: &LabelSchema,
    value_of: impl Fn(&str) -> Option<V>,
) -> Result<(), ValidationError> {
    for constraint in schema.constraints() {
        for property in &constraint.properties {
            let value = value_of(property);
            let value = value.as_ref().map(V::borrow).filter(|v| !v.is_null());
            let broken = match (&constraint.kind, value) {
                (_, None) => constraint.requires_presence(),
                (ConstraintKind::Type(expected), Some(v)) => !value_matches_type(v, expected),
                _ => false,
            };
            if broken {
                return Err(ValidationError::ConstraintViolation {
                    constraint: constraint.name.clone(),
                    kind: constraint.kind.clone(),
                    property: property.clone(),
                });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
