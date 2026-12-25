//! Schema publication: label definitions, edge types and named constraints
//! published together in one catalog change, and waiting for the background
//! work that puts them in force.
//!
//! The declarations are the protocol's own messages, re-exported here; the
//! helpers build the common ones. Acceptance is not readiness: a uniqueness is
//! enforced on every write from publication, and proved over the stored data
//! by its index build. One call publishes and, with
//! [`SchemaPackage::ready_wait`], waits for that work too; its receipt joins
//! the client's causal session, so a transaction begun next sees the schema
//! in force.
//!
//! ```no_run
//! # tokio_test::block_on(async {
//! use std::time::Duration;
//! use coordinode_client::CoordinodeClient;
//! use coordinode_client::schema::{self, ScalarType, SchemaMode, SchemaPackage};
//!
//! let mut client = CoordinodeClient::builder("http://localhost:7080")
//!     .namespace("default")
//!     .build()
//!     .await
//!     .unwrap();
//! let publication = client
//!     .publish_schema(SchemaPackage {
//!         labels: vec![schema::label(
//!             "User",
//!             SchemaMode::Strict,
//!             vec![schema::property("email", ScalarType::String, true)],
//!         )],
//!         constraints: vec![schema::unique("user_email", "User", ["email"])],
//!         ready_wait: Some(Duration::from_secs(30)),
//!         ..SchemaPackage::default()
//!     })
//!     .await
//!     .unwrap();
//! if publication.is_ready() {
//!     let mut tx = client.begin().await.unwrap();
//!     tx.execute("CREATE (:User {email: 'a@example.com'})").await.unwrap();
//!     # let _ = tx;
//! }
//! # })
//! ```

use crate::operation::OperationRef;
use crate::proto::v2::graph as wire;

pub use wire::{
    ArrayType, ComputedPropertyDefinition, ConstraintDeclaration, ConstraintKind, ConstraintScope,
    ConstraintState, EdgeTypeDeclaration, LabelDeclaration, LabelKind, PropertyDefinition,
    PropertyType, PublicationDisposition, ScalarType, SchemaMode, SchemaObjectKind,
    SchemaReadinessState, VectorType, constraint_declaration, property_type,
};

/// Declarations published together, in one catalog change or none.
#[derive(Debug, Clone, Default)]
pub struct SchemaPackage {
    /// Label definitions.
    pub labels: Vec<LabelDeclaration>,
    /// Edge type definitions.
    pub edge_types: Vec<EdgeTypeDeclaration>,
    /// Named constraints.
    pub constraints: Vec<ConstraintDeclaration>,
    /// The client operation the publication is, so it takes effect at most
    /// once however it is retried.
    pub operation: Option<OperationRef>,
    /// How long, at most, the call waits after the publication for its
    /// background work to put the objects in force. `None`: the call answers
    /// once the publication committed. Running out answers the same way,
    /// with the work still running named per object; nothing is cancelled.
    pub ready_wait: Option<std::time::Duration>,
}

impl SchemaPackage {
    pub(crate) fn into_proto(self) -> wire::PublishSchemaRequest {
        wire::PublishSchemaRequest {
            labels: self.labels,
            edge_types: self.edge_types,
            constraints: self.constraints,
            operation: self.operation.map(OperationRef::to_proto),
            ready_wait: self.ready_wait.map(duration),
        }
    }
}

/// One declared object after a publication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishedObject {
    /// What kind of object it is.
    pub kind: SchemaObjectKind,
    /// Its name; for a constraint declared without one, the derived name.
    pub name: String,
    /// What the publication did with it.
    pub disposition: PublicationDisposition,
    /// Its revision: the one to name to change a definition.
    pub revision: u64,
    /// For a constraint, where it is in its life.
    pub constraint_state: ConstraintState,
    /// The background work putting the object in force; `None` when it is
    /// in force already. Inspect it later, from any connection, with
    /// [`crate::CoordinodeClient::await_schema`].
    pub operation: Option<u64>,
    /// Where the object stood when the call answered. `Ready` is told with
    /// [`Publication::receipt`]: an operation bounded by it, as every later
    /// one of this client is, can use the object.
    pub readiness: SchemaReadinessState,
    /// Why its work failed, for [`SchemaReadinessState::Failed`]; empty
    /// otherwise.
    pub failure: String,
}

/// What a publication did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Publication {
    /// Whether a catalog change was committed; false when every declaration
    /// was already in place.
    pub committed: bool,
    /// Every declared object: labels, then edge types, then constraints, each
    /// in request order.
    pub objects: Vec<PublishedObject>,
    /// A causal receipt covering the publication and the activation of every
    /// object ready in this answer. The client's session holds it already;
    /// another client sees those objects by advancing its bookmark to it.
    pub receipt: crate::CausalToken,
}

impl Publication {
    pub(crate) fn from_proto(response: wire::PublishSchemaResponse) -> Self {
        Self {
            committed: response.committed,
            receipt: crate::CausalToken::from(
                response.receipt.as_ref().map_or(0, |r| r.operation_time),
            ),
            objects: response
                .objects
                .into_iter()
                .map(|object| PublishedObject {
                    kind: object.kind(),
                    disposition: object.disposition(),
                    constraint_state: object.constraint_state(),
                    readiness: object.readiness(),
                    name: object.name,
                    revision: object.revision,
                    operation: object.operation,
                    failure: object.failure,
                })
                .collect(),
        }
    }

    /// Whether every object was in force when the call answered: the client's
    /// next statement or transaction can use them.
    pub fn is_ready(&self) -> bool {
        self.objects
            .iter()
            .all(|object| object.readiness == SchemaReadinessState::Ready)
    }

    /// The objects whose background work was still running, each with its
    /// `operation`.
    pub fn pending(&self) -> impl Iterator<Item = &PublishedObject> {
        self.objects
            .iter()
            .filter(|object| object.readiness == SchemaReadinessState::Pending)
    }

    /// The objects whose background work ended without putting them in
    /// force, each with its failure.
    pub fn failed(&self) -> impl Iterator<Item = &PublishedObject> {
        self.objects
            .iter()
            .filter(|object| object.readiness == SchemaReadinessState::Failed)
    }

    /// The background operations of the publication, without repeats, in
    /// object order: what [`crate::CoordinodeClient::await_schema`] waits for.
    pub fn operations(&self) -> Vec<u64> {
        let mut operations: Vec<u64> = Vec::new();
        for operation in self.objects.iter().filter_map(|object| object.operation) {
            if !operations.contains(&operation) {
                operations.push(operation);
            }
        }
        operations
    }

    /// The object named `name`, if the publication declared one.
    pub fn object(&self, name: &str) -> Option<&PublishedObject> {
        self.objects.iter().find(|object| object.name == name)
    }
}

/// Where one background schema operation stands after a wait.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Readiness {
    /// The operation.
    pub operation: u64,
    /// Where it stands.
    pub state: SchemaReadinessState,
    /// Why it failed, for [`SchemaReadinessState::Failed`]; empty otherwise.
    pub failure: String,
}

impl Readiness {
    pub(crate) fn from_proto(readiness: wire::OperationReadiness) -> Self {
        Self {
            state: readiness.state(),
            operation: readiness.operation,
            failure: readiness.failure,
        }
    }

    /// Whether its object is in force over the stored data.
    pub fn is_ready(&self) -> bool {
        self.state == SchemaReadinessState::Ready
    }
}

pub(crate) fn client(
    channel: crate::transport::Connection,
) -> wire::schema_service_client::SchemaServiceClient<crate::transport::Connection> {
    wire::schema_service_client::SchemaServiceClient::new(channel)
}

pub(crate) fn await_request(
    operations: &[u64],
    wait: std::time::Duration,
) -> wire::AwaitSchemaRequest {
    wire::AwaitSchemaRequest {
        operations: operations.to_vec(),
        wait: Some(duration(wait)),
    }
}

/// `wait` as the protocol's Duration. A wait past its range is the longest
/// it names; the server bounds a wait anyway.
fn duration(wait: std::time::Duration) -> prost_types::Duration {
    prost_types::Duration {
        seconds: i64::try_from(wait.as_secs()).unwrap_or(i64::MAX),
        // Below a second: always under 1e9, which fits i32.
        nanos: i32::try_from(wait.subsec_nanos()).unwrap_or(0),
    }
}

/// A stored property of type `scalar`; `required` refuses a write without a
/// non-null value.
pub fn property(name: impl Into<String>, scalar: ScalarType, required: bool) -> PropertyDefinition {
    PropertyDefinition {
        name: name.into(),
        r#type: Some(PropertyType {
            r#type: Some(property_type::Type::Scalar(scalar as i32)),
        }),
        required,
        default_value: None,
    }
}

/// A type label definition with `properties`, validated and stored as
/// `mode` says. Created when absent, kept when equal.
pub fn label(
    name: impl Into<String>,
    mode: SchemaMode,
    properties: Vec<PropertyDefinition>,
) -> LabelDeclaration {
    LabelDeclaration {
        name: name.into(),
        properties,
        schema_mode: mode as i32,
        kind: LabelKind::Type as i32,
        ..LabelDeclaration::default()
    }
}

/// A named constraint of `kind` on `label`'s `properties`.
pub fn constraint<I, S>(
    name: impl Into<String>,
    kind: ConstraintKind,
    label: impl Into<String>,
    properties: I,
) -> ConstraintDeclaration
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    ConstraintDeclaration {
        name: name.into(),
        target: Some(constraint_declaration::Target::Label(label.into())),
        properties: properties.into_iter().map(Into::into).collect(),
        kind: kind as i32,
        ..ConstraintDeclaration::default()
    }
}

/// A uniqueness named `name`: no two nodes of `label` share the values of
/// `properties`.
pub fn unique<I, S>(
    name: impl Into<String>,
    label: impl Into<String>,
    properties: I,
) -> ConstraintDeclaration
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    constraint(name, ConstraintKind::Unique, label, properties)
}

/// A node key named `name`: every one of `properties` present and not null
/// on every node of `label`, and their values unique.
pub fn node_key<I, S>(
    name: impl Into<String>,
    label: impl Into<String>,
    properties: I,
) -> ConstraintDeclaration
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    constraint(name, ConstraintKind::NodeKey, label, properties)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
