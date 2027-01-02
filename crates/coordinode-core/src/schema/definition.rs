//! Graph schema: label and edge type declarations with property definitions.
//!
//! Schema is declared per label (node type) and per edge type. Every node has
//! exactly one primary label. Properties have declared types, requiredness
//! and defaults; uniqueness and the other named constraints of a label are
//! separate [`NodeConstraint`]s.
//!
//! Schema is stored in the `schema:` partition and cached in memory.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::graph::types::{Value, VectorMetric};
use crate::index::identity::GenerationId;
use crate::schema::computed::ComputedSpec;
use crate::schema::label_id::ImplicationState;
use crate::schema::names::{quoted, quoted_parts};

mod held;

/// Fields the engine writes itself into every version of a temporal node:
/// the system-time stamp and a deletion's tombstone flag. A label definition
/// cannot declare them and no user write may set them, so a check of stored
/// versions against a definition leaves them out.
pub const TEMPORAL_ENGINE_FIELDS: [&str; 2] = ["__ingestion_ts__", "__deleted__"];

/// A property definition within a label or edge type schema.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PropertyDef {
    /// Property name (for display; storage uses interned field ID).
    pub name: String,

    /// The declared type of this property.
    pub property_type: PropertyType,

    /// Whether this property is required (NOT NULL).
    pub not_null: bool,

    /// Default value (if any). Applied when the property is missing on read.
    pub default: Option<Value>,

    /// For a DOCUMENT property, the lists inside it whose members are
    /// unordered: each a path of fields leading to the list, a list on the
    /// way standing for every one of its elements, the empty path for the
    /// value itself. Such a list holds each member once and is the same as
    /// another holding the same members in any order.
    #[serde(default)]
    pub unordered: Vec<Vec<String>>,
}

/// The most unordered lists one property may declare, and the most fields
/// one of their paths may name.
pub const MAX_UNORDERED_PATHS: usize = 64;

impl PropertyDef {
    /// Create a simple property definition with no constraints.
    pub fn new(name: impl Into<String>, property_type: PropertyType) -> Self {
        Self {
            name: name.into(),
            property_type,
            not_null: false,
            default: None,
            unordered: Vec::new(),
        }
    }

    /// Declare the list at `path` below this DOCUMENT property a list of
    /// unordered members.
    #[must_use]
    pub fn with_unordered_members<S: Into<String>>(
        mut self,
        path: impl IntoIterator<Item = S>,
    ) -> Self {
        self.unordered
            .push(path.into_iter().map(Into::into).collect());
        self
    }

    /// What is wrong with the unordered lists this property declares, if
    /// anything: declared on another type than DOCUMENT, too many, a path
    /// too long or naming an empty field, or one path declared twice.
    pub fn unordered_error(&self) -> Option<String> {
        if self.unordered.is_empty() {
            return None;
        }
        let name = quoted(&self.name);
        if self.property_type != PropertyType::Document {
            return Some(format!(
                "property `{name}` is {}: only a DOCUMENT property declares unordered members",
                self.property_type
            ));
        }
        if self.unordered.len() > MAX_UNORDERED_PATHS {
            return Some(format!(
                "property `{name}` declares {} lists of unordered members, more than {MAX_UNORDERED_PATHS}",
                self.unordered.len()
            ));
        }
        for (at, path) in self.unordered.iter().enumerate() {
            if path.len() > MAX_UNORDERED_PATHS || path.iter().any(String::is_empty) {
                return Some(format!(
                    "property `{name}` declares unordered members at a path naming an empty field \
                     or more than {MAX_UNORDERED_PATHS} fields"
                ));
            }
            if self.unordered[..at].contains(path) {
                let dotted = path.iter().enumerate().flat_map(|(at, field)| {
                    let dot = if at == 0 { "" } else { "." };
                    [dot, field.as_str()]
                });
                return Some(format!(
                    "property `{name}` declares unordered members at `{}` twice",
                    quoted_parts(dotted)
                ));
            }
        }
        None
    }

    /// Set NOT NULL constraint.
    pub fn not_null(mut self) -> Self {
        self.not_null = true;
        self
    }

    /// Set a default value.
    pub fn with_default(mut self, value: Value) -> Self {
        self.default = Some(value);
        self
    }

    /// Whether this property is a COMPUTED (read-only, evaluated at query time).
    pub fn is_computed(&self) -> bool {
        matches!(self.property_type, PropertyType::Computed(_))
    }

    /// Create a COMPUTED property definition.
    ///
    /// COMPUTED properties are always read-only and cannot have NOT NULL or UNIQUE.
    pub fn computed(name: impl Into<String>, spec: ComputedSpec) -> Self {
        Self {
            name: name.into(),
            property_type: PropertyType::Computed(spec),
            not_null: false,
            default: None,
            unordered: Vec::new(),
        }
    }
}

/// The declared type of a property.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum PropertyType {
    String,
    Int,
    Float,
    Bool,
    Timestamp,
    Vector {
        dimensions: u32,
        metric: VectorMetric,
    },
    Blob,
    Array(Box<PropertyType>),
    Map,
    Geo,
    Binary,
    /// Arbitrary nested document (rmpv::Value). No type validation.
    Document,
    /// Query-time evaluated field. Stored as metadata in schema, not per-node.
    /// Read-only — SET on COMPUTED properties is rejected at write time.
    Computed(ComputedSpec),
}

/// The most arrays a declared property type may nest. Deeper declarations
/// are refused where a type enters the engine, so every type the engine
/// holds, encodes or reads back stays within it.
pub const MAX_ARRAY_NESTING: usize = 32;

impl PropertyType {
    /// How many arrays wrap the type, and the type they wrap, which is not an
    /// array. Walks the chain without recursion.
    pub fn array_nesting(&self) -> (usize, &PropertyType) {
        let mut depth = 0;
        let mut base = self;
        while let Self::Array(element) = base {
            depth += 1;
            base = element;
        }
        (depth, base)
    }

    /// As [`Self::array_nesting`], taking the type apart: the base is moved
    /// out, nothing is copied.
    pub fn into_array_nesting(self) -> (usize, PropertyType) {
        let mut depth = 0;
        let mut base = self;
        while let Self::Array(element) = base {
            depth += 1;
            base = *element;
        }
        (depth, base)
    }

    /// `base` wrapped in `depth` arrays.
    #[must_use]
    pub fn in_arrays(base: PropertyType, depth: usize) -> Self {
        (0..depth).fold(base, |inner, _| Self::Array(Box::new(inner)))
    }

    /// The scalar type a DDL type name denotes, in the cypher, SQL or Neo4j
    /// spelling, any case; `None` for an unknown name and for the types that
    /// take parameters (vectors, arrays, computed properties).
    pub fn from_type_name(name: &str) -> Option<Self> {
        Some(match name.to_ascii_uppercase().as_str() {
            "BIGINT" | "INT" | "INTEGER" | "SMALLINT" => Self::Int,
            "FLOAT" | "DOUBLE" | "REAL" => Self::Float,
            "STRING" | "TEXT" | "VARCHAR" => Self::String,
            "BOOL" | "BOOLEAN" => Self::Bool,
            "TIMESTAMP" => Self::Timestamp,
            "BLOB" => Self::Blob,
            "BINARY" => Self::Binary,
            "GEO" | "POINT" => Self::Geo,
            "MAP" => Self::Map,
            "DOCUMENT" => Self::Document,
            _ => return None,
        })
    }
}

impl std::fmt::Display for PropertyType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::String => write!(f, "STRING"),
            Self::Int => write!(f, "INT"),
            Self::Float => write!(f, "FLOAT"),
            Self::Bool => write!(f, "BOOL"),
            Self::Timestamp => write!(f, "TIMESTAMP"),
            Self::Vector { dimensions, metric } => write!(f, "VECTOR({dimensions}, {metric:?})"),
            Self::Blob => write!(f, "BLOB"),
            Self::Array(elem) => write!(f, "ARRAY<{elem}>"),
            Self::Map => write!(f, "MAP"),
            Self::Geo => write!(f, "GEO"),
            Self::Binary => write!(f, "BINARY"),
            Self::Document => write!(f, "DOCUMENT"),
            Self::Computed(spec) => write!(f, "COMPUTED({spec:?})"),
        }
    }
}

/// Schema mode controlling the balance between type safety and flexibility.
///
/// Set per label via `ALTER LABEL SET SCHEMA mode`. Affects write-path
/// validation, field interning, and storage layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SchemaMode {
    /// All properties must be declared in schema. Undeclared properties rejected.
    /// Full field name interning (80% key storage reduction).
    #[default]
    Strict,

    /// Declared properties typed and interned. Undeclared properties accepted
    /// without type validation, stored in `_extra` overflow map (string keys,
    /// no interning). +10-20% storage for undeclared properties.
    Validated,

    /// No schema declaration required. All properties stored as MessagePack
    /// with string keys (no interning). +80% storage overhead vs Strict.
    Flexible,
}

impl SchemaMode {
    /// Whether this mode rejects undeclared properties.
    pub fn rejects_unknown(&self) -> bool {
        matches!(self, Self::Strict)
    }

    /// Whether this mode interns all field names.
    pub fn full_interning(&self) -> bool {
        matches!(self, Self::Strict)
    }

    /// Whether declared properties get type validation.
    pub fn validates_declared(&self) -> bool {
        matches!(self, Self::Strict | Self::Validated)
    }
}

impl std::fmt::Display for SchemaMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Strict => write!(f, "STRICT"),
            Self::Validated => write!(f, "VALIDATED"),
            Self::Flexible => write!(f, "FLEXIBLE"),
        }
    }
}

/// Placement policy controlling how nodes of a label are distributed across
/// shard groups in EE. CE single-shard deployments always use `NodeId`.
///
/// Declared explicitly at label creation: there is no default, every label
/// declares its placement strategy at creation time.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PlacementPolicy {
    /// Graph-style placement: `hash(NodeId) mod N_shards`. Edges co-locate
    /// with source nodes by default. Suitable for traversal-heavy workloads.
    NodeId,

    /// Document-style placement: `hash(<property_value>) mod N_shards`. Nodes
    /// sharing a shard-key value land on the same shard. Suitable for point
    /// and filtered queries on the shard-key property.
    Hash(String),

    /// Range placement: `<property_value>` partitioned into contiguous ranges,
    /// each assigned to a shard. Suitable for time-series and sorted-scan
    /// workloads.
    Range(String),
}

/// State of a shard key in a label's lifecycle.
///
/// Multi-key coexistence: during a lazy re-shard, a label has one
/// PRIMARY (where new writes route) plus optionally one LEGACY (where
/// pre-migration data still lives). The A-strict baseline allows at most one
/// LEGACY at a time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShardKeyState {
    /// New writes route by this key.
    Primary,
    /// Pre-existing data still routed here; migration in progress to PRIMARY.
    Legacy,
}

/// Kind of placement function for a shard key.
///
/// Mirrors `PlacementPolicy` variants but per-shard-key in the lazy-migration
/// list, because primary and legacy keys may use different placement kinds
/// (e.g., migrating from `Hash(customer_id)` to `Range(region)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlacementKind {
    NodeId,
    Hash,
    Range,
}

/// A single entry in a label's `shard_keys` list.
///
/// The list is `[PRIMARY]` in steady state and `[PRIMARY, LEGACY]` during
/// a lazy re-shard (one migration in flight, A-strict baseline).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShardKeySpec {
    /// Property name (e.g., `customer_id`). For `PlacementKind::NodeId` this
    /// is the sentinel `__node_id__`.
    pub property: String,

    /// Whether this key is the primary (new writes) or legacy (pre-migration).
    pub state: ShardKeyState,

    /// Placement function for this shard key.
    pub kind: PlacementKind,

    /// LabelSchema revision at which this key entered its current state. Used
    /// for audit and reversibility (`RESTORE_KEY(<revision>)`).
    pub since_revision: u64,
}

impl ShardKeySpec {
    /// Build the canonical "no-op" PRIMARY entry for a `NodeId` placement
    /// — the default for newly created labels in CE and for any EE label
    /// that hasn't been re-sharded.
    pub fn primary_node_id(revision: u64) -> Self {
        Self {
            property: "__node_id__".to_string(),
            state: ShardKeyState::Primary,
            kind: PlacementKind::NodeId,
            since_revision: revision,
        }
    }
}

/// Physical storage layout for a relational TABLE label. Orthogonal to
/// the logical model: a table declares its layout independently of its schema.
/// Only meaningful for table labels (those with a non-empty primary key); plain
/// graph labels are always row-stored on the node path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum StorageLayout {
    /// One MessagePack record per row on the existing node path. Best for OLTP
    /// point reads, updates, and whole-row reads. The default.
    #[default]
    Row,
    /// Rows stored in the engine's native columnar block type (per-column
    /// chunks, zone maps, vectorized scan). Best for analytical scans over a
    /// few columns of many rows. Each columnar table owns its own columnar
    /// tree.
    Columnar,
}

/// Schema definition for a node label.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LabelSchema {
    /// Label name (e.g., "User", "Movie").
    pub name: String,

    /// Property definitions, ordered by field name.
    pub properties: BTreeMap<String, PropertyDef>,

    /// Schema mode controlling validation and interning behavior.
    pub mode: SchemaMode,

    /// Placement policy for this label. Declared explicitly at creation time
    /// (no default). CE always declares `NodeId`; EE labels may declare
    /// `NodeId` (graph default), `Hash(prop)`, or `Range(prop)`.
    pub placement: PlacementPolicy,

    /// Multi-key list for lazy re-sharding. Always contains at least
    /// one PRIMARY entry. During a lazy migration also contains one LEGACY
    /// entry. CE labels carry `[primary_node_id(1)]` permanently.
    pub shard_keys: Vec<ShardKeySpec>,

    /// Schema snapshot revision. Every published change of the definition or
    /// of its constraints is a new revision, and a published revision is
    /// never rewritten. The revision is the key suffix for
    /// `schema:label:<name>:<revision>` and is what `current_revision`
    /// pointer names.
    ///
    /// Distinct from per-row data versioning: MVCC `commit_ts` (HLC) tracks
    /// data revisions at write granularity; `schema_revision` tracks DDL
    /// snapshots. Renaming follows the Postgres `pg_class.relrewrite` /
    /// Kubernetes `metadata.generation` convention — "revision" = DDL,
    /// "version" = data.
    pub schema_revision: u64,

    /// Bitemporal flag. When `true`, every node of this
    /// label carries the `(valid_from, valid_to)` valid-time interval and
    /// the engine-assigned `__ingestion_ts__` (HLC commit-ts), and the
    /// storage layer keeps one node record per `(node_id, valid_from)` so
    /// multiple versions of the same logical node coexist. Immutable for
    /// the lifetime of the label — toggling on an existing label is
    /// rejected at DDL time; re-creation via a new label is the migration
    /// path. Default: `false` (point-in-time only, MVCC history alone).
    pub temporal: bool,

    /// Declared key columns of a relational TABLE, in declaration order
    /// (composite keys allowed). Read through [`LabelSchema::table_key`].
    #[serde(default)]
    primary_key: Vec<String>,

    /// Physical storage layout for a table label. `Row` (default) stores
    /// each row on the node path; `Columnar` stores rows in the engine's native
    /// columnar block type. Ignored for non-table labels.
    #[serde(default)]
    pub storage_layout: StorageLayout,

    /// A TABLE declared without key columns, whose rows are keyed by their
    /// NodeId. Read through [`LabelSchema::table_key`].
    #[serde(default)]
    keyed_by_row_id: bool,

    /// Named constraints on the nodes of this label, in creation order. Part
    /// of the schema revision, so enabling one binds the revision that every
    /// writer validated under. Read through [`LabelSchema::constraints`].
    #[serde(default)]
    constraints: Vec<NodeConstraint>,

    /// Type facts published but not yet in force: the stored nodes are still
    /// being proved against them. The facts above stay the ones in force
    /// until the proof activates the candidate; every write meanwhile must
    /// satisfy both. Read through [`LabelSchema::candidate`].
    #[serde(default)]
    candidate: Option<LabelCandidate>,

    /// Whether this label is a node's type or only classifies it. Read
    /// through [`LabelSchema::kind`].
    #[serde(default)]
    kind: LabelKind,

    /// The labels a node of this type carries with it, as declared (the
    /// engine writes their transitive closure). Sorted, without duplicates;
    /// empty for an auxiliary label. Read through [`LabelSchema::implies`].
    #[serde(default)]
    implies: Vec<String>,

    /// How the canonical history of a temporal type is laid out: where new
    /// assertions are written, and the target an online rewrite moves the
    /// stored history to. Where a given snapshot reads is decided by the
    /// history's own published directory, never by this field. Read through
    /// [`LabelSchema::history_layout`].
    #[serde(default)]
    history_layout: crate::graph::node_history::HistoryLayout,
}

/// What a label is to the nodes carrying it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LabelKind {
    /// Carries the schema, mode and placement. A node carries exactly one
    /// type label as its primary label, besides the labels that one implies.
    /// A label used without a declaration is a FLEXIBLE type label.
    #[default]
    Type,
    /// Declares no properties and only classifies (scope, role, tag); never
    /// a node's only label.
    Auxiliary,
}

/// Type facts of a label published as a candidate, with the operation that
/// proves the stored nodes against them.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LabelCandidate {
    /// The property definitions the candidate declares.
    pub properties: BTreeMap<String, PropertyDef>,
    /// The schema mode it declares.
    pub mode: SchemaMode,
    /// The labels the type implies once the candidate is in force, sorted and
    /// deduplicated; `None` when the candidate leaves them as they are. A
    /// change is reconciled into the label lookup and every affected index
    /// before the candidate is put in force.
    #[serde(default)]
    pub implies: Option<Vec<String>>,
    /// The certification operation proving it.
    pub operation: GenerationId,
}

/// What a node constraint requires of the properties it names.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum ConstraintKind {
    /// No two nodes share the values; a node missing any of them is not
    /// constrained.
    Unique,
    /// The property is present and not null.
    NotNull,
    /// Every property is present and not null, and no two nodes share the
    /// values.
    NodeKey,
    /// A present, non-null value has this type.
    Type(PropertyType),
}

impl std::fmt::Display for ConstraintKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unique => write!(f, "UNIQUE"),
            Self::NotNull => write!(f, "NOT NULL"),
            Self::NodeKey => write!(f, "NODE KEY"),
            Self::Type(t) => write!(f, "TYPE {t}"),
        }
    }
}

/// Where a constraint is in its life.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ConstraintState {
    /// Published and enforced on every write, while its index is still being
    /// validated against the stored data: the guarantee over that data is
    /// not established yet. The build doing it is an operation of its own:
    /// an interrupted one is taken up again, and its outcome makes the
    /// constraint active or withdraws it.
    Validating,
    /// Validated against the stored data and enforced on every write.
    Active,
}

impl core::fmt::Display for ConstraintState {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Validating => "VALIDATING",
            Self::Active => "ACTIVE",
        })
    }
}

/// A named constraint on the nodes whose primary label is the schema's label.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NodeConstraint {
    /// The constraint name, unique in the database. A uniqueness or key
    /// constraint's index carries the same name.
    pub name: String,
    /// The constrained properties, in declaration order.
    pub properties: Vec<String>,
    /// What the constraint requires.
    pub kind: ConstraintKind,
    /// Where it is in its life.
    pub state: ConstraintState,
    /// The nodes it constrains, when not every node of the label: a
    /// uniqueness declared by a partial unique index holds only among the
    /// nodes its predicate admits, and the index it owns has that filter.
    pub scope: Option<crate::index::filter::PartialFilter>,
}

impl NodeConstraint {
    /// Whether every constrained property must be present and not null.
    pub fn requires_presence(&self) -> bool {
        matches!(self.kind, ConstraintKind::NotNull | ConstraintKind::NodeKey)
    }

    /// Whether the constraint owns the unique index named after it.
    pub fn owns_index(&self) -> bool {
        matches!(self.kind, ConstraintKind::Unique | ConstraintKind::NodeKey)
    }

    /// Whether the constraint checks each node on its own (presence or
    /// type), as opposed to only across nodes through its index.
    pub fn checks_each_node(&self) -> bool {
        !matches!(self.kind, ConstraintKind::Unique)
    }

    /// Whether `other` requires the same thing of the same properties of
    /// the same nodes.
    pub fn same_requirement(&self, other: &NodeConstraint) -> bool {
        self.kind == other.kind && self.properties == other.properties && self.scope == other.scope
    }
}

/// How a relational TABLE addresses its rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableKey<'a> {
    /// No declared key: a row is addressed by its NodeId, and every insert is
    /// a new row.
    RowId,
    /// Declared key columns: the key is unique across the table and never
    /// changes for a row; inserting an existing key is refused.
    Columns(&'a [String]),
}

impl LabelSchema {
    /// Create a new label schema with the given placement policy.
    ///
    /// `placement` is mandatory — there is no default. CE callers pass
    /// `PlacementPolicy::NodeId`; EE may pass any variant.
    pub fn new(name: impl Into<String>, placement: PlacementPolicy) -> Self {
        let initial_kind = match &placement {
            PlacementPolicy::NodeId => PlacementKind::NodeId,
            PlacementPolicy::Hash(_) => PlacementKind::Hash,
            PlacementPolicy::Range(_) => PlacementKind::Range,
        };
        let initial_property = match &placement {
            PlacementPolicy::NodeId => "__node_id__".to_string(),
            PlacementPolicy::Hash(p) | PlacementPolicy::Range(p) => p.clone(),
        };
        let primary = ShardKeySpec {
            property: initial_property,
            state: ShardKeyState::Primary,
            kind: initial_kind,
            since_revision: 1,
        };
        Self {
            name: name.into(),
            properties: BTreeMap::new(),
            mode: SchemaMode::default(),
            placement,
            shard_keys: vec![primary],
            schema_revision: 1,
            temporal: false,
            primary_key: Vec::new(),
            storage_layout: StorageLayout::Row,
            keyed_by_row_id: false,
            constraints: Vec::new(),
            candidate: None,
            kind: LabelKind::Type,
            implies: Vec::new(),
            history_layout: crate::graph::node_history::HistoryLayout::Entity,
        }
    }

    /// The layout new history assertions of this temporal type are written
    /// in, and the target of an online rewrite of its stored history.
    pub fn history_layout(&self) -> crate::graph::node_history::HistoryLayout {
        self.history_layout
    }

    /// Set the layout of this temporal type's history. Only for a definition
    /// being published by the statement that changes it; the stored history
    /// moves to it online.
    pub fn set_history_layout(&mut self, layout: crate::graph::node_history::HistoryLayout) {
        self.history_layout = layout;
    }

    /// Whether this label is a type or an auxiliary label.
    pub fn kind(&self) -> LabelKind {
        self.kind
    }

    /// Whether this label only classifies nodes and never types one.
    pub fn is_auxiliary(&self) -> bool {
        self.kind == LabelKind::Auxiliary
    }

    /// Make this label auxiliary. Only for a definition being created; what
    /// it may then declare is checked by [`crate::schema::labels`]. It never
    /// types a node, so it validates nothing: its mode is FLEXIBLE.
    pub fn set_auxiliary(&mut self) {
        self.kind = LabelKind::Auxiliary;
        self.mode = SchemaMode::Flexible;
    }

    /// The labels this type names in `IMPLIES`, sorted.
    pub fn implies(&self) -> &[String] {
        &self.implies
    }

    /// Declare the labels this type implies. Order and repeats do not
    /// matter: the list is kept sorted and without duplicates, so equal
    /// declarations encode to equal bytes.
    pub fn set_implies(&mut self, labels: Vec<String>) {
        self.replace_implies(labels);
    }

    /// [`Self::set_implies`], giving back the list it replaces.
    pub fn replace_implies(&mut self, mut labels: Vec<String>) -> Vec<String> {
        labels.sort_unstable();
        labels.dedup();
        core::mem::replace(&mut self.implies, labels)
    }

    /// The type facts published but not yet in force, if any.
    pub fn candidate(&self) -> Option<&LabelCandidate> {
        self.candidate.as_ref()
    }

    /// Publish `candidate` beside the facts in force. The caller bumps the
    /// revision: writers from it on satisfy both.
    pub fn set_candidate(&mut self, candidate: LabelCandidate) {
        self.candidate = Some(candidate);
    }

    /// Withdraw the candidate, leaving the facts in force as they are.
    pub fn take_candidate(&mut self) -> Option<LabelCandidate> {
        self.candidate.take()
    }

    /// Put the candidate's facts in force. `false` when there is none. The
    /// caller bumps the revision.
    pub fn activate_candidate(&mut self) -> bool {
        let Some(candidate) = self.candidate.take() else {
            return false;
        };
        self.properties = candidate.properties;
        self.mode = candidate.mode;
        if let Some(implies) = candidate.implies {
            self.set_implies(implies);
        }
        true
    }

    /// Whether the candidate changes what the type implies.
    pub fn candidate_changes_implies(&self) -> bool {
        self.candidate
            .as_ref()
            .and_then(|c| c.implies.as_deref())
            .is_some_and(|implies| implies != self.implies.as_slice())
    }

    /// Every label this type directly implies under some interpretation of
    /// it: those in force, and those only its candidate adds, sorted by name.
    /// What the type's reverse implication records hold.
    pub fn implications(&self) -> BTreeMap<&str, ImplicationState> {
        self.declared_implications().states()
    }

    /// The lists [`Self::implications`] is made of, as declared.
    pub fn declared_implications(&self) -> DeclaredImplications<'_> {
        DeclaredImplications {
            in_force: &self.implies,
            candidate: self
                .candidate
                .as_ref()
                .and_then(|c| Some((c.operation, c.implies.as_deref()?))),
        }
    }

    /// This definition as it would be with its candidate in force: what a
    /// write must also satisfy while the candidate is proved. `None` without
    /// a candidate.
    pub fn candidate_schema(&self) -> Option<Self> {
        self.candidate.as_ref()?;
        let mut schema = self.clone();
        schema.activate_candidate().then_some(schema)
    }

    /// Whether this definition does nothing to `earlier` but decide its
    /// candidate: in force now or withdrawn, and with it the presence and
    /// type constraints the same proof was to establish. A node that
    /// satisfied `earlier` and its candidate satisfies this one. Neither is
    /// copied: both are taken apart.
    pub fn only_settles(mut self, mut earlier: Self) -> bool {
        let candidate = earlier.candidate.take();
        if candidate.is_none() || self.candidate.is_some() {
            return false;
        }
        let proved_with_it = |c: &NodeConstraint| {
            c.state == ConstraintState::Validating && c.checks_each_node() && !c.owns_index()
        };
        earlier.schema_revision = self.schema_revision;
        // The constraints are compared apart from the rest, for each outcome
        // leaves its own of them.
        let now = core::mem::take(&mut self.constraints);
        let mut before = core::mem::take(&mut earlier.constraints);

        let withdrawn = before.iter().filter(|c| !proved_with_it(c)).eq(now.iter());
        if withdrawn && self == earlier {
            return true;
        }
        earlier.candidate = candidate;
        earlier.activate_candidate();
        for constraint in &mut before {
            if proved_with_it(constraint) {
                constraint.state = ConstraintState::Active;
            }
        }
        before == now && self == earlier
    }

    /// Whether some stored node could break this definition. A FLEXIBLE one
    /// checks only NOT NULL and the per-node constraints; without either it
    /// admits every node, so putting it in force needs no proof. Uniqueness
    /// is proved by its constraint's index build, not here.
    pub fn can_refuse_nodes(&self) -> bool {
        self.facts_can_refuse_nodes()
            || self
                .constraints
                .iter()
                .any(NodeConstraint::checks_each_node)
    }

    /// Whether the type facts alone, without the constraints, could refuse
    /// some stored node: what decides whether new facts need a proof before
    /// they are put in force.
    pub fn facts_can_refuse_nodes(&self) -> bool {
        self.mode.validates_declared()
            || self.mode.rejects_unknown()
            || self
                .properties
                .values()
                .any(|p| (p.not_null && p.default.is_none()) || !p.unordered.is_empty())
    }

    /// The type facts a declaration is compared with: the candidate's while
    /// one is published, else the facts in force.
    pub fn declared_facts(&self) -> (&BTreeMap<String, PropertyDef>, SchemaMode) {
        match &self.candidate {
            Some(candidate) => (&candidate.properties, candidate.mode),
            None => (&self.properties, self.mode),
        }
    }

    /// Whether `declaration` states what this definition is declared as
    /// already: the same facts, those of the candidate while one is
    /// published. A declaration states neither the placement, which the
    /// catalog assigns, nor the revision, nor constraints, which are declared
    /// apart; one that carries constraints states something else.
    pub fn is_declared_by(&self, declaration: &LabelSchema) -> bool {
        let Self {
            name,
            properties,
            mode,
            placement: _,
            shard_keys: _,
            schema_revision: _,
            temporal,
            primary_key,
            storage_layout,
            keyed_by_row_id,
            constraints,
            candidate,
            kind,
            implies,
            history_layout,
        } = declaration;
        let declared_implies = self
            .candidate
            .as_ref()
            .and_then(|c| c.implies.as_ref())
            .unwrap_or(&self.implies);
        constraints.is_empty()
            && candidate.is_none()
            && *name == self.name
            && (properties, *mode) == self.declared_facts()
            && implies == declared_implies
            && *kind == self.kind
            && *temporal == self.temporal
            && *primary_key == self.primary_key
            && *storage_layout == self.storage_layout
            && *keyed_by_row_id == self.keyed_by_row_id
            && *history_layout == self.history_layout
    }

    /// Take over from `earlier`, the definition this one replaces, what a
    /// declaration does not state: its placement and its constraints.
    /// Nothing is copied; `earlier` is left without them.
    pub fn succeed(&mut self, earlier: &mut LabelSchema) {
        core::mem::swap(&mut self.placement, &mut earlier.placement);
        core::mem::swap(&mut self.shard_keys, &mut earlier.shard_keys);
        core::mem::swap(&mut self.constraints, &mut earlier.constraints);
    }

    /// The constraints on this label's nodes, in creation order.
    pub fn constraints(&self) -> &[NodeConstraint] {
        &self.constraints
    }

    /// The constraint named `name`, if this label has it.
    pub fn constraint(&self, name: &str) -> Option<&NodeConstraint> {
        self.constraints.iter().find(|c| c.name == name)
    }

    /// The constraint named `name`, to change its state.
    pub fn constraint_mut(&mut self, name: &str) -> Option<&mut NodeConstraint> {
        self.constraints.iter_mut().find(|c| c.name == name)
    }

    /// Add a constraint. The caller bumps the revision: a new constraint
    /// changes what a write must satisfy.
    pub fn add_constraint(&mut self, constraint: NodeConstraint) {
        self.constraints.push(constraint);
    }

    /// [`Self::add_constraint`], with `charge` paying for the place it takes
    /// before that is allocated; what the constraint itself holds is the
    /// caller's to pay for.
    ///
    /// # Errors
    ///
    /// [`BudgetStop::Memory`](crate::budget::BudgetStop::Memory); the
    /// definition is as it was.
    pub fn add_constraint_within(
        &mut self,
        constraint: NodeConstraint,
        charge: &mut crate::budget::MemoryCharge<'_>,
    ) -> Result<(), crate::budget::BudgetStop> {
        crate::budget::push_charged(&mut self.constraints, constraint, charge)
    }

    /// Remove the constraint named `name`, returning it.
    pub fn remove_constraint(&mut self, name: &str) -> Option<NodeConstraint> {
        let at = self.constraints.iter().position(|c| c.name == name)?;
        Some(self.constraints.remove(at))
    }

    /// Why `constraint` cannot hold under this definition, or `None` when it
    /// can: it names a computed property, requires a type other than the one
    /// declared, or requires a property a STRICT label never stores.
    pub fn constraint_conflict(&self, constraint: &NodeConstraint) -> Option<String> {
        for name in &constraint.properties {
            match self.properties.get(name) {
                Some(p) if p.is_computed() => {
                    return Some(format!(
                        "property `{name}` of :{} is computed and cannot be constrained",
                        self.name
                    ));
                }
                Some(p) => {
                    if let ConstraintKind::Type(required) = &constraint.kind
                        && &p.property_type != required
                    {
                        return Some(format!(
                            "property `{name}` of :{} is declared {}, so a value of type \
                             {required} can never be stored",
                            self.name, p.property_type
                        ));
                    }
                }
                None if self.is_strict() && constraint.requires_presence() => {
                    return Some(format!(
                        "the STRICT label :{} does not declare `{name}`, so no node can carry it",
                        self.name
                    ));
                }
                None => {}
            }
        }
        None
    }

    /// How this label addresses its rows when it is a relational TABLE;
    /// `None` for a plain graph label.
    pub fn table_key(&self) -> Option<TableKey<'_>> {
        if !self.primary_key.is_empty() {
            Some(TableKey::Columns(&self.primary_key))
        } else if self.keyed_by_row_id {
            Some(TableKey::RowId)
        } else {
            None
        }
    }

    /// Whether this label is a relational TABLE.
    pub fn is_table(&self) -> bool {
        self.table_key().is_some()
    }

    /// The declared key columns; empty for a table keyed by row id and for a
    /// graph label.
    pub fn key_columns(&self) -> &[String] {
        &self.primary_key
    }

    /// Whether this table stores its rows in the columnar layout.
    pub fn is_columnar(&self) -> bool {
        self.storage_layout == StorageLayout::Columnar
    }

    /// Mark this label as a relational TABLE keyed by `columns`, or by row id
    /// when `columns` is empty.
    pub fn make_table(&mut self, columns: Vec<String>) {
        self.keyed_by_row_id = columns.is_empty();
        self.primary_key = columns;
    }

    /// Set the physical storage layout (only meaningful for a table).
    pub fn set_storage_layout(&mut self, layout: StorageLayout) {
        self.storage_layout = layout;
    }

    /// Convenience for CE call sites and tests: graph-default placement.
    pub fn new_node_id(name: impl Into<String>) -> Self {
        Self::new(name, PlacementPolicy::NodeId)
    }

    /// Set the bitemporal flag. The flag is immutable for
    /// the lifetime of an installed label — this setter is only for fresh
    /// schemas constructed in-memory by the DDL executor before the first
    /// `save_current_label_schema` call.
    pub fn set_temporal(&mut self, temporal: bool) {
        self.temporal = temporal;
    }

    /// Add a property definition. Mutates the current snapshot; does not
    /// bump `schema_revision` (revision changes only on placement/shard_keys/
    /// mode mutations).
    pub fn add_property(&mut self, prop: PropertyDef) {
        self.properties.insert(prop.name.clone(), prop);
    }

    /// Remove a property declaration (existing values remain on disk).
    /// Mutates the current snapshot without bumping `schema_revision`.
    pub fn remove_property(&mut self, name: &str) -> Option<PropertyDef> {
        self.properties.remove(name)
    }

    /// Get a property definition by name.
    pub fn get_property(&self, name: &str) -> Option<&PropertyDef> {
        self.properties.get(name)
    }

    /// Whether this label rejects unschematized properties (derived from
    /// `mode`, not stored separately).
    pub fn is_strict(&self) -> bool {
        matches!(self.mode, SchemaMode::Strict)
    }

    /// Set schema mode.
    pub fn set_mode(&mut self, mode: SchemaMode) {
        self.mode = mode;
    }

    /// Serialize to MessagePack.
    pub fn to_msgpack(&self) -> Result<Vec<u8>, rmp_serde::encode::Error> {
        rmp_serde::to_vec(self)
    }

    /// The length [`Self::to_msgpack`] encodes to, without encoding.
    pub fn encoded_len(&self) -> Result<usize, rmp_serde::encode::Error> {
        let mut told = crate::graph::doc_delta::EncodedLen(0);
        rmp_serde::encode::write(&mut told, self)?;
        Ok(told.0)
    }

    /// Deserialize from MessagePack.
    pub fn from_msgpack(data: &[u8]) -> Result<Self, rmp_serde::decode::Error> {
        #[cfg(feature = "count-decodes")]
        DEFINITIONS_DECODED.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        rmp_serde::from_slice(data)
    }

    /// The most memory [`Self::from_msgpack`] allocates for `data`, known
    /// from its length alone, so it can be paid for before the decoding. What
    /// the definition holds of it afterwards is [`Self::held_bytes`].
    pub fn decode_bound(data: &[u8]) -> usize {
        // A constraint takes seventeen bytes at least: a header, an empty
        // name, an empty list, the names of its kind and of its state, and no
        // scope.
        const CONSTRAINTS: usize = (3 * size_of::<NodeConstraint>()).div_ceil(17);
        const PER_BYTE: usize = if CONSTRAINTS > DECODED_PER_BYTE {
            CONSTRAINTS
        } else {
            DECODED_PER_BYTE
        };
        // The properties in force and the candidate's.
        data.len() * PER_BYTE + 2 * PROPERTY_NODE
    }

    /// The kind and the implied labels of the definition encoded in `data`,
    /// with its candidate in force when `candidate`, as
    /// [`Self::from_msgpack`] followed by [`Self::candidate_schema`] would
    /// give them: every other field is skipped unread, nothing of it
    /// allocated.
    ///
    /// # Errors
    ///
    /// The bytes are not an encoded definition.
    pub fn implication_facts_from_msgpack(
        data: &[u8],
        candidate: bool,
    ) -> Result<ImplicationFacts, rmp_serde::decode::Error> {
        #[cfg(feature = "count-decodes")]
        DEFINITIONS_DECODED.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let view: ImplicationView = rmp_serde::from_slice(data)?;
        let implies = match view.candidate {
            Some(CandidateView {
                implies: Some(mut implies),
                ..
            }) if candidate => {
                // As putting the candidate in force declares them.
                implies.sort_unstable();
                implies.dedup();
                implies
            }
            _ => view.implies,
        };
        Ok(ImplicationFacts {
            kind: view.kind,
            implies,
        })
    }

    /// What the definition encoded in `data` implies, in force and with its
    /// candidate: every other field is skipped unread, nothing of it
    /// allocated.
    ///
    /// # Errors
    ///
    /// The bytes are not an encoded definition.
    pub fn implication_outcomes_from_msgpack(
        data: &[u8],
    ) -> Result<ImplicationOutcomes, rmp_serde::decode::Error> {
        #[cfg(feature = "count-decodes")]
        DEFINITIONS_DECODED.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        let view: ImplicationView = rmp_serde::from_slice(data)?;
        Ok(ImplicationOutcomes {
            in_force: view.implies,
            candidate: view.candidate.map(|c| (c.operation, c.implies)),
        })
    }

    /// How the rows of the label defined in `data` are kept, as
    /// [`Self::from_msgpack`] would give it: every other field is skipped
    /// unread, and nothing is allocated.
    ///
    /// # Errors
    ///
    /// The bytes are not an encoded definition.
    pub fn row_facts_from_msgpack(data: &[u8]) -> Result<RowFacts, rmp_serde::decode::Error> {
        let view: RowFactsView = rmp_serde::from_slice(data)?;
        Ok(RowFacts {
            temporal: view.temporal,
            columnar: view.storage_layout == StorageLayout::Columnar,
        })
    }

    /// An upper bound of the heap bytes
    /// [`Self::implication_facts_from_msgpack`] or
    /// [`Self::implication_outcomes_from_msgpack`] takes for the definition
    /// encoded in `data`, read from the lengths of its implied names alone:
    /// nothing allocated, every other field skipped, so properties or
    /// constraints however large count for nothing.
    ///
    /// # Errors
    ///
    /// The bytes are not an encoded definition.
    pub fn implication_facts_bound(data: &[u8]) -> Result<usize, rmp_serde::decode::Error> {
        let view: ImplicationSizeView = rmp_serde::from_slice(data)?;
        let candidate = view.candidate.and_then(|c| c.implies).unwrap_or_default();
        // The lists as decoded: each name's bytes, and twice a slot per name
        // for a list grown past what its decoder sets room for.
        Ok([view.implies, candidate]
            .iter()
            .map(|list| list.bytes + 2 * list.names * core::mem::size_of::<String>())
            .sum())
    }
}

#[cfg(feature = "count-decodes")]
static DEFINITIONS_DECODED: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// The label definitions this process decoded since the last call, whole or
/// for their implications alone. Process-wide: for a test in a process of its
/// own.
#[cfg(feature = "count-decodes")]
pub fn take_definitions_decoded() -> usize {
    DEFINITIONS_DECODED.swap(0, core::sync::atomic::Ordering::Relaxed)
}

/// What decides the labels a node of a label carries besides its stored
/// ones, as [`LabelSchema::implication_facts_from_msgpack`] reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImplicationFacts {
    /// The label's kind.
    pub kind: LabelKind,
    /// The labels it implies, as declared.
    pub implies: Vec<String>,
}

/// The labels a definition implies, in force and as its candidate declares
/// them, lent by whatever holds the definition. None by default.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DeclaredImplications<'a> {
    in_force: &'a [String],
    /// The operation proving the candidate and the list it declares; `None`
    /// also for a candidate that leaves the one in force.
    candidate: Option<(GenerationId, &'a [String])>,
}

impl<'a> DeclaredImplications<'a> {
    /// How many names both lists hold: no fewer than [`Self::states`] gives.
    pub fn names(&self) -> usize {
        self.in_force.len() + self.candidate.map_or(0, |(_, implies)| implies.len())
    }

    /// The labels of both lists; one that is in both comes twice.
    pub fn labels(&self) -> impl Iterator<Item = &'a str> {
        let candidate = self.candidate.map_or(&[][..], |(_, implies)| implies);
        self.in_force.iter().chain(candidate).map(String::as_str)
    }

    /// Every label implied under some outcome, sorted by name.
    pub fn states(&self) -> BTreeMap<&'a str, ImplicationState> {
        let mut implications: BTreeMap<&str, ImplicationState> = BTreeMap::new();
        if let Some((operation, implies)) = self.candidate {
            let state = ImplicationState::Candidate(operation);
            for label in implies {
                implications.insert(label, state);
            }
        }
        // One in force stays so whatever the candidate declares.
        for label in self.in_force {
            implications.insert(label, ImplicationState::Active);
        }
        implications
    }
}

/// The labels a definition implies under each outcome of its candidate, as
/// [`LabelSchema::implication_outcomes_from_msgpack`] reads them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImplicationOutcomes {
    in_force: Vec<String>,
    /// The operation proving the candidate, and what the candidate implies
    /// instead, unless it leaves that as it is.
    candidate: Option<(GenerationId, Option<Vec<String>>)>,
}

impl ImplicationOutcomes {
    /// Whether the definition carries a candidate being proved.
    #[must_use]
    pub fn has_candidate(&self) -> bool {
        self.candidate.is_some()
    }

    /// The lists as declared, as [`LabelSchema::declared_implications`] of
    /// the whole definition gives them.
    pub fn declared(&self) -> DeclaredImplications<'_> {
        DeclaredImplications {
            in_force: &self.in_force,
            candidate: self
                .candidate
                .as_ref()
                .and_then(|(operation, implies)| Some((*operation, implies.as_deref()?))),
        }
    }

    /// Every label implied under some outcome with when it is: `None` for
    /// whatever becomes of the candidate, else the operation proving it and
    /// whether the implication starts (`true`) or ends (`false`) with it.
    pub fn by_outcome(&self) -> impl Iterator<Item = (&str, Option<(GenerationId, bool)>)> {
        let change = self
            .candidate
            .as_ref()
            .and_then(|(operation, next)| Some((*operation, next.as_ref()?)));
        let in_force = self.in_force.iter().map(move |label| {
            let ends = change
                .filter(|(_, next)| !next.contains(label))
                .map(|(operation, _)| (operation, false));
            (label.as_str(), ends)
        });
        let starting = change.into_iter().flat_map(|(operation, next)| {
            next.iter()
                .filter(|label| !self.in_force.contains(label))
                .map(move |label| (label.as_str(), Some((operation, true))))
        });
        in_force.chain(starting)
    }
}

/// [`LabelSchema`] as encoded, every field but the implication's skipped.
/// The fields carry the definition's names and order, so either encoding
/// of a struct, as a list or as a map, reads the same fields.
#[derive(Deserialize)]
struct ImplicationView {
    #[serde(rename = "name")]
    _name: serde::de::IgnoredAny,
    #[serde(rename = "properties")]
    _properties: serde::de::IgnoredAny,
    #[serde(rename = "mode")]
    _mode: serde::de::IgnoredAny,
    #[serde(rename = "placement")]
    _placement: serde::de::IgnoredAny,
    #[serde(rename = "shard_keys")]
    _shard_keys: serde::de::IgnoredAny,
    #[serde(rename = "schema_revision")]
    _schema_revision: serde::de::IgnoredAny,
    #[serde(rename = "temporal")]
    _temporal: serde::de::IgnoredAny,
    #[serde(rename = "primary_key", default)]
    _primary_key: serde::de::IgnoredAny,
    #[serde(rename = "storage_layout", default)]
    _storage_layout: serde::de::IgnoredAny,
    #[serde(rename = "keyed_by_row_id", default)]
    _keyed_by_row_id: serde::de::IgnoredAny,
    #[serde(rename = "constraints", default)]
    _constraints: serde::de::IgnoredAny,
    #[serde(default)]
    candidate: Option<CandidateView>,
    #[serde(default)]
    kind: LabelKind,
    #[serde(default)]
    implies: Vec<String>,
    #[serde(rename = "history_layout", default)]
    _history_layout: serde::de::IgnoredAny,
}

/// How the rows of a label are kept, as
/// [`LabelSchema::row_facts_from_msgpack`] reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowFacts {
    /// A node keeps one row per version ([`LabelSchema::temporal`]).
    pub temporal: bool,
    /// The rows live in the label's own table
    /// ([`LabelSchema::is_columnar`]).
    pub columnar: bool,
}

/// [`LabelSchema`] as encoded, every field but those of [`RowFacts`] skipped.
#[derive(Deserialize)]
struct RowFactsView {
    #[serde(rename = "name")]
    _name: serde::de::IgnoredAny,
    #[serde(rename = "properties")]
    _properties: serde::de::IgnoredAny,
    #[serde(rename = "mode")]
    _mode: serde::de::IgnoredAny,
    #[serde(rename = "placement")]
    _placement: serde::de::IgnoredAny,
    #[serde(rename = "shard_keys")]
    _shard_keys: serde::de::IgnoredAny,
    #[serde(rename = "schema_revision")]
    _schema_revision: serde::de::IgnoredAny,
    temporal: bool,
    #[serde(rename = "primary_key", default)]
    _primary_key: serde::de::IgnoredAny,
    #[serde(default)]
    storage_layout: StorageLayout,
    #[serde(rename = "keyed_by_row_id", default)]
    _keyed_by_row_id: serde::de::IgnoredAny,
    #[serde(rename = "constraints", default)]
    _constraints: serde::de::IgnoredAny,
    #[serde(rename = "candidate", default)]
    _candidate: serde::de::IgnoredAny,
    #[serde(rename = "kind", default)]
    _kind: serde::de::IgnoredAny,
    #[serde(rename = "implies", default)]
    _implies: serde::de::IgnoredAny,
    #[serde(rename = "history_layout", default)]
    _history_layout: serde::de::IgnoredAny,
}

/// [`LabelSchema`] as encoded, its implied names measured and nothing kept.
#[derive(Deserialize)]
struct ImplicationSizeView {
    #[serde(rename = "name")]
    _name: serde::de::IgnoredAny,
    #[serde(rename = "properties")]
    _properties: serde::de::IgnoredAny,
    #[serde(rename = "mode")]
    _mode: serde::de::IgnoredAny,
    #[serde(rename = "placement")]
    _placement: serde::de::IgnoredAny,
    #[serde(rename = "shard_keys")]
    _shard_keys: serde::de::IgnoredAny,
    #[serde(rename = "schema_revision")]
    _schema_revision: serde::de::IgnoredAny,
    #[serde(rename = "temporal")]
    _temporal: serde::de::IgnoredAny,
    #[serde(rename = "primary_key", default)]
    _primary_key: serde::de::IgnoredAny,
    #[serde(rename = "storage_layout", default)]
    _storage_layout: serde::de::IgnoredAny,
    #[serde(rename = "keyed_by_row_id", default)]
    _keyed_by_row_id: serde::de::IgnoredAny,
    #[serde(rename = "constraints", default)]
    _constraints: serde::de::IgnoredAny,
    #[serde(default)]
    candidate: Option<CandidateSizeView>,
    #[serde(rename = "kind", default)]
    _kind: serde::de::IgnoredAny,
    #[serde(default)]
    implies: NamesSize,
    #[serde(rename = "history_layout", default)]
    _history_layout: serde::de::IgnoredAny,
}

/// [`LabelCandidate`] as encoded, its implied names measured.
#[derive(Deserialize)]
struct CandidateSizeView {
    #[serde(rename = "properties")]
    _properties: serde::de::IgnoredAny,
    #[serde(rename = "mode")]
    _mode: serde::de::IgnoredAny,
    #[serde(default)]
    implies: Option<NamesSize>,
    #[serde(rename = "operation")]
    _operation: serde::de::IgnoredAny,
}

/// How many names a list holds and their bytes, read without keeping any.
#[derive(Default, Clone, Copy)]
struct NamesSize {
    names: usize,
    bytes: usize,
}

impl<'de> Deserialize<'de> for NamesSize {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        /// One name, measured.
        struct NameLen(usize);
        impl<'de> Deserialize<'de> for NameLen {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                struct Len;
                impl serde::de::Visitor<'_> for Len {
                    type Value = NameLen;
                    fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                        f.write_str("a name")
                    }
                    fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<NameLen, E> {
                        Ok(NameLen(v.len()))
                    }
                }
                d.deserialize_str(Len)
            }
        }
        struct Sum;
        impl<'de> serde::de::Visitor<'de> for Sum {
            type Value = NamesSize;
            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("a list of names")
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<NamesSize, A::Error> {
                let mut size = NamesSize::default();
                while let Some(NameLen(len)) = seq.next_element()? {
                    size.names += 1;
                    size.bytes += len;
                }
                Ok(size)
            }
        }
        deserializer.deserialize_seq(Sum)
    }
}

/// [`LabelCandidate`] as encoded, all but its implications skipped.
#[derive(Deserialize)]
struct CandidateView {
    #[serde(rename = "properties")]
    _properties: serde::de::IgnoredAny,
    #[serde(rename = "mode")]
    _mode: serde::de::IgnoredAny,
    #[serde(default)]
    implies: Option<Vec<String>>,
    operation: GenerationId,
}

/// Placement policy for edges relative to their endpoint nodes.
///
/// Determines which shard's adjacency posting carries the edge's existence
/// entry when source and target are on different shards. Only meaningful in
/// EE multi-shard deployments; CE always co-locates because there is only
/// one shard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum EdgePlacement {
    /// Adjacency entry lives at the source node's shard. Forward traversal
    /// `(a)-[:T]->(b)` is local on the source shard; reverse traversal pays
    /// one cross-shard hop to locate the source shard.
    #[default]
    ColocateWithSource,

    /// Adjacency entry lives at the target node's shard. Reverse traversal
    /// is local; forward traversal pays one cross-shard hop.
    ColocateWithTarget,

    /// Adjacency entry replicated on both shards. Both directions local;
    /// doubles adjacency storage and write amplification. Recommended only
    /// for small posting lists (< 100 entries typical).
    Replicated,
}

/// Per-doc migration state tracked in the `schema:migration_state:` namespace
/// during in-flight `ALTER LABEL SHARD BY` operations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MigrationStateEntry {
    /// Where the doc lives at the moment the entry was written.
    pub current_shard: u32,
    /// Where the doc should end up when migration completes.
    pub target_shard: u32,
    /// Lifecycle state of this doc within the migration.
    pub state: MigrationDocState,
    /// HLC timestamp at which this entry was enqueued for migration. Used by
    /// the priority queue (query-driven, on touch) to prefer recently
    /// touched docs.
    pub enqueued_at: i64,
}

/// Lifecycle state of a doc within an in-flight migration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MigrationDocState {
    /// Doc still on legacy shard; not yet enqueued.
    Legacy,
    /// Doc in transit (swarm pieces shipping between shards).
    Migrating,
    /// Doc arrived on primary; entry pending cleanup.
    Migrated,
}

/// The property whose value, with the type and the two endpoints, identifies
/// one instance of a discriminated edge type, and the type of its values.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EdgeDiscriminator {
    /// The discriminating property.
    pub column: String,
    /// The declared type of its values, which selects the key encoding.
    pub value_type: PropertyType,
}

/// The property a temporal edge type without an explicit discriminator is
/// identified by.
pub const VALID_FROM: &str = "valid_from";

/// The property holding the end of a temporal edge's valid time.
const VALID_TO: &str = "valid_to";

/// Schema definition for an edge type.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EdgeTypeSchema {
    /// Edge type name (e.g., "FOLLOWS", "WORKS_AT").
    pub name: String,

    /// Property definitions for edge facets.
    pub properties: BTreeMap<String, PropertyDef>,

    /// Whether this edge type supports temporal semantics. Independent of
    /// how its instances are identified.
    pub temporal: bool,

    /// How instances of one endpoint pair are told apart, resolved once by
    /// [`Self::resolve_identity`]: `None` for a single-edge type.
    discriminator: Option<EdgeDiscriminator>,

    /// The relationship cardinality constraints declared over this type,
    /// one per direction and measure. Only these have their counts kept.
    cardinality: Vec<crate::graph::cardinality::CardinalityDescriptor>,

    /// Placement policy for adjacency entries relative to endpoint nodes.
    /// Default `ColocateWithSource` matches the graph-default
    /// traversal pattern; alternative values opt into target-co-location or
    /// replicated adjacency for specific workloads.
    pub placement: EdgePlacement,

    /// Schema snapshot revision. Bumped by ALTER operations affecting
    /// placement or temporal flag (mirrors LabelSchema semantics).
    pub schema_revision: u64,
}

impl EdgeTypeSchema {
    /// Create a new edge type schema with default `ColocateWithSource`
    /// placement and `temporal = false`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            properties: BTreeMap::new(),
            temporal: false,
            discriminator: None,
            cardinality: Vec::new(),
            placement: EdgePlacement::default(),
            schema_revision: 1,
        }
    }

    /// The cardinality constraints declared over this type.
    pub fn cardinality(&self) -> &[crate::graph::cardinality::CardinalityDescriptor] {
        &self.cardinality
    }

    /// Declare a cardinality constraint over this type.
    ///
    /// # Errors
    ///
    /// The descriptor names another edge type; the type is temporal, whose
    /// bound holds at every applicable valid-time instant rather than over
    /// one current set; or a constraint over the same direction and measure
    /// is already declared.
    pub fn declare_cardinality(
        &mut self,
        descriptor: crate::graph::cardinality::CardinalityDescriptor,
    ) -> Result<(), String> {
        let name = &self.name;
        if descriptor.edge_type != *name {
            return Err(format!(
                "a cardinality constraint over '{}' cannot be declared on edge type '{name}'",
                descriptor.edge_type
            ));
        }
        if self.temporal {
            return Err(format!(
                "edge type '{name}' is temporal: its cardinality holds at every valid-time \
                 instant, which a count of its current edges does not decide"
            ));
        }
        if self
            .cardinality
            .iter()
            .any(|d| d.direction == descriptor.direction && d.measure == descriptor.measure)
        {
            return Err(format!(
                "edge type '{name}' already has a {:?} {:?} cardinality constraint",
                descriptor.direction, descriptor.measure
            ));
        }
        self.cardinality.push(descriptor);
        Ok(())
    }

    /// Withdraw the cardinality constraint over `direction` and `measure`,
    /// returning it if one was declared.
    pub fn withdraw_cardinality(
        &mut self,
        direction: crate::graph::cardinality::Direction,
        measure: crate::graph::cardinality::CardinalityMeasure,
    ) -> Option<crate::graph::cardinality::CardinalityDescriptor> {
        let at = self
            .cardinality
            .iter()
            .position(|d| d.direction == direction && d.measure == measure)?;
        Some(self.cardinality.remove(at))
    }

    /// What a commit needs to keep this type's declared counts; `None` when
    /// it declares no constraint, and a commit then keeps nothing for it.
    pub fn cardinality_profile(&self) -> Option<crate::graph::cardinality::CardinalityProfile> {
        if self.cardinality.is_empty() {
            return None;
        }
        Some(crate::graph::cardinality::CardinalityProfile {
            discriminated: self.discriminator.is_some(),
            descriptors: self.cardinality.clone(),
        })
    }

    /// How instances of one endpoint pair are told apart; `None` for a
    /// single-edge type.
    pub fn discriminator(&self) -> Option<&EdgeDiscriminator> {
        self.discriminator.as_ref()
    }

    /// Whether instances are identified by their `valid_from`, the
    /// start-identified temporal shorthand.
    pub fn is_start_identified(&self) -> bool {
        self.temporal
            && self
                .discriminator
                .as_ref()
                .is_some_and(|d| d.column == VALID_FROM)
    }

    /// Resolve how instances are identified, once, from the declared
    /// properties: by `declared` when given, by `valid_from` for a temporal
    /// type that names none (the start-identified shorthand), and by the
    /// endpoints alone otherwise.
    ///
    /// # Errors
    ///
    /// The discriminator is not a declared stored property, may be null, or
    /// has a type that cannot identify an instance; a temporal type declares
    /// its `valid_from` or `valid_to` with a type other than TIMESTAMP or
    /// INT, whichever property identifies its instances.
    pub fn resolve_identity(&mut self, declared: Option<&str>) -> Result<(), String> {
        let identity = self
            .identity(declared)?
            .map(|(column, value_type)| EdgeDiscriminator {
                column: column.to_string(),
                value_type: value_type.clone(),
            });
        self.discriminator = identity;
        Ok(())
    }

    /// Check that the resolved identity is what the properties as they are
    /// now resolve to. Properties and the temporal flag can change after
    /// [`Self::resolve_identity`], and a definition can arrive resolved from
    /// elsewhere; every path that publishes or imports one checks it.
    ///
    /// # Errors
    ///
    /// A temporal type was never resolved; its identity does not resolve any
    /// more, as [`Self::resolve_identity`] reports it; or the discriminator
    /// is declared with another type than the one it was resolved to.
    pub fn check_identity(&self) -> Result<(), String> {
        let name = quoted(&self.name);
        let Some(resolved) = &self.discriminator else {
            if self.temporal {
                return Err(format!(
                    "edge type '{name}' is temporal but its identity was never resolved"
                ));
            }
            return Ok(());
        };
        // The start may be left undeclared or nullable: the shorthand.
        let declared = (!self.is_start_identified()).then_some(resolved.column.as_str());
        if self.identity(declared)? != Some((resolved.column.as_str(), &resolved.value_type)) {
            return Err(format!(
                "edge type '{name}' is identified by '{}' of type {}, to which its properties now \
                 give another type",
                quoted(&resolved.column),
                resolved.value_type
            ));
        }
        Ok(())
    }

    /// The property and its type that identify an instance by the declared
    /// properties when `declared` is named, by the rules of
    /// [`Self::resolve_identity`]. Lent: a check compares them only.
    fn identity<'s>(
        &'s self,
        declared: Option<&'s str>,
    ) -> Result<Option<(&'s str, &'s PropertyType)>, String> {
        static UNDECLARED_START: PropertyType = PropertyType::Timestamp;
        let name = quoted(&self.name);
        if self.temporal {
            // A bound is a TIMESTAMP or an INT of Unix microseconds, the unit
            // both time axes share; as a start the two encode to one key.
            for bound in [VALID_FROM, VALID_TO] {
                if let Some(def) = self.properties.get(bound)
                    && !matches!(
                        def.property_type,
                        PropertyType::Timestamp | PropertyType::Int
                    )
                {
                    return Err(format!(
                        "edge type '{name}' is temporal, so its '{bound}' is a TIMESTAMP \
                         or an INT of Unix microseconds, not {}",
                        def.property_type
                    ));
                }
            }
        }
        Ok(match declared {
            Some(column) => {
                let shown = quoted(column);
                let Some(def) = self.properties.get(column) else {
                    return Err(format!(
                        "edge type '{name}' is discriminated by '{shown}', which it does not declare"
                    ));
                };
                if !def.not_null {
                    return Err(format!(
                        "the discriminator '{shown}' of edge type '{name}' must be NOT NULL"
                    ));
                }
                if !matches!(
                    def.property_type,
                    PropertyType::Int
                        | PropertyType::Float
                        | PropertyType::Bool
                        | PropertyType::Timestamp
                        | PropertyType::String
                        | PropertyType::Binary
                        | PropertyType::Blob
                ) {
                    return Err(format!(
                        "the discriminator '{shown}' of edge type '{name}' is {}; an instance \
                         is identified by an INT, FLOAT, BOOL, TIMESTAMP, STRING, BINARY or \
                         BLOB value",
                        def.property_type
                    ));
                }
                Some((column, &def.property_type))
            }
            None if self.temporal => {
                let start = self.properties.get(VALID_FROM);
                let value_type = start.map_or(&UNDECLARED_START, |def| &def.property_type);
                Some((VALID_FROM, value_type))
            }
            None => None,
        })
    }

    /// Add a property definition. Mutates the current snapshot; does not
    /// bump `schema_revision` (mirrors LabelSchema semantics).
    pub fn add_property(&mut self, prop: PropertyDef) {
        self.properties.insert(prop.name.clone(), prop);
    }

    /// Remove a property declaration. Mutates the current snapshot without
    /// bumping `schema_revision`.
    pub fn remove_property(&mut self, name: &str) -> Option<PropertyDef> {
        self.properties.remove(name)
    }

    /// Get a property definition by name.
    pub fn get_property(&self, name: &str) -> Option<&PropertyDef> {
        self.properties.get(name)
    }

    /// Set temporal mode.
    pub fn set_temporal(&mut self, temporal: bool) {
        self.temporal = temporal;
    }

    /// Whether `name` is a bound of a temporal type's validity: written as
    /// a TIMESTAMP or as an INT of Unix microseconds, whichever of the two
    /// it is declared with.
    pub fn is_validity_bound(&self, name: &str) -> bool {
        self.temporal && matches!(name, VALID_FROM | VALID_TO)
    }

    /// Serialize to MessagePack.
    pub fn to_msgpack(&self) -> Result<Vec<u8>, rmp_serde::encode::Error> {
        rmp_serde::to_vec(self)
    }

    /// Deserialize from MessagePack.
    pub fn from_msgpack(data: &[u8]) -> Result<Self, rmp_serde::decode::Error> {
        rmp_serde::from_slice(data)
    }

    /// How instances of one endpoint pair are told apart, read from the
    /// definition [`Self::to_msgpack`] encoded as `data` without decoding the
    /// rest of it. Nothing is allocated: the property's name is lent by `data`.
    ///
    /// # Errors
    ///
    /// `data` encodes no definition, or one identified by a property of a type
    /// that [`Self::resolve_identity`] refuses.
    pub fn identity_from_msgpack(
        data: &[u8],
    ) -> Result<EdgeTypeIdentity<'_>, rmp_serde::decode::Error> {
        let view: EdgeIdentityView<'_> = rmp_serde::from_slice(data)?;
        Ok(EdgeTypeIdentity {
            temporal: view.temporal,
            discriminator: view
                .discriminator
                .map(|told_by| (told_by.column, told_by.value_type.into())),
        })
    }

    /// The most memory [`Self::from_msgpack`] allocates for `data`, known
    /// from its length alone, so it can be paid for before the decoding.
    pub fn decode_bound(data: &[u8]) -> usize {
        data.len() * DECODED_PER_BYTE + PROPERTY_NODE
    }
}

/// How the instances of an edge type are told apart, as
/// [`EdgeTypeSchema::identity_from_msgpack`] reads it.
#[derive(Debug, Clone, PartialEq)]
pub struct EdgeTypeIdentity<'a> {
    /// Whether the type is temporal ([`EdgeTypeSchema::temporal`]).
    pub temporal: bool,
    /// The property that tells the instances of a pair apart and its type
    /// ([`EdgeTypeSchema::discriminator`]). A type that can identify an
    /// instance holds no memory of its own.
    pub discriminator: Option<(&'a str, PropertyType)>,
}

impl EdgeTypeIdentity<'_> {
    /// [`EdgeTypeSchema::is_start_identified`] of the definition.
    pub fn is_start_identified(&self) -> bool {
        self.temporal
            && self
                .discriminator
                .as_ref()
                .is_some_and(|(column, _)| *column == VALID_FROM)
    }
}

/// [`EdgeTypeSchema`] as encoded, every field but those of
/// [`EdgeTypeIdentity`] skipped.
#[derive(Deserialize)]
struct EdgeIdentityView<'a> {
    #[serde(rename = "name")]
    _name: serde::de::IgnoredAny,
    #[serde(rename = "properties")]
    _properties: serde::de::IgnoredAny,
    temporal: bool,
    #[serde(borrow)]
    discriminator: Option<DiscriminatorView<'a>>,
    #[serde(rename = "cardinality")]
    _cardinality: serde::de::IgnoredAny,
    #[serde(rename = "placement")]
    _placement: serde::de::IgnoredAny,
    #[serde(rename = "schema_revision")]
    _schema_revision: serde::de::IgnoredAny,
}

/// [`EdgeDiscriminator`] as encoded, its name lent.
#[derive(Deserialize)]
struct DiscriminatorView<'a> {
    column: &'a str,
    value_type: IdentifyingType,
}

/// The variants of [`PropertyType`] whose values identify an instance, as
/// [`EdgeTypeSchema::resolve_identity`] admits them.
#[derive(Deserialize)]
enum IdentifyingType {
    String,
    Int,
    Float,
    Bool,
    Timestamp,
    Blob,
    Binary,
}

impl From<IdentifyingType> for PropertyType {
    fn from(identifying: IdentifyingType) -> Self {
        match identifying {
            IdentifyingType::String => Self::String,
            IdentifyingType::Int => Self::Int,
            IdentifyingType::Float => Self::Float,
            IdentifyingType::Bool => Self::Bool,
            IdentifyingType::Timestamp => Self::Timestamp,
            IdentifyingType::Blob => Self::Blob,
            IdentifyingType::Binary => Self::Binary,
        }
    }
}

/// The most memory the names and the property definitions of a definition
/// take decoded, for each byte they are encoded in.
const DECODED_PER_BYTE: usize = {
    // A list of empty strings holds a `String` for each byte, in a buffer
    // that doubles as it grows with the one it is copied from beside it.
    const STRINGS: usize = 3 * size_of::<String>();
    // A declared property takes seven bytes at least: its name twice and its
    // five fields behind a header. The tree keeps its entries in nodes of
    // eleven, half full at least but for the first, which is allocated whole
    // for one entry: [`PROPERTY_NODE`].
    const PROPERTIES: usize = (3 * size_of::<(String, PropertyDef)>()).div_ceil(7);
    if STRINGS > PROPERTIES {
        STRINGS
    } else {
        PROPERTIES
    }
};

/// A node of the tree a definition's properties are decoded into.
const PROPERTY_NODE: usize = 12 * size_of::<(String, PropertyDef)>();

// -- Key encoding --

/// Encode a revisioned schema key for a label identity:
/// `schema:label:<id>:<revision>`, both decimal.
///
/// Each change of a label's definition writes a new revision while older
/// revisions remain as immutable snapshots. The key names the identity, not
/// the name: a label dropped and created again under the same name is a new
/// identity whose revisions never meet the old one's.
///
/// "Revision" (DDL-side) is intentionally distinct from "version" (data-side,
/// e.g. MVCC `commit_ts` or future per-row OCC). See `schema_revision` field
/// docs.
///
/// Callers reading "current" schema must first read the name binding at
/// [`encode_label_current_revision_key`] to learn the identity and revision.
pub fn encode_label_schema_key(id: crate::schema::label_id::LabelId, revision: u64) -> Vec<u8> {
    let mut key = Vec::with_capacity(LABEL_SCHEMA_KEY_PREFIX.len() + 10 + 1 + 20);
    key.extend_from_slice(LABEL_SCHEMA_KEY_PREFIX);
    key.extend_from_slice(id.get().to_string().as_bytes());
    key.push(b':');
    key.extend_from_slice(revision.to_string().as_bytes());
    key
}

/// Key prefix of every label definition.
pub const LABEL_SCHEMA_KEY_PREFIX: &[u8] = b"schema:label:";

/// Prefix of the records that make a revision of a definition the current one:
/// a label's name binding and an edge type's pointer.
pub const CURRENT_REVISION_KEY_PREFIX: &[u8] = b"schema:current_revision:";

/// Key prefix of the pointer of an edge type to its current revision.
pub const EDGE_TYPE_CURRENT_REVISION_KEY_PREFIX: &[u8] = b"schema:current_revision:edge_type:";

/// Key prefix of the name binding of a label.
pub const LABEL_CURRENT_REVISION_KEY_PREFIX: &[u8] = b"schema:current_revision:label:";

/// Encode the name binding key of a label:
/// `schema:current_revision:label:<name>`. Value: a
/// [`crate::schema::label_id::LabelBinding`].
pub fn encode_label_current_revision_key(name: &str) -> Vec<u8> {
    let mut key = Vec::with_capacity(LABEL_CURRENT_REVISION_KEY_PREFIX.len() + name.len());
    key.extend_from_slice(LABEL_CURRENT_REVISION_KEY_PREFIX);
    key.extend_from_slice(name.as_bytes());
    key
}

/// Prefix of the retained history of a label name's bindings.
pub const LABEL_BINDING_HISTORY_PREFIX: &[u8] = b"schema:binding_history:label:";

/// The key of the retained bindings of label name `name`, all but the commit
/// that wrote each, which the commit appends:
/// `schema:binding_history:label:<name length u64 BE><name>`. Value: the
/// [`crate::schema::label_id::LabelBinding`] the commit bound the name to.
/// Each commit binding the name keeps its own record, so the binding in force
/// at any retained system time is the last one written at or before it,
/// however long ago the current binding replaced it. The length keeps one
/// name's records apart from those of a name it is a prefix of.
pub fn encode_label_binding_history_prefix(name: &str) -> Vec<u8> {
    let mut key = Vec::with_capacity(LABEL_BINDING_HISTORY_PREFIX.len() + 8 + name.len() + 8);
    key.extend_from_slice(LABEL_BINDING_HISTORY_PREFIX);
    // A length in memory fits u64 on every supported target.
    key.extend_from_slice(&(name.len() as u64).to_be_bytes());
    key.extend_from_slice(name.as_bytes());
    key
}

/// The commit a key of the binding history of `name` was written by; `None`
/// for a key of another name or of no binding history.
pub fn decode_label_binding_history_commit(name: &str, key: &[u8]) -> Option<u64> {
    let prefix = encode_label_binding_history_prefix(name);
    let commit = key.strip_prefix(prefix.as_slice())?;
    Some(u64::from_be_bytes(commit.try_into().ok()?))
}

/// Encode the key naming the label that holds a constraint:
/// `schema:constraint:<name>`. Value: the label name, UTF-8. One key per
/// name keeps constraint names unique across labels.
pub fn encode_constraint_name_key(name: &str) -> Vec<u8> {
    let mut key = Vec::with_capacity(18 + name.len());
    key.extend_from_slice(b"schema:constraint:");
    key.extend_from_slice(name.as_bytes());
    key
}

/// Encode a revisioned schema key for an edge type:
/// `schema:edge_type:<name>:<revision>`. Mirrors label revisioning.
pub fn encode_edge_type_schema_key(name: &str, revision: u64) -> Vec<u8> {
    let mut key = Vec::with_capacity(17 + name.len() + 1 + 20);
    key.extend_from_slice(b"schema:edge_type:");
    key.extend_from_slice(name.as_bytes());
    key.push(b':');
    key.extend_from_slice(revision.to_string().as_bytes());
    key
}

/// Key prefix of every edge type definition.
pub const EDGE_TYPE_SCHEMA_KEY_PREFIX: &[u8] = b"schema:edge_type:";

/// Key prefix of the names of relationship types used without a definition.
pub const EDGE_TYPE_NAME_KEY_PREFIX: &[u8] = b"schema:edge_type_name:";

/// Key prefix covering every record that names a relationship type: its
/// definitions and its registered name.
pub const EDGE_TYPE_RECORDS_KEY_PREFIX: &[u8] = b"schema:edge_type";

/// Key of the record that makes `name` a known relationship type:
/// `schema:edge_type_name:<name>`. It holds nothing: a name declares neither
/// a definition nor a revision, and proves no relationship is stored.
pub fn encode_edge_type_name_key(name: &str) -> Vec<u8> {
    let mut key = Vec::with_capacity(EDGE_TYPE_NAME_KEY_PREFIX.len() + name.len());
    key.extend_from_slice(EDGE_TYPE_NAME_KEY_PREFIX);
    key.extend_from_slice(name.as_bytes());
    key
}

/// The relationship type a record under [`EDGE_TYPE_RECORDS_KEY_PREFIX`]
/// names: a registered name, or a definition written at a key of
/// [`encode_edge_type_schema_key`]. A revision holds no ':', so the last one
/// splits it from the name, which may.
pub fn decode_edge_type_record_name(key: &[u8]) -> Option<&str> {
    if let Some(name) = key.strip_prefix(EDGE_TYPE_NAME_KEY_PREFIX) {
        return core::str::from_utf8(name).ok();
    }
    let suffix = key.strip_prefix(EDGE_TYPE_SCHEMA_KEY_PREFIX)?;
    let (name, _revision) = core::str::from_utf8(suffix).ok()?.rsplit_once(':')?;
    Some(name)
}

/// Encode the current-revision pointer for an edge type:
/// `schema:current_revision:edge_type:<name>`. Value: u64 BE.
pub fn encode_edge_type_current_revision_key(name: &str) -> Vec<u8> {
    let mut key = Vec::with_capacity(EDGE_TYPE_CURRENT_REVISION_KEY_PREFIX.len() + name.len());
    key.extend_from_slice(EDGE_TYPE_CURRENT_REVISION_KEY_PREFIX);
    key.extend_from_slice(name.as_bytes());
    key
}

/// Encode the per-doc migration state key:
/// `schema:migration_state:<label>:<node_id u64 BE>`.
///
/// This logical key namespace inside `Partition::Schema`
/// holds in-flight migration state for `ALTER LABEL SHARD BY` operations. The
/// entry is keyed by `(label, node_id)` and the value is the
/// `MigrationStateEntry` MessagePack body. Entries are deleted as docs
/// transition to MIGRATED on the primary side; the namespace is empty in
/// steady state and empty in CE single-shard deployments.
pub fn encode_migration_state_key(label: &str, node_id: u64) -> Vec<u8> {
    let mut key = Vec::with_capacity(23 + label.len() + 1 + 8);
    key.extend_from_slice(b"schema:migration_state:");
    key.extend_from_slice(label.as_bytes());
    key.push(b':');
    key.extend_from_slice(&node_id.to_be_bytes());
    key
}

/// Encode the chunk-assignment table key for a label:
/// `schema:chunks:<label>`. Value: the MessagePack chunk-assignment table of
/// the cluster layer, one chunk on shard 1 in a single-shard deployment,
/// per-chunk assignments once the label is sharded.
pub fn encode_chunk_assignments_key(label: &str) -> Vec<u8> {
    let mut key = Vec::with_capacity(14 + label.len());
    key.extend_from_slice(b"schema:chunks:");
    key.extend_from_slice(label.as_bytes());
    key
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests;
