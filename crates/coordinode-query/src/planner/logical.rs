//! Logical query plan: relational algebra operators for the query engine.
//!
//! The logical plan is a language-neutral tree of operators produced by a
//! frontend from its dialect's AST. It represents WHAT to compute, not HOW
//! (physical plan handles that).

use std::collections::HashMap;
use std::sync::Arc;

use super::record_revisions::AskedRevisions;
use crate::plan::expr::BinOp;
use crate::plan::origin::NodeNames;
use crate::plan::{Direction, LengthBound};
use coordinode_core::budget::{BudgetStop, MemoryCharge};
use coordinode_core::graph::stats::StorageStats;
use coordinode_core::graph::types::{Value, VectorConsistencyMode};

/// A logical query plan: a tree of relational algebra operators.
#[derive(Debug, Clone, PartialEq)]
pub struct LogicalPlan {
    pub root: LogicalOp,
    /// AS OF TIMESTAMP: if set, read data as of this timestamp expression.
    pub snapshot_ts: Option<crate::plan::expr::Expr>,
    /// Vector MVCC consistency mode for this plan.
    /// Set from session state or per-query hint. Shown in EXPLAIN output
    /// when the plan contains VectorFilter operators.
    pub vector_consistency: VectorConsistencyMode,
    /// Cross-modality read-consistency mode for this plan.
    ///
    /// Set from an explicit `/*+ read_consistency('mode') */` hint or
    /// auto-promoted by the planner when the query touches >1 modality.
    /// When it is `Snapshot` or `Exact`, the caller reads at a timestamp
    /// every commit below is applied at.
    pub read_consistency: coordinode_core::txn::read_consistency::ReadConsistencyMode,
}

impl LogicalPlan {
    /// Replace all `Expr::Parameter` nodes in the plan with literal values.
    ///
    /// This is the primary mechanism for parameterized query execution:
    /// bind `$param` references to concrete values before the executor runs.
    /// `paid` pays for the copies, and pays for them until the plan is
    /// dropped.
    ///
    /// # Errors
    ///
    /// What stopped the budget; the plan is then bound in part.
    pub fn substitute_params(
        &mut self,
        params: &HashMap<String, Value>,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        if params.is_empty() {
            return Ok(());
        }
        if let Some(ref mut ts) = self.snapshot_ts {
            ts.substitute_params(params, paid)?;
        }
        self.root.substitute_params(params, paid)
    }

    /// The label sets of the plan's node scans that name at least one label,
    /// in plan order: what a label scan would read for inspection to report.
    pub fn labeled_node_scans(&self) -> Vec<Vec<String>> {
        fn walk(op: &LogicalOp, out: &mut Vec<Vec<String>>) {
            match op {
                LogicalOp::NodeScan { labels, .. } => {
                    if !labels.is_empty() {
                        out.push(labels.clone());
                    }
                }
                LogicalOp::CartesianProduct { left, right }
                | LogicalOp::LeftOuterJoin { left, right } => {
                    walk(left, out);
                    walk(right, out);
                }
                LogicalOp::Traverse { input, .. }
                | LogicalOp::Unwind { input, .. }
                | LogicalOp::ProcedureCall { input, .. }
                | LogicalOp::Filter { input, .. }
                | LogicalOp::VectorFilter { input, .. }
                | LogicalOp::TextFilter { input, .. }
                | LogicalOp::TextPredicate { input, .. }
                | LogicalOp::Aggregate { input, .. }
                | LogicalOp::Project { input, .. }
                | LogicalOp::Sort { input, .. }
                | LogicalOp::Limit { input, .. }
                | LogicalOp::Skip { input, .. } => walk(input, out),
                LogicalOp::NodeCountFromCounter { fallback, .. } => walk(fallback, out),
                _ => {}
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &mut out);
        out
    }
}

/// Pushed-down time-slice filter for a temporal edge traversal.
///
/// Bounds the per-version edgeprop prefix scan: only versions whose
/// `valid_from <= upper_ms` (when set) are read. `lower_ms` is a value-side
/// filter applied after decode — `valid_to` lives in the row, not in the key.
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalFilter {
    /// Edge variable this filter applies to (matches `edge_variable` on Traverse).
    pub edge_variable: String,
    /// Inclusive upper bound on `valid_from` (epoch ms). `None` means open
    /// upward.
    pub upper_ms: Option<i64>,
    /// Strict lower bound on `valid_to` (epoch ms). A version qualifies if
    /// `valid_to > lower_ms` OR `valid_to IS NULL`. `None` means no `valid_to`
    /// constraint.
    pub lower_ms: Option<i64>,
}

/// Score-fusion kernel for hybrid sparse+dense retrieval via the
/// `RankFuse` operator. Selects how per-method scores combine into a
/// single `__hybrid_score__` column.
#[derive(Debug, Clone, PartialEq)]
pub enum FusionStrategy {
    /// Reciprocal Rank Fusion: `Σ 1 / (k + rank_i)`. Rank-based, ignores
    /// raw score scale, robust to outliers. Default `k = 60` matches the
    /// Cormack et al. 2009 baseline.
    Rrf { k: u32 },
    /// Convex Combination: `Σ w_i × min_max_normalised(method_i)`. Score-
    /// aware; weights must be positive but are not normalised by the
    /// operator (caller decides). Methods with min == max contribute
    /// zero (degenerate range, can't normalise).
    ConvexCombination {
        weights: std::collections::BTreeMap<String, f64>,
    },
    /// Distribution-Based Score Fusion: `Σ w_i × z_score(method_i)`.
    /// Score-aware, robust to skewed distributions, but requires a
    /// reasonable sample size (≥ ~20 rows) to estimate μ and σ.
    /// Methods with σ == 0 contribute zero.
    Dbsf {
        weights: std::collections::BTreeMap<String, f64>,
    },
}

impl Default for FusionStrategy {
    fn default() -> Self {
        Self::Rrf { k: 60 }
    }
}

/// The part of a top-k's filter that is told of a single node, by its label
/// and stored properties alone: with it the HNSW search looks among the
/// filtered rows only.
///
/// Restricted on purpose: anything that takes joins or secondary scans to
/// evaluate belongs in a regular post-filter and not in this descriptor.
#[derive(Debug, Clone, PartialEq)]
pub enum VectorPredicate {
    /// Node carries this primary label.
    LabelEq(String),
    /// Node has a property whose value equals the literal.
    PropertyEq {
        property: String,
        value: coordinode_core::graph::types::Value,
    },
    /// Node has a numeric property satisfying a comparison with a literal.
    /// Used for VDBBench-style range filters (`n.id >= 100`,
    /// `n.score < 0.5`). Non-numeric stored values reject the node.
    PropertyCmp {
        property: String,
        op: NumericCmp,
        /// Always a numeric literal at plan time. Stored as a `Value` so
        /// the predicate matches the shape of `PropertyEq` and the
        /// evaluator handles both with one msgpack lookup.
        value: coordinode_core::graph::types::Value,
    },
    /// Conjunction of two predicates; both must hold.
    And(Box<VectorPredicate>, Box<VectorPredicate>),
}

/// Six-way numeric comparison set used by [`VectorPredicate::PropertyCmp`].
/// Stable wire identity: variants are part of the EXPLAIN contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NumericCmp {
    Gt,
    Ge,
    Lt,
    Le,
}

/// A logical operator in the query plan tree.
#[derive(Debug, Clone, PartialEq)]
pub enum LogicalOp {
    /// An extension operator dispatched to a registered `ExtensionHandler`
    /// (the EE server registers handlers at startup). `name` selects the
    /// handler; `payload` is the opaque, extension-defined config the
    /// parser-extension produced. CE registers no handlers, so this variant
    /// never appears in a plan built by a pure-CE engine.
    Extension { name: String, payload: Vec<u8> },
    /// Scan all nodes, optionally filtered by label.
    /// Produced from MATCH (n:Label).
    NodeScan {
        variable: String,
        labels: Vec<String>,
        /// Inline property filters from the pattern (e.g., {name: "Alice"}).
        property_filters: Vec<(String, crate::plan::expr::Expr)>,
    },

    /// Traverse edges from a source node.
    /// Produced from `MATCH (a)-[:TYPE]->(b)`.
    Traverse {
        input: Box<LogicalOp>,
        /// Source variable (must be in scope from input).
        source: String,
        /// Edge types to traverse.
        edge_types: Vec<String>,
        /// Traversal direction.
        direction: Direction,
        /// Target node variable.
        target_variable: String,
        /// Target node label filter.
        target_labels: Vec<String>,
        /// Variable-length path bounds.
        length: Option<LengthBound>,
        /// Edge variable (optional).
        edge_variable: Option<String>,
        /// Inline property filters on the target node.
        target_filters: Vec<(String, crate::plan::expr::Expr)>,
        /// Inline property filters on the edge.
        edge_filters: Vec<(String, crate::plan::expr::Expr)>,
        /// Pushed-down time-slice filter for temporal edges. When set, the
        /// executor bounds the per-version edgeprop prefix scan instead of
        /// loading every stored version and filtering above. Inferred by
        /// `lift_temporal_filter` from a `temporal_active_at` or canonical
        /// `valid_from <= $T AND (valid_to IS NULL OR valid_to > $T)`
        /// predicate elsewhere in the query.
        temporal_filter: Option<TemporalFilter>,
        /// Named-path variable from `p = (a)-[:R*]->(b)`. When set, the
        /// traversal reconstructs and binds the route from source to each
        /// reached target as a path value (the executor forces the
        /// sequential path so the predecessor chain stays exact).
        path_variable: Option<String>,
        /// What keeps the pattern this is a step of from crossing one
        /// relationship twice.
        repeat_guard: super::repeats::RepeatGuard,
    },

    /// B-tree index point-lookup: replaces `Filter { input: NodeScan }` when a matching index exists.
    ///
    /// Produced by the index-selection optimizer pass when:
    /// - The input is a `NodeScan` for a single label.
    /// - The WHERE predicate is `variable.property = value_expr` (equality).
    /// - A B-tree index for (label, property) is registered in the registry.
    ///
    /// EXPLAIN display: `IndexScan(variable:Label ON idx_name(property))`
    IndexScan {
        /// Variable name for the result nodes.
        variable: String,
        /// Label this scan covers.
        label: String,
        /// The index the planner chose, bound by identity: a scan planned
        /// against an index dropped since does not reach one created later
        /// under its name.
        index: crate::index::IndexId,
        /// How EXPLAIN names the index: its name when the plan was built.
        index_name: String,
        /// Property being looked up.
        property: String,
        /// Lookup value expression (literal or parameter).
        value_expr: crate::plan::expr::Expr,
    },

    /// The number of nodes carrying `label`, read from the per-label counter
    /// the write path keeps in the same transaction as the nodes, instead of
    /// scanning them. Replaces `Aggregate { count }` over a bare one-label
    /// `NodeScan`; `fallback` is that aggregate, run when the counter cannot
    /// answer at execution time (a temporal label exists, which counts a
    /// node's versions, or the read is at a past timestamp).
    ///
    /// EXPLAIN display: `NodeCountFromCounter(:Label AS column)`
    NodeCountFromCounter {
        /// The counted label.
        label: String,
        /// The result column, named as the aggregate it replaces names it.
        column: String,
        /// The aggregate over the scan, for when the counter cannot answer.
        fallback: Box<LogicalOp>,
    },

    /// Filter rows by a predicate expression.
    Filter {
        input: Box<LogicalOp>,
        predicate: crate::plan::expr::Expr,
    },

    /// Project columns: select, rename, compute expressions.
    Project {
        input: Box<LogicalOp>,
        items: Vec<ProjectItem>,
        distinct: bool,
        /// The nodes `input` has to bring the record revisions of, for the
        /// items here or for a name they pass on. `None` for none, which a
        /// plan is built with
        /// ([`asked_revisions`](super::record_revisions::asked_revisions)).
        asked_revisions: Option<Arc<AskedRevisions>>,
    },

    /// Aggregate: GROUP BY + aggregate functions.
    Aggregate {
        input: Box<LogicalOp>,
        /// Non-aggregate expressions form the GROUP BY key.
        group_by: Vec<GroupKey>,
        /// Aggregate computations.
        aggregates: Vec<AggregateItem>,
        /// Where each key, and then each aggregate's argument, takes what it
        /// holds from, for one whose nodes and relationships the plan alone
        /// does not tell a later stage, or a comparison of the values here.
        /// Empty when there is none.
        kinds: Vec<Option<crate::plan::origin::Told>>,
    },

    /// Sort by expressions.
    Sort {
        input: Box<LogicalOp>,
        items: Vec<crate::plan::SortItem>,
    },

    /// Limit result count.
    Limit {
        input: Box<LogicalOp>,
        count: crate::plan::expr::Expr,
    },

    /// Skip first N results.
    Skip {
        input: Box<LogicalOp>,
        count: crate::plan::expr::Expr,
    },

    /// Cartesian product of two inputs (multiple MATCH patterns).
    CartesianProduct {
        left: Box<LogicalOp>,
        right: Box<LogicalOp>,
    },

    /// `UNION` / `UNION ALL`: concatenate the result sets of two or more
    /// independent query branches. Every branch must project the same column
    /// names in the same order. When `all` is `false` (plain `UNION`) the
    /// combined result is de-duplicated; `true` (`UNION ALL`) keeps all rows.
    Union { inputs: Vec<LogicalOp>, all: bool },

    /// Create nodes from pattern.
    CreateNode {
        input: Option<Box<LogicalOp>>,
        variable: Option<String>,
        labels: Vec<String>,
        properties: Vec<(String, crate::plan::expr::Expr)>,
    },

    /// Create an edge between existing nodes.
    CreateEdge {
        input: Box<LogicalOp>,
        source: String,
        target: String,
        edge_type: String,
        direction: Direction,
        variable: Option<String>,
        properties: Vec<(String, crate::plan::expr::Expr)>,
    },

    /// Update properties/labels.
    Update {
        input: Box<LogicalOp>,
        items: Vec<crate::plan::SetItem>,
        /// How to handle schema violations: fail the query or skip the node.
        violation_mode: crate::plan::ViolationMode,
        /// The names it finds nodes by, told when the plan is built.
        nodes: NodeNames,
    },

    /// Remove properties/labels.
    RemoveOp {
        input: Box<LogicalOp>,
        items: Vec<crate::plan::RemoveItem>,
        /// As of [`Self::Update`].
        nodes: NodeNames,
    },

    /// Delete nodes/edges.
    Delete {
        input: Box<LogicalOp>,
        variables: Vec<String>,
        detach: bool,
        /// As of [`Self::Update`].
        nodes: NodeNames,
    },

    /// `ATTACH DOCUMENT`: demote a graph node to a nested DOCUMENT property on
    /// another node within a single MVCC transaction. `input` produces rows
    /// with `source_variable` and `target_variable` bound (built by the
    /// planner from the ATTACH pattern as a MATCH + Traverse chain).
    ///
    /// Semantics:
    ///   1. Read all properties from the source node.
    ///   2. Write them as a DOCUMENT into `target_property_path` on the target.
    ///   3. Delete the connecting edge.
    ///   4. Optional `TRANSFER EDGES` re-points matching edges from source to target.
    ///   5. Cascade-delete the source node and its remaining edges, or fail if
    ///      `on_remaining_fail` is true and any untransferred edges remain.
    AttachDocument {
        input: Box<LogicalOp>,
        source_variable: String,
        target_variable: String,
        edge_type: String,
        edge_direction: crate::plan::EdgeFromSource,
        target_property_path: Vec<String>,
        transfer: Option<crate::plan::TransferEdgesSpec>,
        on_conflict_replace: bool,
        on_remaining_fail: bool,
    },

    /// `DETACH DOCUMENT`: promote a nested DOCUMENT property to a graph node +
    /// edge within a single MVCC transaction. Optionally re-points existing
    /// edges on the source node to the new target via `TRANSFER EDGES`.
    DetachDocument {
        input: Box<LogicalOp>,
        /// Bound source-node variable from prior MATCH.
        source_variable: String,
        /// Non-empty property path into the source node (e.g. `["address"]`).
        property_path: Vec<String>,
        /// Variable name for the new target node.
        target_variable: String,
        /// Labels to apply to the new target node.
        target_labels: Vec<String>,
        /// Edge type connecting target to source. Already resolved (defaults
        /// derived at build time via `HAS_<UPPER_SNAKE(last_path_segment)>`).
        edge_type: String,
        /// Direction of the edge relative to the source node.
        edge_direction: crate::plan::EdgeFromSource,
        /// Optional edge variable (not yet exposed downstream).
        edge_variable: Option<String>,
        /// Optional `TRANSFER EDGES` specification.
        transfer: Option<crate::plan::TransferEdgesSpec>,
        /// As of [`Self::Update`].
        nodes: NodeNames,
    },

    /// `MERGE NODES (a, b) INTO <target>` — native node-merge operation.
    ///
    /// `input` produces rows binding `source_a` and `source_b` to node columns
    /// (built by the planner from a preceding MATCH). For each input row, the
    /// executor collapses the two nodes into `target` within a single MVCC
    /// transaction: property merge → edge transfer → DETACH DELETE non-target.
    MergeNodes {
        input: Box<LogicalOp>,
        source_a: String,
        source_b: String,
        target: String,
        conflict: crate::plan::MergeNodesConflictStrategy,
        transfer_edges: Option<crate::plan::TransferEdgesEndpoints>,
        duplicate: crate::plan::MergeNodesDuplicateStrategy,
        transfer_edge_properties: bool,
        /// As of [`Self::Update`].
        nodes: NodeNames,
    },

    /// CLONE NODE: deep-copy a bound node into a fresh node, optionally cloning
    /// its incident edges. `input` binds `source`; the clone is bound to
    /// `target`. Single MVCC transaction; goes through the create path (fresh
    /// id, index registration).
    CloneNode {
        input: Box<LogicalOp>,
        source: String,
        target: String,
        with_edges: bool,
        with_properties: bool,
        set_items: Vec<crate::plan::SetItem>,
        /// `AS OF <ts>`: on a temporal source, clone the valid-version of the
        /// body active at this valid-time instant instead of the current one.
        /// The clone's `valid_from` is still NOW. `None` clones the current.
        as_of: Option<crate::plan::expr::Expr>,
        /// As of [`Self::Update`], for its SET too.
        nodes: NodeNames,
    },

    /// REDIRECT EDGES: re-point a bound node's edges onto another bound node.
    /// `input` binds both `source` and `target`. Single MVCC transaction;
    /// adjacency moves via posting-list merge operators.
    RedirectEdges {
        input: Box<LogicalOp>,
        source: String,
        target: String,
        edge_types: Option<Vec<String>>,
        direction: crate::plan::RedirectDirection,
        /// As of [`Self::Update`].
        nodes: NodeNames,
    },

    /// RETYPE NODE: give the node bound to `variable` the type `label`,
    /// keeping its id, edges and auxiliary labels, with `set_items` and
    /// `remove_items` applied and the result admitted once.
    RetypeNode {
        input: Box<LogicalOp>,
        variable: String,
        label: String,
        set_items: Vec<crate::plan::SetItem>,
        remove_items: Vec<crate::plan::RemoveItem>,
        /// As of [`Self::Update`].
        nodes: NodeNames,
    },

    /// MERGE / MERGE ALL: match-or-create with optional ON MATCH SET / ON CREATE SET.
    ///
    /// When `multi = false` (MERGE): unique match — errors if >1 src OR >1 tgt matches.
    /// When `multi = true` (MERGE ALL): Cartesian product — for every (src, tgt) pair
    /// from all matching nodes, find-or-create the relationship.
    Merge {
        /// Pattern scan to find existing nodes/edges.
        pattern: Box<LogicalOp>,
        /// SET items to apply when pattern matches.
        on_match: Vec<crate::plan::SetItem>,
        /// SET items to apply when creating new pattern.
        on_create: Vec<crate::plan::SetItem>,
        /// `true` for MERGE ALL (Cartesian product), `false` for MERGE (unique match).
        multi: bool,
        /// As of [`Self::Update`], for its SETs.
        nodes: NodeNames,
    },

    /// UPSERT MATCH: atomic upsert with ON MATCH SET / ON CREATE CREATE.
    Upsert {
        /// Pattern scan to find existing nodes/edges.
        pattern: Box<LogicalOp>,
        /// SET items to apply when pattern matches.
        on_match: Vec<crate::plan::SetItem>,
        /// What to create when no match is found: the operators a CREATE of
        /// the same patterns has, or `Empty` when there is nothing to.
        on_create: Box<LogicalOp>,
        /// As of [`Self::Update`], for its SET.
        nodes: NodeNames,
    },

    /// ALTER LABEL: change schema mode for a label.
    /// DDL operation — modifies schema metadata, not graph data.
    AlterLabel { label: String, mode: String },

    /// ALTER LABEL ... SET history.layout: publish the layout a temporal
    /// type's history is written in; its stored history moves online.
    AlterLabelHistory {
        label: String,
        layout: coordinode_core::graph::node_history::HistoryLayout,
    },

    /// ALTER NODE TYPE ... SET IMPLIES: publish the labels a type is to
    /// imply as a candidate, reconciled into the label lookup and every
    /// affected index before it is put in force.
    AlterNodeTypeImplies { label: String, implies: Vec<String> },

    /// CREATE TEXT INDEX: create a full-text search index on label properties.
    CreateTextIndex {
        name: String,
        label: String,
        fields: Vec<crate::plan::TextIndexFieldSpec>,
        default_language: Option<String>,
        language_override: Option<String>,
    },

    /// DROP TEXT INDEX: remove a full-text search index.
    DropTextIndex { name: String },

    /// CREATE ENCRYPTED INDEX: create a blind-index for encrypted search on a label property.
    CreateEncryptedIndex {
        name: String,
        label: String,
        property: String,
    },

    /// DROP ENCRYPTED INDEX: remove an encrypted search index.
    DropEncryptedIndex { name: String },

    /// `CREATE [UNIQUE] [SPARSE] INDEX`: create a B-tree index on a label property.
    CreateIndex {
        name: String,
        label: String,
        property: String,
        unique: bool,
        sparse: bool,
        /// Optional partial-index filter predicate.
        filter: Option<crate::index::definition::PartialFilter>,
        /// The index's own maintenance profile; `None` inherits the
        /// namespace default.
        maintenance: Option<crate::index::IndexProfile>,
        /// `ON DUPLICATE RENAME prop`: the property the build may change to
        /// repair a stored duplicate of a unique index.
        on_duplicate_rename: Option<String>,
    },

    /// DROP INDEX: remove a B-tree index by name.
    DropIndex { name: String },

    /// `CREATE CONSTRAINT`: a named constraint on the nodes of a label.
    CreateConstraint {
        /// The constraint's name; `None` lets the engine derive one.
        name: Option<String>,
        /// An equivalent constraint, or one of the same name, already in
        /// place is not an error.
        if_not_exists: bool,
        label: String,
        properties: Vec<String>,
        kind: coordinode_core::schema::definition::ConstraintKind,
        /// How long the statement waits for the build of the index the
        /// constraint owns; `None` takes the engine's statement wait.
        wait: Option<core::time::Duration>,
        /// `ON DUPLICATE RENAME n.prop`: the property the build of the owned
        /// index may change to repair a stored duplicate.
        on_duplicate_rename: Option<String>,
        /// For a uniqueness, the nodes it holds among; `None` for every
        /// node of the label.
        scope: Option<crate::index::definition::PartialFilter>,
    },

    /// `DROP CONSTRAINT`: remove a constraint, and the index it owns.
    DropConstraint {
        name: String,
        /// A missing constraint is not an error.
        if_exists: bool,
    },

    /// An explicit maintenance-profile transition of one B-tree index:
    /// `profile`, or the namespace default when `None`.
    AlterIndexMaintenance {
        name: String,
        profile: Option<crate::index::IndexProfile>,
    },

    /// Rebuild the B-tree index `name` into a fresh generation; `label`,
    /// when the statement names one, must be the index's.
    Reindex { name: String, label: Option<String> },

    /// Set the namespace default profile for key-shaped indexes.
    SetNamespaceIndexDefault { profile: crate::index::IndexProfile },

    /// Create namespace `name` in the deployment's catalog; with
    /// `if_not_exists`, a live namespace of the name is success.
    CreateNamespace {
        name: String,
        if_not_exists: bool,
        storage: coordinode_core::namespace::NamespaceStorage,
    },

    /// Change the storage settings `change` names of namespace `name`.
    SetNamespaceStorage {
        name: String,
        change: coordinode_core::namespace::NamespaceStorage,
    },

    /// Drop namespace `name` from the deployment's catalog; with
    /// `if_exists`, an unknown name is success.
    DropNamespace { name: String, if_exists: bool },

    /// List the deployment's namespaces.
    ShowNamespaces,

    /// Commit one change to the deployment's grant catalog, acting for the
    /// statement's principal.
    Access(coordinode_core::txn::proposal::AccessChange),

    /// CREATE VECTOR INDEX: build an HNSW index on a label's vector property.
    ///
    /// Backfills existing nodes; future inserts/updates maintain the index incrementally.
    CreateVectorIndex {
        name: String,
        label: String,
        property: String,
        /// HNSW M parameter (default: 16).
        m: usize,
        /// HNSW ef_construction (default: 200).
        ef_construction: usize,
        /// Distance metric: cosine, euclidean, dot (default: cosine).
        metric: coordinode_core::graph::types::VectorMetric,
        /// Vector dimensionality (0 = infer from first vector seen).
        dimensions: u32,
        /// In-RAM quantization codec, resolved from the Cypher OPTIONS
        /// `quantization` field (or `None` default). Lifted to the
        /// logical layer so the executor can pass it straight through
        /// to `VectorIndexConfig` without re-parsing the string.
        quantization: coordinode_vector::hnsw::QuantizationCodec,
        /// Reader behaviour while the index is in the Building state,
        /// resolved from the Cypher `online_during_build` OPTIONS field.
        online_during_build: crate::index::OnlineDuringBuild,
        /// Default HNSW `ef_search` from the Cypher `ef_search` OPTIONS field
        /// (`None` = engine default 200). Stored on the index definition.
        ef_search: Option<usize>,
        /// Default rerank-candidate count from the Cypher `rerank_candidates`
        /// OPTIONS field (`None` = engine default 100).
        rerank_candidates: Option<usize>,
    },

    /// DROP VECTOR INDEX: remove an HNSW vector index by name.
    DropVectorIndex { name: String },

    /// CREATE EDGE TYPE: declare an edge-type schema entry.
    ///
    /// When `temporal = true`, instances of this edge type carry a
    /// `(valid_from, valid_to)` time interval and the storage layer
    /// keeps one edgeprop entry per `valid_from`, allowing multiple
    /// versions of the edge to coexist between the same source/target.
    CreateEdgeType {
        name: String,
        temporal: bool,
        properties: Vec<crate::plan::PropertyDecl>,
        /// The property `DISCRIMINATED BY` names; resolved against
        /// `properties` when the type is created.
        discriminated_by: Option<String>,
    },

    /// CREATE NODE TYPE: declare a node-label schema entry.
    ///
    /// When `temporal = true`, every node of this label carries the bitemporal
    /// `(valid_from, valid_to)` interval and the engine-assigned
    /// `__ingestion_ts__` field; the storage layer keeps one node record per
    /// `(node_id, valid_from)` so multiple versions of the same node coexist.
    /// The TEMPORAL flag is immutable for the lifetime of the label.
    CreateNodeType {
        name: String,
        temporal: bool,
        properties: Vec<crate::plan::PropertyDecl>,
        /// Labels every node of the type carries with it.
        implies: Vec<String>,
        /// An auxiliary label: it classifies nodes and declares nothing.
        auxiliary: bool,
    },

    /// CREATE TABLE: declare a relational TABLE label with a declared primary
    /// key and a physical storage layout. A columnar table is backed by
    /// its own columnar-mode tree; a row table stays on the node path.
    CreateTable {
        name: String,
        columns: Vec<crate::plan::TableColumn>,
        /// Primary-key column names, in declaration order. Non-empty.
        primary_key: Vec<String>,
        /// `true` for `STORAGE COLUMNAR`, `false` for `STORAGE ROW`.
        columnar: bool,
    },

    /// CREATE TRIGGER. Registers a trigger definition in the schema
    /// partition, updates the `(target, event)` index, and (in EE) notifies
    /// trigger workers of the new subscription.
    CreateTrigger { clause: crate::plan::TriggerDef },
    /// DROP TRIGGER.
    DropTrigger { name: String },

    /// DROP TABLE: drop a relational TABLE label. Tombstones the schema
    /// pointer and, for a columnar table, drops its per-table columnar tree.
    DropTable { name: String },
    /// SHOW TRIGGERS. Reads the schema partition and returns one row per
    /// registered trigger.
    ShowTriggers,
    /// SHOW SESSIONS: operational introspection. Reads the live session
    /// registry and returns one row per open client session.
    ShowSessions,
    /// SHOW TRANSACTIONS: operational introspection. Reads the live session
    /// registry and returns one row per open interactive transaction.
    ShowTransactions,
    /// SHOW CHANGE STREAMS: operational introspection. Reads the live
    /// change-stream deliveries and returns one row per stream the caller
    /// may see.
    ShowChangeStreams,
    /// ALTER TRIGGER.
    AlterTrigger {
        clause: crate::plan::AlterTriggerDef,
    },

    /// UNWIND: expand a list expression into individual rows.
    /// Produced from UNWIND expr AS variable.
    Unwind {
        input: Box<LogicalOp>,
        /// Expression that evaluates to a list.
        expr: crate::plan::expr::Expr,
        /// Variable name for each element.
        variable: String,
        /// What `variable` is.
        elements: crate::plan::expr::Elements,
        /// The variables of its input nothing above it reads: a row goes on
        /// without their columns.
        unread_above: Vec<String>,
        /// The nodes `input` has to bring the record revisions of, as
        /// [`LogicalOp::Project`] says of its own: not the one `variable`
        /// hides from here on.
        asked_revisions: Option<Arc<AskedRevisions>>,
    },

    /// Vector similarity filter: evaluates vector distance per row.
    /// Extracted from WHERE clause when planner detects vector_distance() predicate.
    /// Pipeline stage: placed after TRAVERSE, before AGGREGATE for optimal selectivity.
    VectorFilter {
        input: Box<LogicalOp>,
        /// Expression for the vector property (e.g., n.embedding).
        vector_expr: crate::plan::expr::Expr,
        /// Query vector literal or parameter.
        query_vector: crate::plan::expr::Expr,
        /// Distance function name: "vector_distance", "vector_similarity", etc.
        function: String,
        /// What the score has to satisfy for its row to pass.
        condition: ScoreCondition,
        /// Graph predicate push-down decision. Populated by the
        /// `optimize_push_down` planner pass when the upstream input contains
        /// a `Traverse`. `None` means either the input does not contain a
        /// traversal (no push-down applicable) or the optimizer pass was not
        /// invoked. The invariant contract test asserts that any plan with
        /// a `Traverse` directly preceding a `VectorFilter` carries
        /// `Some(_)` here; see
        /// [`optimize_push_down`](crate::planner::builder::optimize_push_down)
        /// and the regression
        /// test `vector_filter_after_traverse_is_always_annotated`.
        push_down: Option<crate::planner::push_down::PushDownDecision>,
    },

    /// Edge vector search: vector-first strategy for edge HNSW indexes.
    ///
    /// When estimated fan-out > threshold, the planner selects vector-first
    /// (HNSW search → extract src/tgt → verify pattern) instead of graph-first
    /// (traverse → brute-force vector distance).
    ///
    /// Decision thresholds:
    /// - < 200 edges: Graph-first (brute-force cheaper than HNSW overhead)
    /// - 200-10K + selectivity > 1%: Graph-first
    /// - 200-10K + selectivity < 1%: Vector-first
    /// - > 10K edges: Vector-first (full scan too expensive)
    EdgeVectorSearch {
        input: Box<LogicalOp>,
        /// Edge type for the HNSW index lookup.
        edge_type: String,
        /// Vector property name on the edge.
        vector_property: String,
        /// Original vector expression (e.g., r.embedding) for evaluation.
        vector_expr: crate::plan::expr::Expr,
        /// Query vector expression.
        query_vector: crate::plan::expr::Expr,
        /// Distance function name.
        function: String,
        /// What the score has to satisfy for its row to pass.
        condition: ScoreCondition,
        /// Source node variable (bound from input, used for result verification).
        source_variable: String,
        /// Target node variable (produced by this operator).
        target_variable: String,
        /// Edge variable (optional).
        edge_variable: Option<String>,
        /// Strategy chosen by planner.
        strategy: EdgeVectorStrategy,
    },

    /// Vector top-K search: returns K nearest rows by vector distance.
    ///
    /// Extracted from the pattern `Sort(vector_distance(n.prop, q) ASC) + Limit(K)`
    /// where `n.prop` has an HNSW vector index. Uses `HnswIndex::search(q, K)` for
    /// O(log N) retrieval instead of brute-force O(N) scan.
    ///
    /// Fallback to brute-force computation per row when:
    /// - No HNSW index exists for the (label, property) pair
    /// - Input rows do not correspond to a full NodeScan (e.g. after Filter/Traverse)
    VectorTopK {
        input: Box<LogicalOp>,
        /// Expression for the vector property (e.g., `n.embedding`).
        vector_expr: crate::plan::expr::Expr,
        /// Query vector literal or parameter.
        query_vector: crate::plan::expr::Expr,
        /// Distance function name: `vector_distance`, `vector_similarity`, `vector_dot`, `vector_manhattan`.
        function: String,
        /// Top-K count (from LIMIT clause).
        k: usize,
        /// Optional distance alias (e.g., `AS d` in `WITH n, vector_distance(n.emb, $q) AS d`).
        /// When present, the resulting rows include a column with the computed distance.
        distance_alias: Option<String>,
        /// Planner annotation: `Some("name, metric")` when an HNSW index of
        /// (label, property) ranks by the function, e.g. `"item_emb, cosine"`.
        /// Set by `annotate_vector_top_k` and shown by EXPLAIN,
        /// `HnswScan(item_emb, cosine)` vs `BruteForce`. The executor resolves
        /// the index from the label the plan proves or the rows carry.
        hnsw_index: Option<String>,
        /// Pushed-down graph predicate for ACORN-style filtered search.
        ///
        /// Set by the planner when a sibling MATCH / WHERE clause restricts the
        /// candidate set to a label or a small property predicate that can be
        /// evaluated cheaply from a node id. When set, the executor routes
        /// through `HnswIndex::search_with_visibility` and admits the nodes
        /// of the input rows, which the statement's view already passed
        /// through that clause; the descriptor itself is never judged on a
        /// node as it is by then. None falls back to the unfiltered search.
        predicate: Option<VectorPredicate>,
    },

    /// Keep rows whose node occurs in the matching postings for `text_match`.
    TextFilter {
        input: Box<LogicalOp>,
        /// Expression for the text field (e.g., a.body).
        text_expr: crate::plan::expr::Expr,
        /// The label the pattern below proves every searched node carries;
        /// `None` when only the rows tell which index to search.
        label: Option<String>,
        /// The text searched for: a literal, or the parameter each call binds.
        query: crate::plan::expr::Expr,
        /// Optional language for query tokenization (3-arg text_match), given
        /// as `query` is. When None, uses the index's default language.
        language: Option<crate::plan::expr::Expr>,
        /// A private column for this predicate when a row has multiple scores.
        score_column: Option<String>,
    },

    /// Tell each row whether its node occurs in the matching postings for a
    /// `text_match` that is not a conjunct of its own (under `OR` or `NOT`, in
    /// a column or a sort key), and keep every row: the expression above reads
    /// the answer. NULL for a row without the text, or a NULL search.
    TextPredicate {
        input: Box<LogicalOp>,
        /// The property matched: `variable.property`.
        text_expr: crate::plan::expr::Expr,
        /// As [`LogicalOp::TextFilter`] has it.
        label: Option<String>,
        /// The text searched for: a literal, or the parameter each call binds.
        query: crate::plan::expr::Expr,
        /// Optional language for query tokenization, given as `query` is.
        language: Option<crate::plan::expr::Expr>,
        /// The private column of the answer.
        column: String,
    },

    /// Encrypted search filter: evaluates encrypted_match() per row.
    /// Extracted from WHERE clause when planner detects encrypted_match() predicate.
    /// Uses SSE (Searchable Symmetric Encryption) token lookup via storage-backed index.
    EncryptedFilter {
        input: Box<LogicalOp>,
        /// Expression for the encrypted field (e.g., u.email).
        field_expr: crate::plan::expr::Expr,
        /// Search token expression (parameter or literal bytes).
        token_expr: crate::plan::expr::Expr,
    },

    /// Left outer join for OPTIONAL MATCH: if the right side produces no rows,
    /// emit the left row with NULLs for the right variables.
    LeftOuterJoin {
        left: Box<LogicalOp>,
        right: Box<LogicalOp>,
    },

    /// Shortest path between two bound variables.
    ShortestPath {
        input: Box<LogicalOp>,
        /// Source variable (must be bound).
        source: String,
        /// Target variable (must be bound).
        target: String,
        /// Edge types to traverse.
        edge_types: Vec<String>,
        /// Traversal direction.
        direction: Direction,
        /// Maximum depth (from variable-length bound, capped at 10).
        max_depth: u64,
        /// Variable to bind the resulting path.
        path_variable: String,
    },

    /// Procedure call: `CALL db.advisor.suggestions() YIELD ...`. Runs once
    /// per input row, with the arguments evaluated against that row; each
    /// output row extends the input row with the yielded variables.
    ProcedureCall {
        /// Rows the call runs for; `Empty` when the call starts the query.
        input: Box<LogicalOp>,
        /// Dotted procedure name.
        procedure: String,
        /// Positional arguments, evaluated per input row.
        args: Vec<crate::plan::expr::Expr>,
        /// The columns to bind and the variable each binds. `None` binds
        /// every output column under its own name, which only a standalone
        /// call may do unless the procedure has no outputs.
        yields: Option<Vec<YieldColumn>>,
        /// `YIELD ... WHERE` predicate over the yielded variables.
        filter: Option<crate::plan::expr::Expr>,
        /// Whether the call is the whole query.
        standalone: bool,
    },

    /// Rank Fusion (Reciprocal Rank Fusion) operator — materializes the input
    /// row set, scores each row against every method expression, assigns
    /// 1-based competition ranks per method (ties broken by node_id), then
    /// writes `Σ 1/(k + rank_i)` with `k = 60` into the `__rrf_score__`
    /// column on every output row.
    ///
    /// Produced by the planner when `rrf_score([methods…], {vector:…, text:…})`
    /// is detected in a `Project` or `Sort` expression. Rank assignment is
    /// positional over the full input — this is a materializing operator, not
    /// a per-row scalar.
    ///
    /// `shard_overfetch_cap` is `None` for single-node CE. For the distributed
    /// plan the shard-local stage sets this to `Some(K * 3)` so
    /// each shard emits its top-K×3 rows with per-method ranks, and the
    /// coordinator stage re-ranks the union without a cap.
    RankFuse {
        input: Box<LogicalOp>,
        /// Non-empty list of method expressions (e.g. `n.embedding`, `r.ctx_emb`,
        /// `n.body`). Each is resolved at execution time to either a vector
        /// (HNSW index or edge vector property, metric from index config) or
        /// text (BM25 via `TextIndexRegistry`).
        methods: Vec<crate::plan::expr::Expr>,
        /// Query vector component (from Map key `vector`). Required when at
        /// least one method resolves to a vector.
        query_vector: Option<crate::plan::expr::Expr>,
        /// Query text component (from Map key `text`). Required when at least
        /// one method resolves to text.
        query_text: Option<crate::plan::expr::Expr>,
        /// Per-shard overfetch cap (distributed RankFuse). `None` in CE /
        /// single-node — always processes the full input.
        shard_overfetch_cap: Option<usize>,
        /// Fusion kernel — RRF (default, rank-based) or score-aware variants.
        /// Defaults to `Rrf { k: 60 }` so existing callers see no behavioural
        /// change. New callers wire up `cc_score(...)` or `dbsf_score(...)`.
        fusion: FusionStrategy,
    },

    /// Document-level aggregate score.
    ///
    /// For each input row that binds `doc_variable` to a Document node,
    /// traverse outward `HAS_CHUNK` edges, score each chunk against the
    /// query vector (cosine similarity), and compute
    /// `α·max_chunk + β·avg_chunk + γ·coverage` into the `__doc_score__`
    /// column, where `coverage = matching_chunks / total_chunks` and a
    /// chunk is "matching" when its embedding is present and cosine
    /// similarity is non-negative.
    ///
    /// Produced by the planner when `doc_score(doc, query [, α, β, γ])` or
    /// `doc_score(doc, query, {alpha, beta, gamma})` is detected in a
    /// Project / Sort expression. Correlated per input row — not a single
    /// materialising pass like `RankFuse`.
    DocScore {
        input: Box<LogicalOp>,
        /// Variable bound to a Document node whose HAS_CHUNK children get scored.
        doc_variable: String,
        /// Query vector (or expression resolving to `Vec<f32>`).
        query_vector: crate::plan::expr::Expr,
        /// α weight on max_chunk_score. Default 0.5.
        alpha: crate::plan::expr::Expr,
        /// β weight on avg_chunk_score. Default 0.3.
        beta: crate::plan::expr::Expr,
        /// γ weight on coverage (matching / total). Default 0.2.
        gamma: crate::plan::expr::Expr,
    },

    /// Late-interaction (ColBERT-style) top-K via the MaxSim scalar.
    ///
    /// Extracted from the pattern `Sort(maxsim_score(d.tokens, q) DESC) +
    /// Limit(K)` over a Project input. Replaces the generic
    /// Sort + Limit pipeline with a single bounded min-heap pass:
    /// O(N log K) instead of O(N log N) plus avoids materialising the
    /// full sort buffer.
    ///
    /// Brute-force over the input rows in v1; a PLAID-style centroid
    /// pruning pre-step will plug in here when added.
    MaxSimTopK {
        input: Box<LogicalOp>,
        /// Expression for the document's multi-vector property
        /// (e.g. `n.token_embeddings`).
        doc_expr: crate::plan::expr::Expr,
        /// Query matrix expression (literal or parameter).
        query_expr: crate::plan::expr::Expr,
        /// Top-K count (from LIMIT clause).
        k: usize,
        /// Optional score alias (`AS s` in `RETURN ... AS s`). When set,
        /// the resulting rows include a column with the computed score.
        score_alias: Option<String>,
    },

    /// HNSW index access path: a SOURCE operator (peer of NodeScan).
    ///
    /// Replaces the `NodeScan -> [star Project] -> Sort(vector fn) ->
    /// Limit(k)` chain when the query is a pure vector top-K over one
    /// label with a registered HNSW index and no intermediate filters.
    /// The executor asks the index for the top-k candidates and
    /// point-fetches ONLY those k nodes from storage, making the query
    /// O(k) storage reads instead of the O(N) full-label
    /// materialisation that scan-then-rank pays.
    ///
    /// Queries with additional predicates keep the NodeScan +
    /// VectorTopK path (which composes with filtered HNSW search).
    HnswScan {
        /// Label whose index serves the scan.
        label: String,
        /// Vector property the index covers.
        property: String,
        /// Row binding name for the fetched node (the MATCH variable).
        binding: String,
        /// Query vector expression (parameter or literal).
        query_vector: crate::plan::expr::Expr,
        /// Top-K count (from the LIMIT clause).
        k: usize,
        /// Distance function from the original ORDER BY
        /// (`vector_distance` / `vector_similarity` / ...). Determines
        /// result ordering semantics and the score column value.
        function: String,
        /// Optional alias binding the computed distance into result rows.
        distance_alias: Option<String>,
        /// Registered index name (for EXPLAIN and executor lookup).
        index_name: String,
        /// The query keeps only nodes whose ordering key is not NULL (it
        /// filters `<ordering expression> IS NOT NULL`): exactly the nodes
        /// the index holds. Otherwise nodes without a vector take part with
        /// NULL keys, which only a scan of the label finds.
        vectors_only: bool,
    },

    /// Full-text index access path: a SOURCE operator (peer of NodeScan).
    ///
    /// Replaces `TextFilter { input: NodeScan }` when a text index covers the
    /// label and property: the executor asks the index for every match and
    /// point-fetches only those nodes, instead of materialising the whole
    /// label to keep the few rows the index names. Membership and scores are
    /// the index view's, as for `TextFilter`; the score lands in each row the
    /// same way, for `text_score()`.
    TextIndexScan {
        /// Label whose index serves the scan.
        label: String,
        /// Text property the index covers.
        property: String,
        /// Row binding name for the fetched node (the MATCH variable).
        binding: String,
        /// The text searched for: a literal, or the parameter each call binds.
        query: crate::plan::expr::Expr,
        /// A literal or a parameter selecting the analyzer. Omit for the index default.
        language: Option<crate::plan::expr::Expr>,
        /// The score column requested from the filter replaced by this scan.
        score_column: Option<String>,
    },

    /// `FOREACH (variable IN list | body)`: for each input row and each element
    /// of `list` (evaluated per row), bind `variable` and run the `body`
    /// sub-plan of updating operators. Pass-through: the input rows continue
    /// downstream unchanged. The body's leaf is `Empty`, which the executor
    /// fills with the per-iteration scope (input row + bound `variable`).
    Foreach {
        input: Box<LogicalOp>,
        variable: String,
        list: crate::plan::expr::Expr,
        /// What `variable` is.
        elements: crate::plan::expr::Elements,
        body: Box<LogicalOp>,
    },

    /// `CALL { subquery }` / `OPTIONAL CALL { subquery }`: run the `body`
    /// sub-plan per input row, joining its result columns onto each outer row.
    /// A correlated body (leading `WITH` importing outer variables) reads the
    /// per-row scope injected at its `Empty` leaf; an uncorrelated body scans
    /// independently. When `optional` is set and the body yields no rows, the
    /// outer row is preserved (NULLs for the subquery columns).
    CallSubquery {
        input: Box<LogicalOp>,
        body: Box<LogicalOp>,
        optional: bool,
        /// The nodes `input` has to bring the record revisions of, as
        /// [`LogicalOp::Project`] says of its own: not those every row of
        /// `body` hides, unless `body` itself reads them.
        asked_revisions: Option<Arc<AskedRevisions>>,
        /// The same for the operators of `body`.
        body_revisions: Option<Arc<AskedRevisions>>,
    },

    /// Empty input (no rows, used as leaf for standalone CREATE).
    Empty,
}

impl LogicalOp {
    /// Whether the statement is a change to, or a listing of, the
    /// deployment's catalog rather than an access to the data of the
    /// namespace it runs in: its own right decides it (to create or list
    /// namespaces, admin on the namespace it names, or the grant rules where
    /// an access change applies), not a right on the session's namespace.
    #[must_use]
    pub fn is_deployment_catalog_statement(&self) -> bool {
        matches!(
            self,
            Self::CreateNamespace { .. }
                | Self::DropNamespace { .. }
                | Self::SetNamespaceStorage { .. }
                | Self::ShowNamespaces
                | Self::Access(_)
        )
    }

    /// Whether the statement changes the catalog by names alone and can wait
    /// for the change to be carried out: it takes no parameter and has no
    /// access path to choose, so it runs as it was lowered.
    #[must_use]
    pub fn runs_as_lowered(&self) -> bool {
        matches!(
            self,
            Self::AlterNodeTypeImplies { .. }
                | Self::CreateIndex { .. }
                | Self::CreateConstraint { .. }
                | Self::Reindex { .. }
        )
    }

    /// Whether this statement reports the live operations of the member it
    /// runs on (its sessions, transactions, change streams): it answers there,
    /// never on another member, whatever its read preference says, and reads
    /// no data a fence would have to bring up to date.
    #[must_use]
    pub fn inspects_this_member(&self) -> bool {
        matches!(
            self,
            Self::ShowSessions | Self::ShowTransactions | Self::ShowChangeStreams
        )
    }

    /// The operator's name, as EXPLAIN shows it.
    pub fn operator_name(&self) -> &'static str {
        match self {
            Self::Extension { .. } => "Extension",
            Self::NodeScan { .. } => "NodeScan",
            Self::Traverse { .. } => "Traverse",
            Self::IndexScan { .. } => "IndexScan",
            Self::NodeCountFromCounter { .. } => "NodeCountFromCounter",
            Self::Filter { .. } => "Filter",
            Self::Project { .. } => "Project",
            Self::Aggregate { .. } => "Aggregate",
            Self::Sort { .. } => "Sort",
            Self::Limit { .. } => "Limit",
            Self::Skip { .. } => "Skip",
            Self::CartesianProduct { .. } => "CartesianProduct",
            Self::Union { .. } => "Union",
            Self::CreateNode { .. } => "CreateNode",
            Self::CreateEdge { .. } => "CreateEdge",
            Self::Update { .. } => "Update",
            Self::RemoveOp { .. } => "Remove",
            Self::Delete { .. } => "Delete",
            Self::AttachDocument { .. } => "AttachDocument",
            Self::DetachDocument { .. } => "DetachDocument",
            Self::MergeNodes { .. } => "MergeNodes",
            Self::CloneNode { .. } => "CloneNode",
            Self::RedirectEdges { .. } => "RedirectEdges",
            Self::RetypeNode { .. } => "RetypeNode",
            Self::Merge { .. } => "Merge",
            Self::Upsert { .. } => "Upsert",
            Self::AlterLabel { .. } => "AlterLabel",
            Self::AlterLabelHistory { .. } => "AlterLabelHistory",
            Self::AlterNodeTypeImplies { .. } => "AlterNodeTypeImplies",
            Self::CreateTextIndex { .. } => "CreateTextIndex",
            Self::DropTextIndex { .. } => "DropTextIndex",
            Self::CreateEncryptedIndex { .. } => "CreateEncryptedIndex",
            Self::DropEncryptedIndex { .. } => "DropEncryptedIndex",
            Self::CreateIndex { .. } => "CreateIndex",
            Self::DropIndex { .. } => "DropIndex",
            Self::CreateConstraint { .. } => "CreateConstraint",
            Self::DropConstraint { .. } => "DropConstraint",
            Self::AlterIndexMaintenance { .. } => "AlterIndexMaintenance",
            Self::Reindex { .. } => "Reindex",
            Self::SetNamespaceIndexDefault { .. } => "SetNamespaceIndexDefault",
            Self::CreateNamespace { .. } => "CreateNamespace",
            Self::DropNamespace { .. } => "DropNamespace",
            Self::SetNamespaceStorage { .. } => "SetNamespaceStorage",
            Self::ShowNamespaces => "ShowNamespaces",
            Self::Access(_) => "Access",
            Self::CreateVectorIndex { .. } => "CreateVectorIndex",
            Self::DropVectorIndex { .. } => "DropVectorIndex",
            Self::CreateEdgeType { .. } => "CreateEdgeType",
            Self::CreateNodeType { .. } => "CreateNodeType",
            Self::CreateTable { .. } => "CreateTable",
            Self::CreateTrigger { .. } => "CreateTrigger",
            Self::DropTrigger { .. } => "DropTrigger",
            Self::DropTable { .. } => "DropTable",
            Self::ShowTriggers => "ShowTriggers",
            Self::ShowSessions => "ShowSessions",
            Self::ShowTransactions => "ShowTransactions",
            Self::ShowChangeStreams => "ShowChangeStreams",
            Self::AlterTrigger { .. } => "AlterTrigger",
            Self::Unwind { .. } => "Unwind",
            Self::VectorFilter { .. } => "VectorFilter",
            Self::EdgeVectorSearch { .. } => "EdgeVectorSearch",
            Self::VectorTopK { .. } => "VectorTopK",
            Self::TextFilter { .. } => "TextFilter",
            Self::TextPredicate { .. } => "TextPredicate",
            Self::EncryptedFilter { .. } => "EncryptedFilter",
            Self::LeftOuterJoin { .. } => "LeftOuterJoin",
            Self::ShortestPath { .. } => "ShortestPath",
            Self::ProcedureCall { .. } => "ProcedureCall",
            Self::RankFuse { .. } => "RankFuse",
            Self::DocScore { .. } => "DocScore",
            Self::MaxSimTopK { .. } => "MaxSimTopK",
            Self::HnswScan { .. } => "HnswScan",
            Self::TextIndexScan { .. } => "TextIndexScan",
            Self::Foreach { .. } => "Foreach",
            Self::CallSubquery { .. } => "CallSubquery",
            Self::Empty => "Empty",
        }
    }

    /// Replace every child operator this one reads rows from with `f(child)`,
    /// leaving the operator itself as it is: a rewrite pass applies itself to
    /// the whole tree through this, so no operator's input escapes it. The
    /// pattern of MERGE and UPSERT is not a child: it is the template their
    /// execution matches and creates from, read in its written shape. Nor is
    /// what an UPSERT creates: it reads no rows but the one it runs for.
    #[must_use]
    pub fn map_inputs(mut self, mut f: impl FnMut(LogicalOp) -> LogicalOp) -> LogicalOp {
        let mut apply = |child: &mut LogicalOp| {
            let taken = std::mem::replace(child, LogicalOp::Empty);
            *child = f(taken);
        };
        match &mut self {
            LogicalOp::Traverse { input, .. }
            | LogicalOp::Filter { input, .. }
            | LogicalOp::Project { input, .. }
            | LogicalOp::Aggregate { input, .. }
            | LogicalOp::Sort { input, .. }
            | LogicalOp::Limit { input, .. }
            | LogicalOp::Skip { input, .. }
            | LogicalOp::CreateEdge { input, .. }
            | LogicalOp::Update { input, .. }
            | LogicalOp::RemoveOp { input, .. }
            | LogicalOp::Delete { input, .. }
            | LogicalOp::AttachDocument { input, .. }
            | LogicalOp::DetachDocument { input, .. }
            | LogicalOp::MergeNodes { input, .. }
            | LogicalOp::CloneNode { input, .. }
            | LogicalOp::RedirectEdges { input, .. }
            | LogicalOp::RetypeNode { input, .. }
            | LogicalOp::Unwind { input, .. }
            | LogicalOp::VectorFilter { input, .. }
            | LogicalOp::EdgeVectorSearch { input, .. }
            | LogicalOp::VectorTopK { input, .. }
            | LogicalOp::TextFilter { input, .. }
            | LogicalOp::TextPredicate { input, .. }
            | LogicalOp::EncryptedFilter { input, .. }
            | LogicalOp::ShortestPath { input, .. }
            | LogicalOp::ProcedureCall { input, .. }
            | LogicalOp::RankFuse { input, .. }
            | LogicalOp::DocScore { input, .. }
            | LogicalOp::MaxSimTopK { input, .. } => apply(input),
            LogicalOp::NodeCountFromCounter { fallback, .. } => apply(fallback),
            LogicalOp::CartesianProduct { left, right }
            | LogicalOp::LeftOuterJoin { left, right } => {
                apply(left);
                apply(right);
            }
            LogicalOp::Foreach { input, body, .. }
            | LogicalOp::CallSubquery { input, body, .. } => {
                apply(input);
                apply(body);
            }
            LogicalOp::CreateNode { input, .. } => {
                if let Some(input) = input {
                    apply(input);
                }
            }
            LogicalOp::Union { inputs, .. } => inputs.iter_mut().for_each(&mut apply),
            LogicalOp::Merge { .. }
            | LogicalOp::Upsert { .. }
            | LogicalOp::Extension { .. }
            | LogicalOp::NodeScan { .. }
            | LogicalOp::IndexScan { .. }
            | LogicalOp::HnswScan { .. }
            | LogicalOp::TextIndexScan { .. }
            | LogicalOp::Empty
            | LogicalOp::AlterLabel { .. }
            | LogicalOp::AlterLabelHistory { .. }
            | LogicalOp::AlterNodeTypeImplies { .. }
            | LogicalOp::CreateTextIndex { .. }
            | LogicalOp::DropTextIndex { .. }
            | LogicalOp::CreateEncryptedIndex { .. }
            | LogicalOp::DropEncryptedIndex { .. }
            | LogicalOp::CreateIndex { .. }
            | LogicalOp::DropIndex { .. }
            | LogicalOp::CreateConstraint { .. }
            | LogicalOp::DropConstraint { .. }
            | LogicalOp::AlterIndexMaintenance { .. }
            | LogicalOp::Reindex { .. }
            | LogicalOp::SetNamespaceIndexDefault { .. }
            | LogicalOp::CreateNamespace { .. }
            | LogicalOp::DropNamespace { .. }
            | LogicalOp::SetNamespaceStorage { .. }
            | LogicalOp::ShowNamespaces
            | LogicalOp::Access(_)
            | LogicalOp::CreateVectorIndex { .. }
            | LogicalOp::DropVectorIndex { .. }
            | LogicalOp::CreateEdgeType { .. }
            | LogicalOp::CreateNodeType { .. }
            | LogicalOp::CreateTable { .. }
            | LogicalOp::CreateTrigger { .. }
            | LogicalOp::DropTrigger { .. }
            | LogicalOp::DropTable { .. }
            | LogicalOp::ShowTriggers
            | LogicalOp::ShowSessions
            | LogicalOp::ShowTransactions
            | LogicalOp::ShowChangeStreams
            | LogicalOp::AlterTrigger { .. } => {}
        }
        self
    }

    /// Replace all `Expr::Parameter` nodes in this operator tree with literal
    /// values, `paid` paying for each copy.
    ///
    /// # Errors
    ///
    /// What stopped the budget; the tree is then bound in part.
    pub fn substitute_params(
        &mut self,
        params: &HashMap<String, Value>,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        let mut bound = Ok(());
        self.for_each_expr_mut(&mut |expr| {
            if bound.is_ok() {
                bound = expr.substitute_params(params, paid);
            }
        });
        bound
    }

    /// Replace the root of every subquery plan the operator tree's
    /// expressions hold with `f(root)`. Plans nested inside a subquery plan
    /// are `f`'s to reach: a pass applying itself to the whole query passes
    /// itself as `f`.
    #[must_use]
    pub fn map_subplans(mut self, f: &mut impl FnMut(LogicalOp) -> LogicalOp) -> LogicalOp {
        let mut on_plan = |plan: &mut LogicalPlan| {
            let root = std::mem::replace(&mut plan.root, LogicalOp::Empty);
            plan.root = f(root);
        };
        self.for_each_expr_mut(&mut |expr| expr.for_each_subplan_mut(&mut on_plan));
        self
    }

    /// Call `f` on every expression the operator tree holds (each operator's
    /// own, its inputs', the MERGE and UPSERT patterns' and SET items'), at
    /// its top: the expression's children are `f`'s to reach.
    pub fn for_each_expr_mut(&mut self, f: &mut impl FnMut(&mut crate::plan::expr::Expr)) {
        self.for_each_input_mut(&mut |input| input.for_each_expr_mut(f));
        self.for_each_own_expr_mut(f);
    }

    /// Call `f` on each operator directly below this one, in the order they
    /// run. Subquery plans in expressions are not among them, nor what an
    /// UPSERT creates with.
    pub(crate) fn for_each_input_mut(&mut self, f: &mut impl FnMut(&mut LogicalOp)) {
        if let LogicalOp::Upsert { pattern, .. } = self {
            return f(pattern);
        }
        self.for_each_child_mut(&mut |child| {
            if let OpChild::Op(input) = child {
                f(input);
            }
        });
    }

    /// Call `f` on the expressions of this operator alone, each at its top;
    /// those an UPSERT creates with are its own.
    pub(crate) fn for_each_own_expr_mut(
        &mut self,
        f: &mut impl FnMut(&mut crate::plan::expr::Expr),
    ) {
        let creates = matches!(self, LogicalOp::Upsert { .. });
        self.for_each_child_mut(&mut |child| match child {
            OpChild::Expr(expr) => f(expr),
            OpChild::Op(_) => {}
        });
        if creates && let LogicalOp::Upsert { on_create, .. } = self {
            on_create.for_each_expr_mut(f);
        }
    }

    /// Call `f` on each direct child of this operator, in the order they run:
    /// an operator before the expressions that read its rows, what an UPSERT
    /// creates with among the operators.
    pub(crate) fn for_each_child_mut<'a>(&'a mut self, f: &mut impl FnMut(OpChild<'a>)) {
        match self {
            LogicalOp::NodeScan {
                property_filters, ..
            } => for_each_property_expr(property_filters, f),
            LogicalOp::Traverse {
                input,
                target_filters,
                edge_filters,
                ..
            } => {
                f(OpChild::Op(input));
                for_each_property_expr(target_filters, f);
                for_each_property_expr(edge_filters, f);
            }
            LogicalOp::IndexScan { value_expr, .. } => f(OpChild::Expr(value_expr)),
            LogicalOp::HnswScan { query_vector, .. } => f(OpChild::Expr(query_vector)),
            LogicalOp::TextIndexScan {
                query, language, ..
            } => for_each_text_argument(query, language, f),
            LogicalOp::Filter { input, predicate } => {
                f(OpChild::Op(input));
                f(OpChild::Expr(predicate));
            }
            LogicalOp::Project { input, items, .. } => {
                f(OpChild::Op(input));
                for item in items {
                    f(OpChild::Expr(&mut item.expr));
                }
            }
            LogicalOp::Aggregate {
                input,
                group_by,
                aggregates,
                ..
            } => {
                f(OpChild::Op(input));
                for key in group_by {
                    f(OpChild::Expr(&mut key.expr));
                }
                for agg in aggregates {
                    f(OpChild::Expr(&mut agg.arg));
                    if let Some(percentile) = &mut agg.percentile_expr {
                        f(OpChild::Expr(percentile));
                    }
                }
            }
            LogicalOp::Sort { input, items } => {
                f(OpChild::Op(input));
                for item in items {
                    f(OpChild::Expr(&mut item.expr));
                }
            }
            LogicalOp::Limit { input, count } | LogicalOp::Skip { input, count } => {
                f(OpChild::Op(input));
                f(OpChild::Expr(count));
            }
            LogicalOp::CartesianProduct { left, right }
            | LogicalOp::LeftOuterJoin { left, right } => {
                f(OpChild::Op(left));
                f(OpChild::Op(right));
            }
            LogicalOp::Union { inputs, .. } => {
                for input in inputs {
                    f(OpChild::Op(input));
                }
            }
            LogicalOp::Foreach {
                input, list, body, ..
            } => {
                f(OpChild::Op(input));
                f(OpChild::Expr(list));
                f(OpChild::Op(body));
            }
            LogicalOp::CallSubquery { input, body, .. } => {
                f(OpChild::Op(input));
                f(OpChild::Op(body));
            }
            LogicalOp::CreateNode {
                input, properties, ..
            } => {
                if let Some(input) = input {
                    f(OpChild::Op(input));
                }
                for_each_property_expr(properties, f);
            }
            LogicalOp::CreateEdge {
                input, properties, ..
            } => {
                f(OpChild::Op(input));
                for_each_property_expr(properties, f);
            }
            LogicalOp::Update { input, items, .. }
            | LogicalOp::RetypeNode {
                input,
                set_items: items,
                ..
            } => {
                f(OpChild::Op(input));
                for_each_set_expr(items, f);
            }
            LogicalOp::NodeCountFromCounter {
                fallback: input, ..
            }
            | LogicalOp::RemoveOp { input, .. }
            | LogicalOp::Delete { input, .. }
            | LogicalOp::ShortestPath { input, .. }
            | LogicalOp::RedirectEdges { input, .. } => f(OpChild::Op(input)),
            LogicalOp::TextFilter {
                input,
                text_expr,
                query,
                language,
                ..
            }
            | LogicalOp::TextPredicate {
                input,
                text_expr,
                query,
                language,
                ..
            } => {
                f(OpChild::Op(input));
                f(OpChild::Expr(text_expr));
                for_each_text_argument(query, language, f);
            }
            LogicalOp::DetachDocument {
                input, transfer, ..
            }
            | LogicalOp::AttachDocument {
                input, transfer, ..
            } => {
                f(OpChild::Op(input));
                if let Some(t) = transfer {
                    f(OpChild::Expr(&mut t.predicate));
                }
            }
            LogicalOp::Merge {
                pattern,
                on_match,
                on_create,
                ..
            } => {
                f(OpChild::Op(pattern));
                for_each_set_expr(on_match, f);
                for_each_set_expr(on_create, f);
            }
            LogicalOp::Upsert {
                pattern,
                on_match,
                on_create,
                ..
            } => {
                f(OpChild::Op(pattern));
                for_each_set_expr(on_match, f);
                f(OpChild::Op(on_create));
            }
            LogicalOp::Unwind { input, expr, .. } => {
                f(OpChild::Op(input));
                f(OpChild::Expr(expr));
            }
            LogicalOp::VectorFilter {
                input,
                vector_expr,
                query_vector,
                condition,
                ..
            }
            | LogicalOp::EdgeVectorSearch {
                input,
                vector_expr,
                query_vector,
                condition,
                ..
            } => {
                f(OpChild::Op(input));
                f(OpChild::Expr(vector_expr));
                f(OpChild::Expr(query_vector));
                f(OpChild::Expr(&mut condition.threshold));
                if let Some(weight) = &mut condition.weight {
                    f(OpChild::Expr(weight));
                }
            }
            LogicalOp::VectorTopK {
                input,
                vector_expr: a,
                query_vector: b,
                ..
            }
            | LogicalOp::MaxSimTopK {
                input,
                doc_expr: a,
                query_expr: b,
                ..
            }
            | LogicalOp::EncryptedFilter {
                input,
                field_expr: a,
                token_expr: b,
            } => {
                f(OpChild::Op(input));
                f(OpChild::Expr(a));
                f(OpChild::Expr(b));
            }
            LogicalOp::ProcedureCall {
                input,
                args,
                filter,
                ..
            } => {
                f(OpChild::Op(input));
                for expr in args.iter_mut().chain(filter) {
                    f(OpChild::Expr(expr));
                }
            }
            LogicalOp::RankFuse {
                input,
                methods,
                query_vector,
                query_text,
                ..
            } => {
                f(OpChild::Op(input));
                for expr in methods.iter_mut().chain(query_vector).chain(query_text) {
                    f(OpChild::Expr(expr));
                }
            }
            LogicalOp::DocScore {
                input,
                query_vector,
                alpha,
                beta,
                gamma,
                ..
            } => {
                f(OpChild::Op(input));
                for expr in [query_vector, alpha, beta, gamma] {
                    f(OpChild::Expr(expr));
                }
            }
            LogicalOp::MergeNodes {
                input, conflict, ..
            } => {
                f(OpChild::Op(input));
                if let crate::plan::MergeNodesConflictStrategy::SetExpressions(items) = conflict {
                    for_each_set_expr(items, f);
                }
            }
            LogicalOp::CloneNode {
                input,
                set_items,
                as_of,
                ..
            } => {
                f(OpChild::Op(input));
                for_each_set_expr(set_items, f);
                if let Some(e) = as_of {
                    f(OpChild::Expr(e));
                }
            }
            // An extension's payload is opaque; the rest define or show.
            LogicalOp::Extension { .. }
            | LogicalOp::AlterLabel { .. }
            | LogicalOp::AlterLabelHistory { .. }
            | LogicalOp::AlterNodeTypeImplies { .. }
            | LogicalOp::CreateTextIndex { .. }
            | LogicalOp::DropTextIndex { .. }
            | LogicalOp::CreateEncryptedIndex { .. }
            | LogicalOp::DropEncryptedIndex { .. }
            | LogicalOp::CreateIndex { .. }
            | LogicalOp::DropIndex { .. }
            | LogicalOp::CreateConstraint { .. }
            | LogicalOp::DropConstraint { .. }
            | LogicalOp::AlterIndexMaintenance { .. }
            | LogicalOp::Reindex { .. }
            | LogicalOp::SetNamespaceIndexDefault { .. }
            | LogicalOp::CreateNamespace { .. }
            | LogicalOp::DropNamespace { .. }
            | LogicalOp::SetNamespaceStorage { .. }
            | LogicalOp::ShowNamespaces
            | LogicalOp::Access(_)
            | LogicalOp::CreateVectorIndex { .. }
            | LogicalOp::DropVectorIndex { .. }
            | LogicalOp::CreateEdgeType { .. }
            | LogicalOp::CreateNodeType { .. }
            | LogicalOp::CreateTable { .. }
            | LogicalOp::DropTable { .. }
            | LogicalOp::CreateTrigger { .. }
            | LogicalOp::DropTrigger { .. }
            | LogicalOp::ShowTriggers
            | LogicalOp::ShowSessions
            | LogicalOp::ShowTransactions
            | LogicalOp::ShowChangeStreams
            | LogicalOp::AlterTrigger { .. }
            | LogicalOp::Empty => {}
        }
    }
}

/// A direct child of a [`LogicalOp`]: an operator it runs, or an expression
/// of its own.
pub(crate) enum OpChild<'a> {
    /// An input, a body or a pattern.
    Op(&'a mut LogicalOp),
    /// A predicate, item, key, argument or value.
    Expr(&'a mut crate::plan::expr::Expr),
}

/// Call `f` on the expression each named property is given or compared to.
fn for_each_property_expr<'a>(
    properties: &'a mut [(String, crate::plan::expr::Expr)],
    f: &mut impl FnMut(OpChild<'a>),
) {
    for (_, expr) in properties {
        f(OpChild::Expr(expr));
    }
}

/// Call `f` on what a text search looks for and the language it is in.
fn for_each_text_argument<'a>(
    query: &'a mut crate::plan::expr::Expr,
    language: &'a mut Option<crate::plan::expr::Expr>,
    f: &mut impl FnMut(OpChild<'a>),
) {
    f(OpChild::Expr(query));
    if let Some(language) = language {
        f(OpChild::Expr(language));
    }
}

/// Call `f` on the expressions of SET `items`.
pub(super) fn for_each_set_expr<'a>(
    items: &'a mut [crate::plan::SetItem],
    f: &mut impl FnMut(OpChild<'a>),
) {
    use crate::plan::SetItem;
    for item in items {
        match item {
            SetItem::Property { expr, .. }
            | SetItem::PropertyPath { expr, .. }
            | SetItem::ReplaceProperties { expr, .. }
            | SetItem::MergeProperties { expr, .. } => f(OpChild::Expr(expr)),
            SetItem::DocFunction { value_expr, .. } => f(OpChild::Expr(value_expr)),
            SetItem::AddLabel { .. } => {}
        }
    }
}

/// What the score of a vector predicate has to satisfy for its row to pass:
/// `score [* weight] <comparison> threshold`, each part meaning what it means
/// in any other expression.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreCondition {
    /// One of `<`, `<=`, `>` and `>=`.
    pub comparison: BinOp,
    /// The same for every row: a literal or a parameter.
    pub threshold: crate::plan::expr::Expr,
    /// What the score is multiplied by before it is compared: a value of the
    /// row, such as a `COMPUTED VECTOR_DECAY` property, or a fixed one.
    pub weight: Option<crate::plan::expr::Expr>,
}

impl ScoreCondition {
    /// The threshold as far as it is known before the parameters are: what
    /// estimates of selectivity go by, and never what a row is held to.
    pub(crate) fn estimated_threshold(&self) -> f64 {
        use crate::plan::expr::Expr;
        match &self.threshold {
            Expr::Literal(Value::Float(threshold)) => *threshold,
            Expr::Literal(Value::Int(threshold)) => *threshold as f64,
            _ => 0.5,
        }
    }

    /// Whether it keeps the scores on the low side of its threshold.
    pub(crate) fn keeps_below(&self) -> bool {
        matches!(self.comparison, BinOp::Lt | BinOp::Lte)
    }
}

/// As it follows the function in EXPLAIN: ` * n.weight >= 0.5`, ` * $w < -1`.
impl std::fmt::Display for ScoreCondition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if let Some(weight) = &self.weight {
            f.write_str(" * ")?;
            explain_operand(weight, f)?;
        }
        f.write_str(match self.comparison {
            BinOp::Lt => " < ",
            BinOp::Lte => " <= ",
            BinOp::Gt => " > ",
            _ => " >= ",
        })?;
        explain_operand(&self.threshold, f)
    }
}

/// An operand of a [`ScoreCondition`] as it was written.
fn explain_operand(
    operand: &crate::plan::expr::Expr,
    f: &mut std::fmt::Formatter<'_>,
) -> std::fmt::Result {
    use crate::plan::expr::{Expr, UnOp};
    match operand {
        Expr::Literal(Value::Float(number)) => write!(f, "{number}"),
        Expr::Literal(Value::Int(number)) => write!(f, "{number}"),
        Expr::Literal(other) => write!(f, "{other:?}"),
        Expr::Parameter(name) => write!(f, "${name}"),
        Expr::Unary { op, operand } => {
            f.write_str(match op {
                UnOp::Neg => "-",
                UnOp::Not => "NOT ",
            })?;
            explain_operand(operand, f)
        }
        Expr::Variable(name) => f.write_str(name),
        Expr::Property { base, key } => {
            explain_operand(base, f)?;
            write!(f, ".{key}")
        }
        other => write!(f, "{other:?}"),
    }
}

/// Strategy for edge vector queries: graph-first vs vector-first.
///
/// Selected by the planner based on estimated fan-out and vector selectivity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EdgeVectorStrategy {
    /// Traverse edges first, then brute-force vector distance.
    /// Optimal when fan-out is small (< 200 edges).
    GraphFirst,
    /// Search HNSW index first, then verify graph pattern.
    /// Optimal when fan-out is large (> 10K edges).
    VectorFirst,
}

impl std::fmt::Display for EdgeVectorStrategy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::GraphFirst => write!(f, "Graph-First (brute-force)"),
            Self::VectorFirst => write!(f, "Vector-First (HNSW)"),
        }
    }
}

/// Select edge vector strategy based on estimated fan-out and threshold.
///
/// Decision table:
/// - < 200 edges: Graph-first (brute-force cheaper than HNSW overhead)
/// - 200-10K + threshold > 0.01 (selectivity > 1%): Graph-first
/// - 200-10K + threshold <= 0.01 (selectivity < 1%): Vector-first
/// - > 10K edges: Vector-first (full scan too expensive)
pub fn select_edge_vector_strategy(
    estimated_fan_out: f64,
    vector_selectivity: f64,
) -> EdgeVectorStrategy {
    const BRUTE_FORCE_CEILING: f64 = 200.0;
    const HNSW_FLOOR: f64 = 10_000.0;
    const SELECTIVITY_THRESHOLD: f64 = 0.01;

    if estimated_fan_out < BRUTE_FORCE_CEILING {
        EdgeVectorStrategy::GraphFirst
    } else if estimated_fan_out > HNSW_FLOOR {
        EdgeVectorStrategy::VectorFirst
    } else if vector_selectivity > SELECTIVITY_THRESHOLD {
        EdgeVectorStrategy::GraphFirst
    } else {
        EdgeVectorStrategy::VectorFirst
    }
}

/// A projected column.
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectItem {
    pub expr: crate::plan::expr::Expr,
    pub alias: Option<String>,
    /// Where the value takes what it holds from, for a value whose nodes and
    /// relationships a later stage could not tell from the plan alone.
    pub kinds: Option<Box<crate::plan::origin::Told>>,
    /// The column of the input rows that has the value already, computed by
    /// the aggregation below as a group key; the expression is then not
    /// evaluated again. Or the variable a `*` passes on, of which the answer
    /// has what a row has: no column where the row does not bind it. `None`
    /// for any other item.
    pub slot: Option<String>,
}

/// A key rows are grouped by.
#[derive(Debug, Clone, PartialEq)]
pub struct GroupKey {
    pub expr: crate::plan::expr::Expr,
    /// The column its value goes to, one no other key or aggregate of the
    /// aggregation has. `None` for a variable or a property of one, which
    /// keeps the column it is read from.
    pub column: Option<String>,
}

/// An aggregate computation.
#[derive(Debug, Clone, PartialEq)]
pub struct AggregateItem {
    /// Function name (count, sum, avg, min, max, collect, etc.).
    pub function: String,
    /// Argument expression (or Star for count(*)).
    pub arg: crate::plan::expr::Expr,
    /// DISTINCT modifier.
    pub distinct: bool,
    /// Output alias.
    pub alias: Option<String>,
    /// The percentile of percentileCont / percentileDisc: a numeric literal
    /// (`0.9`) or a query parameter (`$p`), which the run replaces with its
    /// value. A number outside [0.0, 1.0] is taken as the nearest end, any
    /// other value is refused. `None` when absent: the median, 0.5.
    pub percentile_expr: Option<crate::plan::expr::Expr>,
}

/// One column a `CALL ... YIELD` binds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct YieldColumn {
    /// The procedure's output column.
    pub column: String,
    /// The variable it binds: the alias, else the column name.
    pub variable: String,
    /// Whether a later expression asks for a part of what it binds.
    pub asked: bool,
    /// Whether a later clause changes that.
    pub changed: bool,
    /// Whether the rows have to tell a node it binds from a number: only the
    /// signature, found when the call runs, says which it is.
    pub told: bool,
}

/// Query cost estimation result.
///
/// Used by EXPLAIN to show estimated resource usage before execution.
/// Cost model: `traversal_depth × avg_fan_out × shards_touched`.
#[derive(Debug, Clone, PartialEq)]
pub struct CostEstimate {
    /// Abstract cost units (higher = more expensive).
    pub cost: f64,
    /// Estimated number of result rows.
    pub estimated_rows: f64,
    /// Estimated execution time in milliseconds.
    pub estimated_time_ms: f64,
    /// Optimization hints (e.g., "reduce traversal depth to *1..3").
    pub hints: Vec<String>,
}

/// Default assumptions for cost estimation when no statistics are available.
struct CostDefaults {
    /// Average number of nodes per label scan.
    node_count: f64,
    /// Average fan-out per edge traversal hop.
    avg_fan_out: f64,
    /// Default WHERE selectivity (fraction of rows passing filter).
    filter_selectivity: f64,
    /// Number of shards (1 for CE single-node/RF=3).
    shards: f64,
    /// Cost per millisecond of processing one row.
    ms_per_row: f64,
    /// Number of distinct labels (for NodeScan selectivity).
    label_count: f64,
}

impl Default for CostDefaults {
    fn default() -> Self {
        Self {
            node_count: 1000.0,
            avg_fan_out: 50.0,
            filter_selectivity: 0.33,
            shards: 1.0,
            ms_per_row: 0.001,
            label_count: 5.0,
        }
    }
}

/// Estimate the cost of executing a logical plan using hardcoded defaults.
///
/// For more accurate estimates with real storage data, use
/// [`estimate_cost_with_stats`].
pub fn estimate_cost(plan: &LogicalPlan) -> CostEstimate {
    estimate_cost_with_stats(plan, None)
}

/// Estimate the cost of executing a logical plan, using real storage
/// statistics when available. Falls back to hardcoded defaults for
/// any statistic not provided.
pub fn estimate_cost_with_stats(
    plan: &LogicalPlan,
    stats: Option<&dyn StorageStats>,
) -> CostEstimate {
    let defaults = match stats {
        Some(s) => {
            let total = s.total_node_count();
            let fan_out = s.avg_fan_out();
            let labels = s.label_count();
            CostDefaults {
                node_count: if total > 0 { total as f64 } else { 1000.0 },
                avg_fan_out: if fan_out > 0.0 { fan_out } else { 50.0 },
                filter_selectivity: 0.33,
                shards: 1.0,
                ms_per_row: 0.001,
                label_count: if labels > 0 { labels as f64 } else { 5.0 },
            }
        }
        None => CostDefaults::default(),
    };
    let mut hints = Vec::new();
    let (cost, rows) = estimate_op_cost(&plan.root, &defaults, stats, &mut hints);
    let time_ms = rows * defaults.ms_per_row;

    CostEstimate {
        cost,
        estimated_rows: rows,
        estimated_time_ms: time_ms,
        hints,
    }
}

/// Check if an expression tree contains a vector function call.
/// Used to apply vector_dims_factor to Filter cost.
fn expr_contains_vector_fn(expr: &crate::plan::expr::Expr) -> bool {
    use crate::plan::expr::Expr as PExpr;
    match expr {
        PExpr::Call { name, .. } => matches!(
            name.as_str(),
            "vector_distance" | "vector_similarity" | "vector_dot" | "vector_manhattan"
        ),
        PExpr::Binary { left, right, .. } => {
            expr_contains_vector_fn(left) || expr_contains_vector_fn(right)
        }
        PExpr::Unary { operand, .. } => expr_contains_vector_fn(operand),
        _ => false,
    }
}

/// The rows a scan of the nodes carrying `labels` yields, `filtered` by
/// property values or not.
fn scanned_rows(
    labels: &[String],
    filtered: bool,
    defaults: &CostDefaults,
    stats: Option<&dyn StorageStats>,
) -> f64 {
    let base = if labels.is_empty() {
        defaults.node_count
    } else {
        // Use per-label count from stats when available
        labels
            .iter()
            .find_map(|l| stats.and_then(|s| s.node_count_for_label(l)))
            .map_or(defaults.node_count / defaults.label_count, |n| n as f64)
    };
    if filtered {
        // Property filter on scan is very selective (usually unique-ish)
        (base * 0.1).max(1.0)
    } else {
        base
    }
}

/// The average depth of the paths of a variable-length traversal within
/// `bounds`, and how many there are from one source node, with a hint when
/// they may be too many.
fn variable_length_paths(bounds: LengthBound, fan_out: f64, hints: &mut Vec<String>) -> (f64, f64) {
    let min_h = bounds.min.unwrap_or(1) as f64;
    let max_h = bounds.max.unwrap_or(10).min(10) as f64;
    let avg_depth = (min_h + max_h) / 2.0;
    // Sum of fan_out^d for d in min..=max
    let mut total = 0.0;
    for d in (min_h as u64)..=(max_h as u64) {
        total += fan_out.powi(d as i32);
    }
    if max_h >= 5.0 {
        hints.push(format!(
            "variable-length path *{}..{} may be expensive \
             (est. {} paths). Consider reducing depth to *{}..3",
            min_h as u64, max_h as u64, total as u64, min_h as u64,
        ));
    }
    (avg_depth, total)
}

/// The comparisons sorting `rows` rows takes: N log N.
fn sort_cost(rows: f64) -> f64 {
    if rows > 1.0 { rows * rows.log2() } else { 0.0 }
}

/// The row count a LIMIT or SKIP names, when the plan holds it as a literal.
fn literal_count(count: &crate::plan::expr::Expr) -> Option<f64> {
    match count {
        crate::plan::expr::Expr::Literal(Value::Int(n)) => Some(*n as f64),
        _ => None,
    }
}

/// What TRANSFER EDGES, when a statement has it, adds to the cost of a row:
/// every edge type is scanned.
fn transfer_cost(transfers: bool) -> f64 {
    if transfers { 5.0 } else { 0.0 }
}

/// The rows a combination of two inputs gives, each input with the rows it
/// has. Every pair of them, with a hint when that is over 10000 rows; inputs
/// that share a variable meet where it is the same, about once for each row
/// of the larger one.
fn combined_rows(
    (left, left_rows): (&LogicalOp, f64),
    (right, right_rows): (&LogicalOp, f64),
    hints: &mut Vec<String>,
) -> f64 {
    if !super::builder::shared_variables(left, right).is_empty() {
        return left_rows.max(right_rows);
    }
    let rows = left_rows * right_rows;
    if rows > 10000.0 {
        hints.push(format!(
            "CartesianProduct produces ~{} rows. Consider adding a join predicate",
            rows as u64,
        ));
    }
    rows
}

/// Recursive cost estimation for a single operator.
/// Returns (cost_units, estimated_output_rows).
fn estimate_op_cost(
    op: &LogicalOp,
    defaults: &CostDefaults,
    stats: Option<&dyn StorageStats>,
    hints: &mut Vec<String>,
) -> (f64, f64) {
    match op {
        // Extension ops are EE-handled and never appear in a CE plan; give the
        // planner a trivial, neutral cost estimate.
        LogicalOp::Extension { .. } => (1.0, 1.0),
        LogicalOp::NodeScan {
            labels,
            property_filters,
            ..
        } => {
            let rows = scanned_rows(labels, !property_filters.is_empty(), defaults, stats);
            (rows, rows)
        }

        // IndexScan is a point-lookup: O(log N) cost, ~1 result row on average.
        LogicalOp::IndexScan { .. } => (1.0, 1.0),

        // One counter read, one row.
        LogicalOp::NodeCountFromCounter { .. } => (1.0, 1.0),

        // HnswScan: O(ef * log N) graph walk + k point reads. Cheapest
        // source op when applicable — costed as k so the planner always
        // prefers it over a full NodeScan of the same label.
        LogicalOp::HnswScan { k, .. } => (*k as f64, *k as f64),

        // TextIndexScan: the index's posting lists plus one point read per
        // match. Rows as the TextFilter it replaces estimates them (about a
        // tenth of the label), cost those reads alone, no label scan.
        LogicalOp::TextIndexScan { label, .. } => {
            let label_rows = stats
                .and_then(|s| s.node_count_for_label(label))
                .map_or(defaults.node_count / defaults.label_count, |n| n as f64);
            let rows = (label_rows * 0.1).max(1.0);
            (rows, rows)
        }

        LogicalOp::Traverse {
            input,
            length,
            edge_types,
            ..
        } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);

            // Use per-edge-type fan-out from stats when available
            let fan_out = edge_types
                .iter()
                .filter_map(|et| stats.and_then(|s| s.avg_fan_out_for_type(et)))
                .next()
                .unwrap_or(defaults.avg_fan_out);

            let (depth, fan_out_total) = match length {
                Some(bounds) => variable_length_paths(*bounds, fan_out, hints),
                // Single hop
                None => (1.0, fan_out),
            };

            let rows = input_rows * fan_out_total;
            let cost = input_cost + rows * depth * defaults.shards;
            (cost, rows)
        }

        LogicalOp::Filter { input, predicate } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            let rows = input_rows * defaults.filter_selectivity;
            // Vector functions (distance, similarity) are ~100x more expensive
            // than scalar comparisons due to per-dimension computation.
            let per_row_cost = if expr_contains_vector_fn(predicate) {
                1.0 // vector distance: ~1 cost unit per row (dims factor)
            } else {
                0.01 // scalar comparison: cheap
            };
            (input_cost + input_rows * per_row_cost, rows)
        }

        LogicalOp::Aggregate {
            input, group_by, ..
        } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            // Aggregate reduces rows to number of groups
            let groups = if group_by.is_empty() {
                1.0
            } else {
                // Assume ~10% unique keys
                (input_rows * 0.1).max(1.0)
            };
            (input_cost + input_rows * 0.02, groups) // aggregation cost per row
        }

        LogicalOp::Project { input, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            (input_cost + input_rows * 0.001, input_rows) // projection is very cheap
        }

        LogicalOp::Sort { input, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            (input_cost + sort_cost(input_rows) * 0.01, input_rows)
        }

        LogicalOp::Limit { input, count } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            let limit_val = literal_count(count).unwrap_or(input_rows);
            (input_cost, input_rows.min(limit_val))
        }

        LogicalOp::Skip { input, count } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            let skip_val = literal_count(count).unwrap_or(0.0);
            (input_cost, (input_rows - skip_val).max(0.0))
        }

        LogicalOp::CartesianProduct { left, right } => {
            let (left_cost, left_rows) = estimate_op_cost(left, defaults, stats, hints);
            let (right_cost, right_rows) = estimate_op_cost(right, defaults, stats, hints);
            let rows = combined_rows((left, left_rows), (right, right_rows), hints);
            (left_cost + right_cost + rows * 0.01, rows)
        }

        LogicalOp::LeftOuterJoin { left, right } => {
            let (left_cost, left_rows) = estimate_op_cost(left, defaults, stats, hints);
            let (right_cost, right_rows) = estimate_op_cost(right, defaults, stats, hints);
            // OPTIONAL MATCH: at least left_rows (NULLs for unmatched)
            let rows = if super::builder::shared_variables(left, right).is_empty() {
                left_rows.max(left_rows * right_rows * 0.1)
            } else {
                left_rows.max(right_rows)
            };
            (left_cost + right_cost + rows * 0.01, rows)
        }

        LogicalOp::Union { inputs, .. } => {
            // Cost and row count are the sum across branches; the dedup pass for
            // plain UNION adds a near-linear scan over the combined rows.
            let mut total_cost = 0.0;
            let mut total_rows = 0.0;
            for input in inputs {
                let (c, r) = estimate_op_cost(input, defaults, stats, hints);
                total_cost += c;
                total_rows += r;
            }
            (total_cost + total_rows * 0.01, total_rows)
        }

        LogicalOp::Foreach {
            input, list, body, ..
        } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            let (body_cost, _) = estimate_op_cost(body, defaults, stats, hints);
            // Body runs once per input row times the list length. The list size
            // is unknown statically; assume a small constant fan-out.
            let list_factor = match list {
                crate::plan::expr::Expr::Literal(Value::Array(items)) => items.len() as f64,
                _ => 4.0,
            };
            // FOREACH is pass-through: row count downstream equals input rows.
            (
                input_cost + input_rows * list_factor * body_cost,
                input_rows,
            )
        }

        LogicalOp::CallSubquery {
            input,
            body,
            optional,
            ..
        } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            let (body_cost, body_rows) = estimate_op_cost(body, defaults, stats, hints);
            // Body runs once per outer row; output joins outer rows with
            // subquery rows (at least input rows when OPTIONAL).
            let joined = if *optional {
                (input_rows * body_rows).max(input_rows)
            } else {
                input_rows * body_rows
            };
            (input_cost + input_rows * body_cost, joined)
        }

        LogicalOp::VectorFilter {
            input, condition, ..
        } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            let selectivity = condition.estimated_threshold().clamp(0.01, 1.0);
            let rows = input_rows * selectivity;
            (input_cost + input_rows * 1.0, rows)
        }

        LogicalOp::VectorTopK { input, k, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            // With HNSW index: O(log N * ef_search). Without: O(N log K) (partial sort).
            // Assume HNSW is available (optimistic cost estimate) — typical case after
            // the planner has already selected this operator as applicable.
            let k_f = (*k as f64).max(1.0);
            // ef_search ≈ 200 in current config, amortized log N lookup.
            let hnsw_cost = (input_rows.max(1.0).ln() * 200.0).max(1.0);
            let rows = k_f.min(input_rows);
            (input_cost + hnsw_cost, rows)
        }

        LogicalOp::MaxSimTopK { input, k, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            // Brute-force pass: every input row scored, bounded heap of K.
            // Per-row cost: dim_q * dim_d dot products, but the planner only
            // sees row counts. Use a constant factor representative of the
            // MaxSim kernel (~100x a single dot vs vector_distance).
            let k_f = (*k as f64).max(1.0);
            let per_row_cost = 100.0;
            let rows = k_f.min(input_rows);
            (input_cost + input_rows * per_row_cost, rows)
        }

        LogicalOp::TextFilter { input, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            // Text search: tantivy index lookup is fast (inverted index), but
            // selectivity varies. Assume ~10% match rate for typical queries.
            let rows = input_rows * 0.1;
            (input_cost + input_rows * 0.5, rows) // cheaper than vector, more than scalar
        }

        // The same search; every row passes.
        LogicalOp::TextPredicate { input, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            (input_cost + input_rows * 0.5, input_rows)
        }

        LogicalOp::EncryptedFilter { input, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            // SSE encrypted search: hash lookup is very cheap (single key prefix scan).
            // Selectivity is very low — equality match on encrypted field.
            let rows = input_rows * 0.01;
            (input_cost + input_rows * 0.1, rows)
        }

        LogicalOp::Unwind { input, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            // Assume average list length of 5
            let rows = input_rows * 5.0;
            (input_cost + rows * 0.001, rows)
        }

        LogicalOp::ShortestPath {
            input, max_depth, ..
        } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            // BFS cost: O(V + E) bounded by depth
            let bfs_cost = defaults.avg_fan_out.powi((*max_depth).min(5) as i32);
            (input_cost + input_rows * bfs_cost * 0.01, input_rows)
        }

        // Write operations: cost is mainly I/O
        LogicalOp::CreateNode { input, .. } => {
            let (input_cost, input_rows) = match input {
                Some(inp) => estimate_op_cost(inp, defaults, stats, hints),
                None => (1.0, 1.0),
            };
            (input_cost + input_rows * 1.0, input_rows) // write is expensive
        }
        LogicalOp::CreateEdge { input, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            (input_cost + input_rows * 2.0, input_rows) // 2 posting list writes
        }
        LogicalOp::Update { input, items, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            (input_cost + input_rows * items.len() as f64, input_rows)
        }
        LogicalOp::Delete { input, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            (input_cost + input_rows * 2.0, input_rows)
        }
        LogicalOp::DetachDocument {
            input, transfer, ..
        } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            // Per row: read node, create node, create edge, remove property =
            // ~4 storage ops.
            let per_row = 4.0 + transfer_cost(transfer.is_some());
            (input_cost + input_rows * per_row, input_rows)
        }
        LogicalOp::AttachDocument {
            input, transfer, ..
        } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            // Per row: read node, write delta, delete edge, delete node + cascade = ~5.
            let per_row = 5.0 + transfer_cost(transfer.is_some());
            (input_cost + input_rows * per_row, input_rows)
        }

        LogicalOp::Merge { pattern, .. } | LogicalOp::Upsert { pattern, .. } => {
            let (pat_cost, pat_rows) = estimate_op_cost(pattern, defaults, stats, hints);
            (pat_cost + pat_rows * 2.0, pat_rows.max(1.0))
        }

        LogicalOp::RemoveOp { input, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            (input_cost + input_rows * 1.0, input_rows)
        }

        LogicalOp::EdgeVectorSearch {
            input,
            strategy,
            condition,
            ..
        } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            let selectivity = condition.estimated_threshold().clamp(0.01, 1.0);
            let cost_multiplier = match strategy {
                EdgeVectorStrategy::GraphFirst => 1.0,
                EdgeVectorStrategy::VectorFirst => 0.3, // HNSW is sub-linear
            };
            (
                input_cost + input_rows * cost_multiplier,
                input_rows * selectivity,
            )
        }

        LogicalOp::RankFuse {
            input,
            methods,
            shard_overfetch_cap,
            ..
        } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            // RankFuse materializes input; per-method scoring cost is O(N) for
            // vector similarity and O(log N) + O(matched) for text BM25 lookup.
            // Treat each method as roughly 1 cost unit per input row (similar to
            // VectorFilter). Ranks assignment is O(N log N) sort per method.
            let methods_n = methods.len() as f64;
            let score_cost = input_rows * methods_n;
            let ranks_cost = sort_cost(input_rows) * methods_n;
            let output_rows = match shard_overfetch_cap {
                Some(cap) => input_rows.min(*cap as f64),
                None => input_rows,
            };
            (input_cost + score_cost + ranks_cost * 0.01, output_rows)
        }

        LogicalOp::DocScore { input, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            // Per input row: one adjacency read + one chunk-node read per HAS_CHUNK
            // child + one cosine computation per chunk. Estimate avg_fan_out chunks
            // per document, each costing roughly one vector-score unit.
            let per_row_cost = defaults.avg_fan_out;
            (input_cost + input_rows * per_row_cost, input_rows)
        }

        // One call per input row, each yielding a handful of rows.
        LogicalOp::ProcedureCall { input, .. } => {
            let (input_cost, input_rows) = estimate_op_cost(input, defaults, stats, hints);
            (input_cost + input_rows, input_rows * 10.0)
        }
        LogicalOp::AlterLabel { .. }
        | LogicalOp::AlterLabelHistory { .. }
        | LogicalOp::AlterNodeTypeImplies { .. }
        | LogicalOp::CreateTextIndex { .. }
        | LogicalOp::DropTextIndex { .. }
        | LogicalOp::CreateEncryptedIndex { .. }
        | LogicalOp::DropEncryptedIndex { .. }
        | LogicalOp::CreateIndex { .. }
        | LogicalOp::DropIndex { .. }
        | LogicalOp::CreateConstraint { .. }
        | LogicalOp::DropConstraint { .. }
        | LogicalOp::AlterIndexMaintenance { .. }
        | LogicalOp::Reindex { .. }
        | LogicalOp::SetNamespaceIndexDefault { .. }
        | LogicalOp::CreateNamespace { .. }
        | LogicalOp::DropNamespace { .. }
        | LogicalOp::SetNamespaceStorage { .. }
        | LogicalOp::ShowNamespaces
        | LogicalOp::Access(_)
        | LogicalOp::CreateVectorIndex { .. }
        | LogicalOp::DropVectorIndex { .. }
        | LogicalOp::CreateEdgeType { .. }
        | LogicalOp::CreateNodeType { .. }
        | LogicalOp::CreateTable { .. }
        | LogicalOp::DropTable { .. }
        | LogicalOp::CreateTrigger { .. }
        | LogicalOp::DropTrigger { .. }
        | LogicalOp::ShowTriggers
        | LogicalOp::ShowSessions
        | LogicalOp::ShowTransactions
        | LogicalOp::ShowChangeStreams
        | LogicalOp::AlterTrigger { .. } => (1.0, 1.0),
        LogicalOp::MergeNodes { input, .. } => {
            // Cost ≈ input cost + per-row (property merge + edge transfer over avg_fan_out).
            // Edge transfer dominates: ~2 × avg_fan_out posting-list ops per merge.
            let (in_cost, in_rows) = estimate_op_cost(input, defaults, stats, hints);
            let per_row = 2.0 * defaults.avg_fan_out;
            (in_cost + in_rows * per_row, in_rows)
        }
        LogicalOp::CloneNode {
            input, with_edges, ..
        } => {
            // Cost ≈ input cost + per-row (one node create, plus ~avg_fan_out
            // edge clones when WITH EDGES).
            let (in_cost, in_rows) = estimate_op_cost(input, defaults, stats, hints);
            let per_row = 1.0
                + if *with_edges {
                    defaults.avg_fan_out
                } else {
                    0.0
                };
            (in_cost + in_rows * per_row, in_rows)
        }
        LogicalOp::RedirectEdges { input, .. } => {
            // Cost ≈ input cost + per-row (~2 × avg_fan_out posting-list ops to
            // re-point both endpoints of each moved edge).
            let (in_cost, in_rows) = estimate_op_cost(input, defaults, stats, hints);
            let per_row = 2.0 * defaults.avg_fan_out;
            (in_cost + in_rows * per_row, in_rows)
        }
        LogicalOp::RetypeNode { input, .. } => {
            // One node rewrite per row, with the index entries of the labels
            // it gains and loses.
            let (in_cost, in_rows) = estimate_op_cost(input, defaults, stats, hints);
            (in_cost + in_rows, in_rows)
        }
        LogicalOp::Empty => (0.0, 1.0),
    }
}

impl LogicalPlan {
    /// Format the plan as EXPLAIN text output with cost estimates.
    pub fn explain(&self) -> String {
        self.explain_with_stats(None)
    }

    /// The stable EXPLAIN `push_down` JSON block for this plan's graph→vector
    /// push-down decision, or `None` when no `VectorFilter` carries one (no
    /// `TRAVERSE`→`VECTOR_FILTER` shape, or the pass did not run). The schema
    /// is a public contract (see [`crate::planner::push_down`]). The block is
    /// the SW Query Advisor's machine-readable view of the strategy choice.
    #[must_use]
    pub fn explain_push_down_json(&self) -> Option<String> {
        crate::planner::builder::first_push_down_decision(&self.root)
            .map(super::push_down::PushDownDecision::to_explain_json)
    }

    /// Format the plan as EXPLAIN text output using real storage statistics.
    pub fn explain_with_stats(&self, stats: Option<&dyn StorageStats>) -> String {
        let mut output = String::new();
        let cost = estimate_cost_with_stats(self, stats);
        output.push_str(&format!(
            "Cost: {:.0} | Estimated rows: {:.0} | Est. time: {:.1}ms\n",
            cost.cost, cost.estimated_rows, cost.estimated_time_ms,
        ));
        for hint in &cost.hints {
            output.push_str(&format!("Hint: {hint}\n"));
        }
        // Show vector consistency mode when the plan has vector operations
        if op_contains_vector_filter(&self.root) {
            output.push_str(&format!(
                "Vector consistency: {}\n",
                self.vector_consistency.as_str()
            ));
        }
        output.push('\n');
        let operators = output.len();
        explain_op(&self.root, 0, &mut output);
        // A name the plan has otherwise than the statement writes it has a
        // backtick here. Names are respelled in the plan, never in the text: a
        // literal may read like one.
        if output[operators..].contains('`') {
            let mut written = self.root.clone();
            crate::plan::names::for_each_in_op(&mut written, &mut crate::plan::names::spell);
            output.truncate(operators);
            explain_op(&written, 0, &mut output);
        }
        output
    }

    /// EXPLAIN SUGGEST: format the plan + run all suggestion detectors.
    ///
    /// Returns the standard EXPLAIN output plus ranked optimization suggestions.
    pub fn explain_suggest(&self) -> crate::advisor::suggest::ExplainSuggestResult {
        self.explain_suggest_with_stats(None, None)
    }

    /// EXPLAIN SUGGEST with real storage statistics.
    ///
    /// When `registry` is provided, the MissingIndex detector skips properties
    /// that already have an index — preventing false positive suggestions.
    pub fn explain_suggest_with_stats(
        &self,
        stats: Option<&dyn StorageStats>,
        registry: Option<&crate::index::IndexRegistry>,
    ) -> crate::advisor::suggest::ExplainSuggestResult {
        let explain = self.explain_with_stats(stats);
        let suggestions = crate::advisor::detectors::detect_suggestions(self, registry);

        crate::advisor::suggest::ExplainSuggestResult {
            explain,
            suggestions,
        }
    }
}

/// Check if a logical operator tree contains any VectorFilter, EdgeVectorSearch, or VectorTopK.
fn op_contains_vector_filter(op: &LogicalOp) -> bool {
    match op {
        LogicalOp::VectorFilter { .. }
        | LogicalOp::EdgeVectorSearch { .. }
        | LogicalOp::VectorTopK { .. } => true,
        LogicalOp::Filter { input, .. }
        | LogicalOp::Project { input, .. }
        | LogicalOp::Aggregate { input, .. }
        | LogicalOp::Sort { input, .. }
        | LogicalOp::Limit { input, .. }
        | LogicalOp::Skip { input, .. }
        | LogicalOp::Traverse { input, .. }
        | LogicalOp::Unwind { input, .. }
        | LogicalOp::TextFilter { input, .. }
        | LogicalOp::TextPredicate { input, .. }
        | LogicalOp::EncryptedFilter { input, .. }
        | LogicalOp::ShortestPath { input, .. }
        | LogicalOp::RankFuse { input, .. }
        | LogicalOp::DocScore { input, .. }
        | LogicalOp::ProcedureCall { input, .. }
        | LogicalOp::MaxSimTopK { input, .. } => op_contains_vector_filter(input),
        LogicalOp::CartesianProduct { left, right } | LogicalOp::LeftOuterJoin { left, right } => {
            op_contains_vector_filter(left) || op_contains_vector_filter(right)
        }
        _ => false,
    }
}

/// `text` when the operator has the option it names, else nothing.
fn tag(on: bool, text: &'static str) -> &'static str {
    if on { text } else { "" }
}

/// `names` joined by `separator` after a colon, as a pattern writes labels
/// and edge types; nothing for no names.
fn after_colon(names: &[String], separator: &str) -> String {
    if names.is_empty() {
        return String::new();
    }
    format!(":{}", names.join(separator))
}

/// What a join of `left` and `right` is on, the variables both bind, and the
/// nodes the right side starts from because the left side binds them; `None`
/// when they share no variable.
fn joined_on(left: &LogicalOp, right: &LogicalOp) -> Option<String> {
    use super::builder::{bound_starts, shared_variables};
    let shared = shared_variables(left, right);
    if shared.is_empty() {
        return None;
    }
    let mut on = format!("(on: {})", shared.join(", "));
    for (i, start) in bound_starts(right, &shared).iter().enumerate() {
        on.push_str(if i == 0 { " starting from " } else { ", " });
        on.push_str(start.variable);
    }
    Some(on)
}

/// The arrow a pattern writes a direction with.
fn arrow(direction: Direction) -> &'static str {
    match direction {
        Direction::Outgoing => "->",
        Direction::Incoming => "<-",
        Direction::Both => "--",
    }
}

/// How a fusion of ranked lists is named, with its parameters.
fn fusion_tag(fusion: &FusionStrategy) -> String {
    match fusion {
        FusionStrategy::Rrf { k } => format!("rrf k={k}"),
        FusionStrategy::ConvexCombination { weights } => format!("cc weights={weights:?}"),
        FusionStrategy::Dbsf { weights } => format!("dbsf weights={weights:?}"),
    }
}

/// How MERGE NODES settles a property both nodes hold.
fn conflict_tag(conflict: &crate::plan::MergeNodesConflictStrategy) -> &'static str {
    use crate::plan::MergeNodesConflictStrategy as Conflict;
    match conflict {
        Conflict::KeepFirst => "KEEP_FIRST",
        Conflict::KeepLast => "KEEP_LAST",
        Conflict::Coalesce => "COALESCE",
        Conflict::SetExpressions(_) => "SET",
    }
}

/// How MERGE NODES settles an edge both nodes hold; nothing for keeping
/// both.
fn duplicate_tag(duplicate: &crate::plan::MergeNodesDuplicateStrategy) -> &'static str {
    use crate::plan::MergeNodesDuplicateStrategy as Duplicate;
    match duplicate {
        Duplicate::KeepBoth => "",
        Duplicate::MergeProperties => " DUP_MERGE",
        Duplicate::KeepTarget => " DUP_KEEP_TGT",
    }
}

/// What CREATE NODE TYPE says of a label besides its properties: that it is
/// auxiliary, or the labels it implies.
fn label_kind(auxiliary: bool, implies: &[String]) -> String {
    if auxiliary {
        " AUXILIARY".to_string()
    } else if implies.is_empty() {
        String::new()
    } else {
        format!(" IMPLIES ({})", implies.join(", "))
    }
}

/// Show the search arguments without expanding parameters.
fn explain_text_search(
    query: &crate::plan::expr::Expr,
    language: Option<&crate::plan::expr::Expr>,
) -> String {
    use crate::plan::expr::Expr;
    let argument = |arg: &Expr| match arg {
        Expr::Literal(Value::String(text)) => format!("\"{text}\""),
        Expr::Parameter(name) => format!("${name}"),
        other => format!("{other:?}"),
    };
    let language = language.map(|l| format!(", language: {}", argument(l)));
    format!(
        "text_match {}{}",
        argument(query),
        language.unwrap_or_default()
    )
}

/// Append `op` and its inputs to `output`, a line each, the inputs indented
/// beneath it.
fn explain_op(op: &LogicalOp, indent: usize, output: &mut String) {
    let prefix = "  ".repeat(indent);

    match op {
        LogicalOp::Extension { name, .. } => {
            output.push_str(&format!("{prefix}Extension({name})\n"));
        }
        LogicalOp::NodeScan {
            variable, labels, ..
        } => {
            output.push_str(&format!(
                "{prefix}NodeScan({variable}{})\n",
                after_colon(labels, ":")
            ));
        }
        LogicalOp::IndexScan {
            variable,
            label,
            index_name,
            property,
            ..
        } => {
            output.push_str(&format!(
                "{prefix}IndexScan({variable}:{label} ON {index_name}({property}))\n"
            ));
        }
        LogicalOp::NodeCountFromCounter { label, column, .. } => {
            output.push_str(&format!(
                "{prefix}NodeCountFromCounter(:{label} AS {column})\n"
            ));
        }
        LogicalOp::HnswScan {
            label,
            property,
            binding,
            k,
            function,
            index_name,
            distance_alias,
            vectors_only,
            ..
        } => {
            let alias_info = distance_alias
                .as_deref()
                .map(|a| format!(" AS {a}"))
                .unwrap_or_default();
            let only = tag(*vectors_only, ", vectors only");
            output.push_str(&format!(
                "{prefix}HnswScan({binding}:{label} ON {index_name}({property}), {function} k={k}{alias_info}{only})\n"
            ));
        }
        LogicalOp::TextIndexScan {
            label,
            property,
            binding,
            query,
            language,
            ..
        } => {
            let searched = explain_text_search(query, language.as_ref());
            output.push_str(&format!(
                "{prefix}TextIndexScan({binding}:{label}({property}), {searched})\n"
            ));
        }
        LogicalOp::Traverse {
            input,
            source,
            edge_types,
            direction,
            target_variable,
            length,
            temporal_filter,
            ..
        } => {
            let arrow = arrow(*direction);
            let types = after_colon(edge_types, "|");
            let len = length.map_or(String::new(), |lb| {
                format!(
                    "*{}..{}",
                    lb.min.map_or(String::new(), |n| n.to_string()),
                    lb.max.map_or(String::new(), |n| n.to_string())
                )
            });
            output.push_str(&format!(
                "{prefix}Traverse({source} {arrow}[{types}{len}]{arrow} {target_variable})\n"
            ));
            if let Some(tf) = temporal_filter {
                let upper = tf.upper_ms.map_or("∞".to_string(), |t| t.to_string());
                let lower = tf.lower_ms.map_or("-∞".to_string(), |t| t.to_string());
                let nested = "  ".repeat(indent + 1);
                output.push_str(&format!(
                    "{nested}temporal_filter(r={}, valid_from<={}, valid_to>{})\n",
                    tf.edge_variable, upper, lower
                ));
            }
            explain_op(input, indent + 1, output);
        }
        LogicalOp::Filter { input, predicate } => {
            output.push_str(&format!("{prefix}Filter({predicate:?})\n"));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::Project {
            input,
            items,
            distinct,
            ..
        } => {
            let dist = tag(*distinct, " DISTINCT");
            let cols: Vec<String> = items
                .iter()
                .map(|i| {
                    i.alias
                        .as_ref()
                        .map_or_else(|| format!("{:?}", i.expr), Clone::clone)
                })
                .collect();
            output.push_str(&format!("{prefix}Project{dist}({})\n", cols.join(", ")));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::Aggregate {
            input,
            group_by,
            aggregates,
            ..
        } => {
            let gb: Vec<String> = group_by
                .iter()
                .map(|key| format!("{:?}", key.expr))
                .collect();
            let aggs: Vec<String> = aggregates
                .iter()
                .map(|a| {
                    a.alias
                        .as_ref()
                        .map_or_else(|| a.function.clone(), Clone::clone)
                })
                .collect();
            output.push_str(&format!(
                "{prefix}Aggregate(group_by=[{}], aggs=[{}])\n",
                gb.join(", "),
                aggs.join(", ")
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::Sort { input, items } => {
            let cols: Vec<String> = items
                .iter()
                .map(|s| {
                    let dir = if s.ascending { "ASC" } else { "DESC" };
                    format!("{:?} {dir}", s.expr)
                })
                .collect();
            output.push_str(&format!("{prefix}Sort({})\n", cols.join(", ")));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::Limit { input, count } => {
            output.push_str(&format!("{prefix}Limit({count:?})\n"));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::Skip { input, count } => {
            output.push_str(&format!("{prefix}Skip({count:?})\n"));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::CartesianProduct { left, right } => {
            let line = match joined_on(left, right) {
                Some(on) => format!("Join{on}"),
                None => "CartesianProduct".to_string(),
            };
            output.push_str(&format!("{prefix}{line}\n"));
            explain_op(left, indent + 1, output);
            explain_op(right, indent + 1, output);
        }
        LogicalOp::Union { inputs, all } => {
            output.push_str(&format!("{prefix}Union{}\n", tag(*all, "All")));
            for input in inputs {
                explain_op(input, indent + 1, output);
            }
        }
        LogicalOp::Foreach {
            input,
            variable,
            body,
            ..
        } => {
            output.push_str(&format!("{prefix}Foreach({variable})\n"));
            explain_op(input, indent + 1, output);
            explain_op(body, indent + 1, output);
        }
        LogicalOp::CallSubquery {
            input,
            body,
            optional,
            ..
        } => {
            let optional = tag(*optional, "Optional");
            output.push_str(&format!("{prefix}{optional}CallSubquery\n"));
            explain_op(input, indent + 1, output);
            explain_op(body, indent + 1, output);
        }
        LogicalOp::CreateNode {
            input,
            variable,
            labels,
            ..
        } => {
            let var = variable.as_deref().unwrap_or("_");
            output.push_str(&format!("{prefix}CreateNode({var}:{})\n", labels.join(":")));
            if let Some(inp) = input {
                explain_op(inp, indent + 1, output);
            }
        }
        LogicalOp::CreateEdge {
            input,
            source,
            target,
            edge_type,
            ..
        } => {
            output.push_str(&format!(
                "{prefix}CreateEdge({source})-[:{edge_type}]->({target})\n"
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::Update {
            input,
            items,
            violation_mode: _,
            nodes: _,
        } => {
            output.push_str(&format!("{prefix}Update({} items)\n", items.len()));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::RemoveOp { input, items, .. } => {
            output.push_str(&format!("{prefix}Remove({} items)\n", items.len()));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::Delete {
            input,
            variables,
            detach,
            nodes: _,
        } => {
            let d = tag(*detach, "DETACH ");
            output.push_str(&format!("{prefix}{d}Delete({})\n", variables.join(", ")));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::AttachDocument {
            input,
            source_variable,
            target_variable,
            edge_type,
            target_property_path,
            transfer,
            on_conflict_replace,
            on_remaining_fail,
            ..
        } => {
            let path = target_property_path.join(".");
            let moved = tag(transfer.is_some(), " TRANSFER");
            let replace = tag(*on_conflict_replace, " REPLACE");
            let remaining = tag(*on_remaining_fail, " REMAINING-FAIL");
            output.push_str(&format!(
                "{prefix}AttachDocument(({source_variable})-[:{edge_type}]->({target_variable}) INTO {target_variable}.{path}{moved}{replace}{remaining})\n",
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::DetachDocument {
            input,
            source_variable,
            property_path,
            target_variable,
            target_labels,
            edge_type,
            transfer,
            ..
        } => {
            let labels = after_colon(target_labels, ":");
            let path = property_path.join(".");
            let transfer_str = tag(transfer.is_some(), " TRANSFER");
            output.push_str(&format!(
                "{prefix}DetachDocument({source_variable}.{path} AS ({target_variable}{labels})-[:{edge_type}]->{source_variable}{transfer_str})\n",
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::Merge {
            pattern,
            on_match,
            on_create,
            multi,
            nodes: _,
        } => {
            output.push_str(&format!(
                "{prefix}Merge{}(on_match={}, on_create={})\n",
                tag(*multi, "Many"),
                on_match.len(),
                on_create.len()
            ));
            explain_op(pattern, indent + 1, output);
        }
        LogicalOp::Upsert {
            pattern,
            on_match,
            on_create,
            nodes: _,
        } => {
            output.push_str(&format!("{prefix}Upsert(on_match={})\n", on_match.len()));
            explain_op(pattern, indent + 1, output);
            if !matches!(**on_create, LogicalOp::Empty) {
                explain_op(on_create, indent + 1, output);
            }
        }
        LogicalOp::VectorFilter {
            input,
            function,
            condition,
            push_down,
            ..
        } => {
            // Surface the push-down strategy on the operator line when the
            // planner attached a decision (graph→vector push-down).
            let strategy_info = push_down
                .as_ref()
                .map(|d| format!(", strategy={}", d.strategy.as_wire_str()))
                .unwrap_or_default();
            output.push_str(&format!(
                "{prefix}VectorFilter({function}{condition}{strategy_info})\n"
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::EdgeVectorSearch {
            input,
            edge_type,
            function,
            condition,
            strategy,
            ..
        } => {
            output.push_str(&format!(
                "{prefix}EdgeVectorSearch(:{edge_type}, {function}{condition}, strategy: {strategy})\n"
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::VectorTopK {
            input,
            function,
            k,
            distance_alias,
            hnsw_index,
            ..
        } => {
            let alias_info = distance_alias
                .as_ref()
                .map(|a| format!(" AS {a}"))
                .unwrap_or_default();
            let strategy = hnsw_index.as_ref().map_or_else(
                || "BruteForce".to_string(),
                |idx| format!("HnswScan({idx})"),
            );
            output.push_str(&format!(
                "{prefix}VectorTopK({function} k={k}{alias_info}, strategy: {strategy})\n"
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::MaxSimTopK {
            input,
            k,
            score_alias,
            ..
        } => {
            let alias_info = score_alias
                .as_ref()
                .map(|a| format!(" AS {a}"))
                .unwrap_or_default();
            output.push_str(&format!(
                "{prefix}MaxSimTopK(maxsim_score k={k}{alias_info}, strategy: BruteForce)\n"
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::TextFilter {
            input,
            query,
            language,
            ..
        } => {
            let searched = explain_text_search(query, language.as_ref());
            output.push_str(&format!("{prefix}TextFilter({searched})\n"));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::TextPredicate {
            input,
            query,
            language,
            ..
        } => {
            let searched = explain_text_search(query, language.as_ref());
            output.push_str(&format!("{prefix}TextPredicate({searched})\n"));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::EncryptedFilter { input, .. } => {
            output.push_str(&format!("{prefix}EncryptedFilter(encrypted_match)\n"));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::Unwind {
            input,
            expr,
            variable,
            ..
        } => {
            output.push_str(&format!("{prefix}Unwind({expr:?} AS {variable})\n"));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::LeftOuterJoin { left, right } => {
            let on = joined_on(left, right).unwrap_or_default();
            output.push_str(&format!("{prefix}LeftOuterJoin{on}\n"));
            explain_op(left, indent + 1, output);
            explain_op(right, indent + 1, output);
        }
        LogicalOp::ShortestPath {
            input,
            source,
            target,
            edge_types,
            max_depth,
            path_variable,
            ..
        } => {
            let types = after_colon(edge_types, "|");
            output.push_str(&format!(
                "{prefix}ShortestPath({path_variable} = ({source})-[{types}*..{max_depth}]->({target}))\n"
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::ProcedureCall {
            input,
            procedure,
            args,
            ..
        } => {
            output.push_str(&format!(
                "{prefix}ProcedureCall ({procedure}, {} args)\n",
                args.len()
            ));
            if !matches!(**input, LogicalOp::Empty) {
                explain_op(input, indent + 1, output);
            }
        }
        LogicalOp::RankFuse {
            input,
            methods,
            query_vector,
            query_text,
            shard_overfetch_cap,
            fusion,
        } => {
            let method_strs: Vec<String> = methods.iter().map(|m| format!("{m:?}")).collect();
            let query = match (query_vector, query_text) {
                (Some(_), Some(_)) => "vector, text",
                (Some(_), None) => "vector",
                (None, Some(_)) => "text",
                (None, None) => "",
            };
            let cap_str = shard_overfetch_cap
                .map(|cap| format!(", cap={cap}"))
                .unwrap_or_default();
            let fusion_str = fusion_tag(fusion);
            output.push_str(&format!(
                "{prefix}RankFuse(methods=[{}], query={{{query}}}, {fusion_str}{cap_str})\n",
                method_strs.join(", "),
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::DocScore {
            input,
            doc_variable,
            alpha,
            beta,
            gamma,
            ..
        } => {
            output.push_str(&format!(
                "{prefix}DocScore({doc_variable} -[:HAS_CHUNK]-> chunks, α={alpha:?}, β={beta:?}, γ={gamma:?})\n",
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::AlterLabel { label, mode } => {
            output.push_str(&format!("{prefix}AlterLabel({label}, SET SCHEMA {mode})\n"));
        }
        LogicalOp::AlterLabelHistory { label, layout } => {
            output.push_str(&format!(
                "{prefix}AlterLabelHistory({label}, SET history.layout = '{}')\n",
                layout.name()
            ));
        }
        LogicalOp::AlterNodeTypeImplies { label, implies } => {
            output.push_str(&format!(
                "{prefix}AlterNodeTypeImplies({label}, SET IMPLIES ({}))\n",
                implies.join(", ")
            ));
        }
        LogicalOp::CreateTextIndex {
            name,
            label,
            fields,
            default_language,
            ..
        } => {
            let lang = default_language.as_deref().unwrap_or("english");
            let props: Vec<&str> = fields.iter().map(|f| f.property.as_str()).collect();
            output.push_str(&format!(
                "{prefix}CreateTextIndex({name} ON :{label}({}), DEFAULT LANGUAGE {lang})\n",
                props.join(", ")
            ));
        }
        LogicalOp::DropTextIndex { name } => {
            output.push_str(&format!("{prefix}DropTextIndex({name})\n"));
        }
        LogicalOp::CreateEncryptedIndex {
            name,
            label,
            property,
        } => {
            output.push_str(&format!(
                "{prefix}CreateEncryptedIndex({name} ON :{label}({property}))\n"
            ));
        }
        LogicalOp::DropEncryptedIndex { name } => {
            output.push_str(&format!("{prefix}DropEncryptedIndex({name})\n"));
        }
        LogicalOp::CreateIndex {
            name,
            label,
            property,
            unique,
            sparse,
            filter,
            maintenance,
            on_duplicate_rename,
        } => {
            let unique = tag(*unique, " UNIQUE");
            let sparse = tag(*sparse, " SPARSE");
            let filter_str = filter
                .as_ref()
                .map(|f| format!(", filter={f:?}"))
                .unwrap_or_default();
            let maintenance_str = maintenance
                .as_ref()
                .map(|p| format!(", maintenance={p:?}"))
                .unwrap_or_default();
            let rename_str = on_duplicate_rename
                .as_ref()
                .map(|p| format!(", on_duplicate=RENAME {p}"))
                .unwrap_or_default();
            output.push_str(&format!(
                "{prefix}CreateIndex({name}{unique}{sparse} ON :{label}({property}){filter_str}{maintenance_str}{rename_str})\n"
            ));
        }
        LogicalOp::CreateConstraint {
            name,
            label,
            properties,
            kind,
            on_duplicate_rename,
            ..
        } => {
            let name = name.as_deref().unwrap_or("<derived>");
            let properties = properties.join(", ");
            let rename_str = on_duplicate_rename
                .as_ref()
                .map(|p| format!(" ON DUPLICATE RENAME {p}"))
                .unwrap_or_default();
            output.push_str(&format!(
                "{prefix}CreateConstraint({name} ON :{label}({properties}) {kind}{rename_str})\n"
            ));
        }
        LogicalOp::DropConstraint { name, .. } => {
            output.push_str(&format!("{prefix}DropConstraint({name})\n"));
        }
        LogicalOp::DropIndex { name } => {
            output.push_str(&format!("{prefix}DropIndex({name})\n"));
        }
        LogicalOp::AlterIndexMaintenance { name, profile } => {
            let to = profile.map_or_else(|| "Inherit".to_string(), |p| format!("{p:?}"));
            output.push_str(&format!("{prefix}AlterIndexMaintenance({name} -> {to})\n"));
        }
        LogicalOp::Reindex { name, .. } => {
            output.push_str(&format!("{prefix}Reindex({name})\n"));
        }
        LogicalOp::SetNamespaceIndexDefault { profile } => {
            output.push_str(&format!("{prefix}SetNamespaceIndexDefault({profile:?})\n"));
        }
        LogicalOp::CreateNamespace { name, .. } => {
            output.push_str(&format!("{prefix}CreateNamespace({name})\n"));
        }
        LogicalOp::DropNamespace { name, .. } => {
            output.push_str(&format!("{prefix}DropNamespace({name})\n"));
        }
        LogicalOp::SetNamespaceStorage { name, .. } => {
            output.push_str(&format!("{prefix}SetNamespaceStorage({name})\n"));
        }
        LogicalOp::ShowNamespaces => output.push_str(&format!("{prefix}ShowNamespaces\n")),
        LogicalOp::Access(_) => output.push_str(&format!("{prefix}Access\n")),
        LogicalOp::CreateVectorIndex {
            name,
            label,
            property,
            m,
            ef_construction,
            metric,
            dimensions,
            quantization,
            online_during_build,
            ef_search,
            rerank_candidates,
        } => {
            output.push_str(&format!(
                "{prefix}CreateVectorIndex({name} ON :{label}({property}), m={m}, ef={ef_construction}, metric={metric:?}, dim={dimensions}, quant={quantization:?}, online={online_during_build:?}, ef_search={ef_search:?}, rerank={rerank_candidates:?})\n"
            ));
        }
        LogicalOp::DropVectorIndex { name } => {
            output.push_str(&format!("{prefix}DropVectorIndex({name})\n"));
        }
        LogicalOp::CreateEdgeType {
            name,
            temporal,
            properties,
            discriminated_by,
        } => {
            let temporal_marker = tag(*temporal, " TEMPORAL");
            let discriminator = discriminated_by
                .as_deref()
                .map_or(String::new(), |d| format!(" DISCRIMINATED BY ({d})"));
            output.push_str(&format!(
                "{prefix}CreateEdgeType({name}{temporal_marker}{discriminator}, props={})\n",
                properties.len()
            ));
        }
        LogicalOp::CreateNodeType {
            name,
            temporal,
            properties,
            implies,
            auxiliary,
        } => {
            let temporal_marker = tag(*temporal, " TEMPORAL");
            let kind = label_kind(*auxiliary, implies);
            output.push_str(&format!(
                "{prefix}CreateNodeType({name}{temporal_marker}{kind}, props={})\n",
                properties.len()
            ));
        }
        LogicalOp::CreateTable {
            name,
            columns,
            primary_key,
            columnar,
        } => {
            let layout = if *columnar { "COLUMNAR" } else { "ROW" };
            output.push_str(&format!(
                "{prefix}CreateTable({name}, cols={}, pk=[{}], STORAGE {layout})\n",
                columns.len(),
                primary_key.join(", ")
            ));
        }
        LogicalOp::MergeNodes {
            input,
            source_a,
            source_b,
            target,
            conflict,
            transfer_edges,
            duplicate,
            transfer_edge_properties,
            nodes: _,
        } => {
            let conflict_tag = conflict_tag(conflict);
            let transfer_tag = transfer_edges
                .as_ref()
                .map(|t| format!(" TRANSFER {}→{}", t.src, t.dst))
                .unwrap_or_default();
            let dup_tag = duplicate_tag(duplicate);
            let props_tag = tag(*transfer_edge_properties, " +EDGE_PROPS");
            output.push_str(&format!(
                "{prefix}MergeNodes({source_a},{source_b}) INTO {target} {conflict_tag}{transfer_tag}{dup_tag}{props_tag}\n"
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::CloneNode {
            input,
            source,
            target,
            with_edges,
            with_properties,
            set_items,
            as_of,
            nodes: _,
        } => {
            let edges_tag = tag(*with_edges, " WITH_EDGES");
            let props_tag = if *with_properties {
                " WITH_PROPS"
            } else {
                " LABELS_ONLY"
            };
            let set_tag = if set_items.is_empty() {
                String::new()
            } else {
                format!(" SET×{}", set_items.len())
            };
            let as_of_tag = tag(as_of.is_some(), " AS_OF");
            output.push_str(&format!(
                "{prefix}CloneNode({source} AS {target}){as_of_tag}{edges_tag}{props_tag}{set_tag}\n"
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::RedirectEdges {
            input,
            source,
            target,
            edge_types,
            direction,
            nodes: _,
        } => {
            let dir_tag = match direction {
                crate::plan::RedirectDirection::Both => "",
                crate::plan::RedirectDirection::Outgoing => " OUTGOING",
                crate::plan::RedirectDirection::Incoming => " INCOMING",
            };
            let type_tag = edge_types
                .as_ref()
                .map(|ts| format!(" TYPES[{}]", ts.join(",")))
                .unwrap_or_default();
            output.push_str(&format!(
                "{prefix}RedirectEdges({source} → {target}){dir_tag}{type_tag}\n"
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::RetypeNode {
            input,
            variable,
            label,
            set_items,
            remove_items,
            nodes: _,
        } => {
            output.push_str(&format!(
                "{prefix}RetypeNode({variable} TO :{label}) SET×{} REMOVE×{}\n",
                set_items.len(),
                remove_items.len()
            ));
            explain_op(input, indent + 1, output);
        }
        LogicalOp::CreateTrigger { clause } => {
            output.push_str(&format!(
                "{prefix}CreateTrigger({}, target={:?}, timing={:?})\n",
                clause.name, clause.target, clause.timing
            ));
        }
        LogicalOp::DropTrigger { name } => {
            output.push_str(&format!("{prefix}DropTrigger({name})\n"));
        }
        LogicalOp::DropTable { name } => {
            output.push_str(&format!("{prefix}DropTable({name})\n"));
        }
        LogicalOp::ShowTriggers => {
            output.push_str(&format!("{prefix}ShowTriggers\n"));
        }
        LogicalOp::ShowSessions => {
            output.push_str(&format!("{prefix}ShowSessions\n"));
        }
        LogicalOp::ShowTransactions => {
            output.push_str(&format!("{prefix}ShowTransactions\n"));
        }
        LogicalOp::ShowChangeStreams => {
            output.push_str(&format!("{prefix}ShowChangeStreams\n"));
        }
        LogicalOp::AlterTrigger { clause } => {
            output.push_str(&format!(
                "{prefix}AlterTrigger({}, action={:?})\n",
                clause.name, clause.action
            ));
        }
        LogicalOp::Empty => {
            output.push_str(&format!("{prefix}Empty\n"));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
