//! Typed invariant claims: what a mutation needs to stay true, stated so that
//! two attempts can be told apart as compatible or not.
//!
//! Snapshot isolation validates the write set, and that is not enough for a
//! graph. Two attempts can write disjoint keys, pass first-committer-wins and
//! together break a condition each of them checked alone: two edges added
//! under an at-most-one constraint, a node deleted while another attempt
//! attaches to it, the last row of a pair erased while another inserts into
//! it. Atomic publication of the resulting writes proves that they landed
//! together, never that the conditions used to construct them still held.
//!
//! So every mutation states what made its result admissible, as a claim. A
//! claim names the predicate, the logical scope it covers, the schema
//! generation it was evaluated under and the attempt it belongs to. It is not
//! a lock on a physical record: two attempts that reference the same node
//! without destroying it hold compatible claims and neither waits for the
//! other, which is what keeps a high-degree node from serialising every
//! addition to it.
//!
//! This module owns the claims and the rule that decides compatibility. Where
//! that rule is applied, and the atomic transition that checks and reserves
//! before the durable promise, belong to the commit guard.

use alloc::string::String;
use alloc::vec::Vec;

use crate::graph::node::NodeId;
use crate::index::derive::IndexInterpretation;
use crate::index::identity::GenerationId;
use crate::namespace::NamespaceId;
use crate::schema::label_id::LabelId;

/// Which direction of an edge type a scope covers.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum Direction {
    /// Edges leaving the node.
    Outgoing,
    /// Edges arriving at the node.
    Incoming,
}

/// What a cardinality bound counts, chosen by the schema and never inferred.
///
/// The two measures answer different questions about the same adjacency, and
/// a claim for one is not evidence for the other: three parallel edges to one
/// neighbour are three instances and one neighbour.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum CardinalityMeasure {
    /// Every edge instance counts, including parallel edges to one neighbour.
    EdgeInstances,
    /// Each distinct neighbour counts once, however many edges reach it.
    DistinctNeighbours,
}

/// The bound a relationship cardinality constraint declares over its measure.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum CardinalityBound {
    /// The count is 0 or 1.
    AtMostOne,
    /// The count is 1.
    ExactlyOne,
    /// The count is positive.
    AtLeastOne,
}

impl CardinalityBound {
    /// Whether `count` satisfies the bound.
    pub fn admits(self, count: u64) -> bool {
        match self {
            Self::AtMostOne => count <= 1,
            Self::ExactlyOne => count == 1,
            Self::AtLeastOne => count >= 1,
        }
    }
}

/// Which way an attempt's writes can move the counts of one scope or pair.
///
/// Read from what the attempt stages, not from the state it lands on, so it
/// is known before the attempt is admitted. Two attempts whose movements
/// cannot break each other's bounds are decided independently: a count that
/// only grows cannot fall below a lower bound, one that only shrinks cannot
/// pass an upper bound, and that is what keeps many additions to one node
/// from queueing behind each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CountTrend {
    /// The attempt does not touch what is counted.
    Unchanged,
    /// Only additions: no count can fall.
    Grows,
    /// Only removals: no count can rise.
    Shrinks,
    /// Either way, or the writes cannot tell.
    Changes,
}

impl CountTrend {
    /// The trend of an attempt that may add (`grows`) and may remove
    /// (`shrinks`).
    pub fn of(grows: bool, shrinks: bool) -> Self {
        match (grows, shrinks) {
            (false, false) => Self::Unchanged,
            (true, false) => Self::Grows,
            (false, true) => Self::Shrinks,
            (true, true) => Self::Changes,
        }
    }

    /// Whether a count moving this way can leave `bound` broken after it
    /// was decided to hold.
    pub fn can_break(self, bound: CardinalityBound) -> bool {
        !matches!(
            (self, bound),
            (Self::Unchanged, _)
                | (Self::Grows, CardinalityBound::AtLeastOne)
                | (Self::Shrinks, CardinalityBound::AtMostOne)
        )
    }
}

/// The logical thing a claim covers. Two claims can only conflict if their
/// scopes overlap, so this is what makes independent work independent.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ClaimScope {
    /// One node's identity and lifecycle.
    Node(NodeId),
    /// The edges of one type and direction incident to one node. This is the
    /// scope a cardinality bound is declared over.
    Incident {
        /// The node the edges are incident to.
        node: NodeId,
        /// The edge type the bound applies to.
        edge_type: String,
        /// Which side of the node the bound counts.
        direction: Direction,
    },
    /// One ordered pair under one edge type: whether these two are adjacent.
    Pair {
        /// The edge's source.
        source: NodeId,
        /// The edge's target.
        target: NodeId,
        /// The edge type.
        edge_type: String,
    },
    /// One record addressed by its storage key, for a condition that names a
    /// particular row rather than a graph shape.
    Record(Vec<u8>),
    /// The set of types that directly imply one label. Apart from the
    /// label's schema: only catalog commits change or read the set, so no
    /// writer of nodes is ever kept waiting for one.
    ImplyingTypes {
        /// The namespace the label is of.
        namespace: crate::namespace::NamespaceId,
        /// The implied label's identity.
        label: crate::schema::label_id::LabelId,
    },
    /// The schema of one node label: what a node whose primary label it is
    /// must satisfy. A label's schema belongs to its namespace's catalog, so
    /// labels of one name in two namespaces are two schemas.
    LabelSchema {
        /// The namespace whose catalog holds the schema.
        namespace: NamespaceId,
        /// The label.
        label: String,
    },
    /// The definition of one relationship type: what its relationships must
    /// satisfy and what tells two of one pair apart. It belongs to its
    /// namespace's catalog, as a label's schema does.
    EdgeTypeSchema {
        /// The namespace whose catalog holds the definition.
        namespace: NamespaceId,
        /// The relationship type.
        edge_type: String,
    },
    /// One value of a unique index generation, as its entries encode it.
    /// Every attempt that gives a node this value claims it, whatever
    /// representation or maintenance epoch it writes through.
    UniqueValue {
        /// The index generation.
        generation: GenerationId,
        /// The value's encoded tuple.
        tuple: Vec<u8>,
    },
    /// The matches of one pattern, a node's or a path's: one that would be
    /// created if none is there has no identity to claim yet. Matches of one
    /// pattern in two namespaces are apart.
    SoughtMatch {
        /// The namespace searched.
        namespace: NamespaceId,
        /// The pattern, by its
        /// [`claim_key`](crate::txn::sought::SoughtMatch::claim_key).
        pattern: Vec<u8>,
    },
}

/// The stored nodes a unique index's build has not reached yet, which a
/// claim on one of its values must still be decided against: until the build
/// publishes the index, a value missing from it may be held by one of them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UncoveredSource {
    /// The shard whose nodes the index covers.
    pub shard_id: u16,
    /// The index's label; only nodes whose primary label it is hold values.
    pub label: String,
    /// What decides a stored node's values in the index.
    pub interpretation: IndexInterpretation,
    /// The last node key the build had committed entries through when the
    /// claim was stated, if known: the nodes up to it are covered by the
    /// index's entries. Coverage only grows, so an older key is a safe bound;
    /// `None` reads every node.
    pub covered_through: Option<Vec<u8>>,
    /// The most stored node rows the decision reads. Past it the claim is
    /// left undecided, never decided either way.
    pub read_limit: u64,
}

/// What a claim asserts about its scope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClaimPredicate {
    /// The node exists and keeps its identity: the attempt references it and
    /// needs it to still be there. Several attempts may hold this at once.
    EndpointAlive,
    /// The node's identity is being destroyed or reclaimed, which invalidates
    /// every reference right held on it.
    EndpointDestroyed,
    /// The declared bound on the incident scope holds over the whole post
    /// state. Held by any attempt whose mutations change what the bound
    /// counts.
    CardinalityBound {
        /// What the bound counts.
        measure: CardinalityMeasure,
        /// The counts it admits.
        bound: CardinalityBound,
        /// How the attempt's own writes move the scope's counts. A writer
        /// states [`CountTrend::Changes`]; the commit replaces it with what
        /// the staged writes show before the claim is reserved.
        trend: CountTrend,
    },
    /// The pair is adjacent, or is not, and the attempt's result depends on
    /// which. An insertion claims absence, a removal of the last qualifying
    /// row claims presence.
    PairAdjacency {
        /// The state the attempt observed and needs to still hold.
        observed: Adjacency,
    },
    /// The attempt writes an instance of the pair. It depends on nothing
    /// about the pair; it is stated so that an erase which enumerated the
    /// pair's instances without this one is not admitted beside it.
    PairInstanceWritten,
    /// The attempt removed every instance of the pair it enumerated, and
    /// with the last one the pair's adjacency. Its result depends on no
    /// instance having joined the pair since.
    PairInstancesComplete,
    /// The attempt changes a pair of a type whose cardinality counts are
    /// kept, and stages the change to those counts as the pair's state now
    /// and after its writes differ. Two such attempts on one pair would each
    /// derive from the same state before and count one transition twice: two
    /// first instances would both make the pair adjacent.
    PairCounted {
        /// How the attempt's writes move the pair's instances.
        trend: CountTrend,
    },
    /// The attempt enumerated the complete incident set of its scope and its
    /// result depends on nothing having been added to it since. This is what
    /// protects a scan against a member it never saw.
    IncidentSetComplete,
    /// A conditional cleanup observed this record in a particular version and
    /// its condition was evaluated against that version. A renewal that
    /// changes the record invalidates the condition.
    CleanupCondition {
        /// The version the condition was evaluated against.
        observed_version: u64,
    },
    /// The attempt validated its writes under the label's schema as it stood
    /// at this revision (`0` when the label had none). Writers do not depend
    /// on each other; a schema that changed since the read admits different
    /// writes.
    SchemaRead {
        /// The revision the attempt read.
        revision: u64,
    },
    /// The attempt writes relationships of the type its scope names under the
    /// definition its view shows, or under none. Writers do not depend on
    /// each other; a definition that arrived or changed since the view admits
    /// different writes and gives them different keys.
    WrittenUnderDefinition,
    /// The attempt read the label's schema at this revision while it carried
    /// a candidate being proved, so every node it writes under the label
    /// must satisfy the candidate too: the proof scans only what was stored
    /// before, and a write it does not see is held to the candidate here.
    CandidateAdmits {
        /// The revision the attempt read, carrying the candidate.
        revision: u64,
    },
    /// The attempt publishes this revision of the label's schema with a
    /// candidate to prove over the stored nodes, or with facts that refuse
    /// none. The proof reads the store after this commit, so no write
    /// validated under the previous revision may still be on its way to the
    /// store beside it. The commit itself decides only that the revision
    /// agrees with the labels it implies and the types implying the label.
    CandidatePublished {
        /// The revision being published.
        revision: u64,
    },
    /// The attempt searched for a cycle its publications would close and read
    /// here what the label implies, under each outcome of its candidate. Its
    /// result depends on no cycle being closed, not on this definition: one
    /// that changed since has the search made again over what is there now.
    /// No writer of nodes states it.
    ImplicationsRead {
        /// The identity the name was bound to, `None` for a name bound to
        /// none: a definition under another one is of another label.
        id: Option<LabelId>,
        /// The revision read, `0` for a label without a definition.
        revision: u64,
    },
    /// The attempt adds a type to the set its scope names, takes one out, or
    /// puts a candidate's implication in force. Attempts doing so do not
    /// depend on each other: each writes the record of its own type.
    ImplicationChanged,
    /// The attempt enumerated the whole set its scope names at its view, the
    /// empty one included, and its result depends on no change of it since.
    ImplyingTypesComplete,
    /// The attempt makes this revision the schema of the label, or of the
    /// relationship type, its scope names (`0` removes it). Its result
    /// depends on every stored node or relationship satisfying the new
    /// schema, so no write validated under the old one may land beside it.
    SchemaActivated {
        /// The revision being activated.
        revision: u64,
    },
    /// The attempt retires the eligible representation `generation` of the
    /// blob content whose catalog entry the [`ClaimScope::Record`] scope
    /// names. Its result depends on no owner referencing the content and no
    /// upload holding it in the post-state: a reference admitted after the
    /// attempt read would otherwise resolve to payload about to be erased.
    BlobRetired {
        /// The generation being retired.
        generation: u64,
    },
    /// The attempt gives `node` the unique value its scope names, and its
    /// result depends on no other node holding it in the post-state. Two
    /// attempts giving one value to the same node agree; to different nodes
    /// they cannot both be admitted. Decided from the value's entries, each
    /// naming its owner, and while the index is being built or its entries
    /// are suspect, from the stored nodes too.
    UniqueHolder {
        /// The node taking the value.
        node: NodeId,
        /// The stored nodes still to be read, while the index is being built
        /// or its entries cannot prove the value free. One source for every
        /// value an index's claims take, shared rather than copied per value.
        uncovered: Option<alloc::sync::Arc<UncoveredSource>>,
        /// Where an owner that is a version of a temporal node keeps the
        /// valid time it holds the value over: two owners conflict only
        /// where those overlap. `None` holds every owner to every instant.
        timeline: Option<OwnerTimeline>,
    },
    /// The attempt found no node of the pattern its scope names and creates
    /// one, as one step: no two attempts do that at once. Whether one was
    /// committed past the attempt's view is decided at the commit apart from
    /// this, from the nodes themselves.
    FoundOrCreated,
}

impl ClaimPredicate {
    /// Whether this is a dependence on the schema its scope names as it was
    /// read, by a writer (plain or held to a candidate) or by a search for a
    /// cycle: what each such claim depends on is re-checked by its own
    /// evaluation at commit.
    fn is_schema_read(&self) -> bool {
        matches!(
            self,
            Self::SchemaRead { .. }
                | Self::CandidateAdmits { .. }
                | Self::ImplicationsRead { .. }
                | Self::WrittenUnderDefinition
        )
    }
}

/// Where the versions of the temporal nodes owning a unique value are kept,
/// and which of their properties bound the valid time each holds it over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OwnerTimeline {
    /// The shard the owners' records live in.
    pub shard_id: u16,
    /// The field id of `valid_to`, the exclusive valid end; `None` when no
    /// record carries it.
    pub valid_to: Option<u32>,
    /// The field id of the deletion mark; `None` when no record carries it.
    pub deleted: Option<u32>,
}

/// Whether a pair was seen as adjacent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Adjacency {
    /// The pair has at least one qualifying edge.
    Present,
    /// The pair has none.
    Absent,
}

/// One typed claim: a predicate over a scope, bound to the generation it was
/// evaluated under.
///
/// The generation is part of the claim rather than checked beside it because
/// a predicate evaluated under one schema is not evidence about another: a
/// constraint activated between the evaluation and the commit changes what
/// the same graph shape means.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Claim {
    /// The logical thing covered.
    pub scope: ClaimScope,
    /// What is asserted about it.
    pub predicate: ClaimPredicate,
    /// The schema revision the predicate was evaluated under.
    pub schema_revision: u64,
}

impl Claim {
    /// A claim over a scope, evaluated under a schema revision.
    pub fn new(scope: ClaimScope, predicate: ClaimPredicate, schema_revision: u64) -> Self {
        Self {
            scope,
            predicate,
            schema_revision,
        }
    }

    /// Whether this claim and `other` can both be admitted.
    ///
    /// Claims over different scopes never conflict, which is what lets
    /// unrelated work proceed and lets many references to one node be held at
    /// once. Within one scope the answer follows the predicate, and the
    /// default for an overlap this function does not recognise is `false`:
    /// an unknown overlap is not permission to bypass protection.
    pub fn compatible_with(&self, other: &Claim) -> bool {
        if !self.scope.overlaps(&other.scope) {
            return true;
        }
        if self.schema_revision != other.schema_revision {
            // Writers under one label rest on no evidence of each other: each
            // one is held to the label's schema it read by its own evaluation
            // at commit, so a schema change elsewhere that moved the
            // generation between their reads leaves them independent.
            // Neither do changes of one set of implying types, each of the
            // record of its own type, nor enumerations of it.
            if (self.predicate.is_schema_read() && other.predicate.is_schema_read())
                || matches!(
                    (&self.predicate, &other.predicate),
                    (
                        ClaimPredicate::ImplicationChanged,
                        ClaimPredicate::ImplicationChanged
                    ) | (
                        ClaimPredicate::ImplyingTypesComplete,
                        ClaimPredicate::ImplyingTypesComplete
                    )
                )
            {
                return true;
            }
            // One of the two evaluated its predicate under a schema the other
            // did not see, so neither's evidence covers the other's result.
            return false;
        }
        Self::predicates_compatible(&self.predicate, &other.predicate)
            && Self::predicates_compatible(&other.predicate, &self.predicate)
    }

    /// One direction of the compatibility question. Called both ways by
    /// [`Self::compatible_with`], so a refusing arm only has to state its own
    /// side, while an admitting arm has to hold from both.
    fn predicates_compatible(a: &ClaimPredicate, b: &ClaimPredicate) -> bool {
        use ClaimPredicate::*;
        match (a, b) {
            // Independent references to one node coexist. This is the case
            // the whole design exists to keep cheap: without it every edge
            // added to a popular node would queue behind every other.
            (EndpointAlive, EndpointAlive) => true,

            // Destroying the identity invalidates every reference right on
            // it, including one taken a moment ago.
            (EndpointDestroyed, EndpointAlive | EndpointDestroyed) => false,

            // That a node keeps its identity and what the membership of one
            // of its pairs is are separate conditions; tying them would queue
            // every edge written to a popular node behind every pair change on
            // it. Destroying the node is what excludes pair changes, above.
            // Stated from both sides because both directions must agree.
            (
                EndpointAlive,
                PairAdjacency { .. }
                | PairInstanceWritten
                | PairInstancesComplete
                | PairCounted { .. },
            )
            | (
                PairAdjacency { .. }
                | PairInstanceWritten
                | PairInstancesComplete
                | PairCounted { .. },
                EndpointAlive,
            ) => true,

            // Each derives the pair's transition from the state the other
            // is about to change.
            (PairCounted { .. }, PairCounted { .. }) => false,

            // What a pair's other claims protect is decided by those claims;
            // counting the pair adds a condition only against another count
            // of it. An attempt on the pair that counts holds this claim too.
            (
                PairCounted { .. },
                PairAdjacency { .. } | PairInstanceWritten | PairInstancesComplete,
            )
            | (
                PairAdjacency { .. } | PairInstanceWritten | PairInstancesComplete,
                PairCounted { .. },
            ) => true,

            // Two attempts deciding bounds over one scope are both right
            // when neither one's writes can move the count past the other's
            // bound: each decided against a state the other only moves the
            // safe way, whichever lands first. Additions under lower bounds
            // and removals under upper bounds therefore coexist; anything
            // that can move a count past a bound excludes it.
            (
                CardinalityBound {
                    bound: b1,
                    trend: t1,
                    ..
                },
                CardinalityBound {
                    bound: b2,
                    trend: t2,
                    ..
                },
            ) => !t2.can_break(*b1) && !t1.can_break(*b2),

            // A pair change is compatible with a bound it cannot break, by
            // the same reasoning: a written instance only adds, an erase
            // only removes. Which way an observed pair goes is not known.
            (CardinalityBound { bound, .. }, PairCounted { trend })
            | (PairCounted { trend }, CardinalityBound { bound, .. }) => !trend.can_break(*bound),
            (CardinalityBound { bound, .. }, PairInstanceWritten)
            | (PairInstanceWritten, CardinalityBound { bound, .. }) => {
                !CountTrend::Grows.can_break(*bound)
            }
            (CardinalityBound { bound, .. }, PairInstancesComplete)
            | (PairInstancesComplete, CardinalityBound { bound, .. }) => {
                !CountTrend::Shrinks.can_break(*bound)
            }

            // An enumeration of the incident set is what a bound is computed
            // from, and an observed pair's direction is unknown, so neither
            // can be decided without the other.
            (CardinalityBound { .. }, PairAdjacency { .. } | IncidentSetComplete) => false,

            // Writers of instances into one pair do not depend on each other,
            // and erasers of one pair agree on what they leave.
            (PairInstanceWritten, PairInstanceWritten) => true,
            (PairInstancesComplete, PairInstancesComplete) => true,

            // An erase enumerated the instances without the one being
            // written, so the written one would be left with no adjacency.
            (PairInstancesComplete, PairInstanceWritten) => false,

            // A written instance makes the pair adjacent: it breaks an
            // observed absence and agrees with an observed presence.
            (PairInstanceWritten, PairAdjacency { observed })
            | (PairAdjacency { observed }, PairInstanceWritten) => *observed == Adjacency::Present,

            // Two attempts that observed the pair the same way agree about
            // it, and agreeing is not a conflict: two insertions of one edge
            // both saw absence and both leave it present, which is the
            // idempotent case and must not queue. Observations that differ
            // cannot both be right, and that is the last-row erase racing an
            // insertion.
            (PairAdjacency { observed: a }, PairAdjacency { observed: b }) => a == b,

            // A scan that enumerated the set is invalidated by anything that
            // changes membership, including a member it never saw.
            (
                IncidentSetComplete,
                IncidentSetComplete
                | PairAdjacency { .. }
                | PairInstanceWritten
                | PairInstancesComplete
                | PairCounted { .. },
            ) => false,

            // The condition was evaluated against one version of the record;
            // any other claim on that record can have moved it.
            (CleanupCondition { .. }, _) | (_, CleanupCondition { .. }) => false,

            // Two retirements of one content each decided from the state the
            // other is about to change. The references they race are not
            // claims: an admission is conditioned on the catalog entry this
            // writes, so the commit's write scope keeps the two apart.
            (BlobRetired { .. }, _) | (_, BlobRetired { .. }) => false,

            // Writes validated under one schema do not depend on each other,
            // whichever revision each read: a stale read is refused by its
            // own evaluation, not by its neighbours.
            // Each writer's own records are what a candidate check decides,
            // so writers held to a candidate do not depend on each other
            // either. A search for a cycle writes nothing under the label.
            (
                SchemaRead { .. } | CandidateAdmits { .. } | ImplicationsRead { .. },
                SchemaRead { .. } | CandidateAdmits { .. } | ImplicationsRead { .. },
            ) => true,

            // An activation validates the stored nodes under the new schema;
            // a write validated under the old one in flight beside it would
            // land unseen by that validation and unbound by the new rule.
            // Two activations of one label cannot both be the current one. A
            // cycle searched for over the old schema could be closed by the
            // new one, and neither attempt would see the other's half.
            (
                SchemaActivated { .. },
                SchemaRead { .. }
                | CandidateAdmits { .. }
                | ImplicationsRead { .. }
                | SchemaActivated { .. },
            ) => false,

            // Relationships written under one definition do not depend on
            // each other; one declared beside them would not have seen them.
            (WrittenUnderDefinition, WrittenUnderDefinition) => true,
            (SchemaActivated { .. }, WrittenUnderDefinition)
            | (WrittenUnderDefinition, SchemaActivated { .. }) => false,

            // A candidate's proof reads the store once its publication is
            // in, so a write validated under the revision before must not be
            // on its way beside it; two publications of one label cannot
            // both be the current one either.
            (
                CandidatePublished { .. },
                SchemaRead { .. }
                | CandidateAdmits { .. }
                | ImplicationsRead { .. }
                | SchemaActivated { .. }
                | CandidatePublished { .. },
            ) => false,

            // Sibling types declared over one label are independent, and so
            // are two readers of its implying types; a type joining or
            // leaving beside a reader is one the reader did not see right.
            (ImplicationChanged, ImplicationChanged)
            | (ImplyingTypesComplete, ImplyingTypesComplete) => true,
            (ImplicationChanged, ImplyingTypesComplete)
            | (ImplyingTypesComplete, ImplicationChanged) => false,

            // Two attempts taking one value both write its entry key, and the
            // commit that lands second is refused there as a conflict its
            // caller can explain by the holder. Refusing here would only
            // answer the same race earlier, without the holder.
            (UniqueHolder { .. }, UniqueHolder { .. }) => true,

            // The one that lands second would create a node beside the one it
            // did not see: it waits, and finds it.
            (FoundOrCreated, FoundOrCreated) => false,

            // An overlap this function does not recognise is not permission
            // to proceed.
            _ => false,
        }
    }
}

impl ClaimScope {
    /// Whether two scopes cover anything in common.
    ///
    /// A pair overlaps the incident scopes of both its endpoints, because an
    /// edge between them is counted by a bound on either side. Getting that
    /// wrong in the permissive direction is how an insertion escapes the
    /// bound it should have been decided against.
    pub fn overlaps(&self, other: &ClaimScope) -> bool {
        use ClaimScope::*;
        match (self, other) {
            (Node(a), Node(b)) => a == b,
            (
                Incident {
                    node: n1,
                    edge_type: t1,
                    direction: d1,
                },
                Incident {
                    node: n2,
                    edge_type: t2,
                    direction: d2,
                },
            ) => n1 == n2 && t1 == t2 && d1 == d2,
            (
                Pair {
                    source: s1,
                    target: g1,
                    edge_type: t1,
                },
                Pair {
                    source: s2,
                    target: g2,
                    edge_type: t2,
                },
            ) => s1 == s2 && g1 == g2 && t1 == t2,
            (Record(a), Record(b)) => a == b,
            (
                LabelSchema {
                    namespace: n1,
                    label: l1,
                },
                LabelSchema {
                    namespace: n2,
                    label: l2,
                },
            ) => n1 == n2 && l1 == l2,
            (
                ImplyingTypes {
                    namespace: n1,
                    label: l1,
                },
                ImplyingTypes {
                    namespace: n2,
                    label: l2,
                },
            ) => n1 == n2 && l1 == l2,
            (
                EdgeTypeSchema {
                    namespace: n1,
                    edge_type: t1,
                },
                EdgeTypeSchema {
                    namespace: n2,
                    edge_type: t2,
                },
            ) => n1 == n2 && t1 == t2,
            (
                UniqueValue {
                    generation: g1,
                    tuple: t1,
                },
                UniqueValue {
                    generation: g2,
                    tuple: t2,
                },
            ) => g1 == g2 && t1 == t2,
            (
                SoughtMatch {
                    namespace: n1,
                    pattern: p1,
                },
                SoughtMatch {
                    namespace: n2,
                    pattern: p2,
                },
            ) => n1 == n2 && p1 == p2,

            // A pair's edge is incident to both its endpoints, so it is
            // inside the incident scope of either one under the same type
            // and the matching direction.
            (
                Pair {
                    source,
                    target,
                    edge_type: pt,
                },
                Incident {
                    node,
                    edge_type: it,
                    direction,
                },
            )
            | (
                Incident {
                    node,
                    edge_type: it,
                    direction,
                },
                Pair {
                    source,
                    target,
                    edge_type: pt,
                },
            ) => {
                pt == it
                    && match direction {
                        Direction::Outgoing => node == source,
                        Direction::Incoming => node == target,
                    }
            }

            // A node's lifecycle reaches every edge incident to it and every
            // pair it is an endpoint of: destroying it invalidates both.
            (Node(n), Incident { node, .. }) | (Incident { node, .. }, Node(n)) => n == node,
            (Node(n), Pair { source, target, .. }) | (Pair { source, target, .. }, Node(n)) => {
                n == source || n == target
            }

            // A label's schema governs the nodes of the label, and the
            // writes to them state that through their own schema claim.
            _ => false,
        }
    }
}

/// The claims of one attempt, composed.
///
/// An operation rarely needs one condition: transferring an edge can need
/// rights on both endpoints, coverage of the source set, the pair projection
/// and the constraint together. They are kept as a set rather than reduced,
/// because reducing them is how a footprint gets lost: folding the mutations
/// that produced them, which the storage layer is free to do, must not fold
/// what they protect.
#[derive(Debug, Clone, Default)]
pub struct ClaimSet {
    claims: Vec<Claim>,
    /// The positions in `claims` by the hash of their scope: a duplicate
    /// shares its scope, so it is looked for among those alone.
    by_scope: rustc_hash::FxHashMap<u64, smallvec::SmallVec<[u32; 1]>>,
}

impl PartialEq for ClaimSet {
    fn eq(&self, other: &Self) -> bool {
        self.claims == other.claims
    }
}

impl Eq for ClaimSet {}

/// One entry of [`ClaimSet`]'s index, as its table holds it.
type ScopeSlot = (u64, smallvec::SmallVec<[u32; 1]>);

/// The key [`ClaimSet`] indexes a claim's scope by. A unique value's and a
/// label schema's are computed from their parts, so either can be looked up
/// from borrowed ones ([`ClaimSet::holds_unique`],
/// [`ClaimSet::holds_label_schema`]); any other scope's is its hash.
fn scope_key(scope: &ClaimScope) -> u64 {
    match scope {
        ClaimScope::UniqueValue { generation, tuple } => unique_key(*generation, tuple),
        ClaimScope::LabelSchema { namespace, label } => label_schema_key(*namespace, label),
        other => {
            use core::hash::BuildHasher;
            rustc_hash::FxBuildHasher.hash_one(other)
        }
    }
}

/// [`scope_key`] of the unique value `tuple` in `generation`.
fn unique_key(generation: GenerationId, tuple: &[u8]) -> u64 {
    use core::hash::BuildHasher;
    rustc_hash::FxBuildHasher.hash_one((generation, tuple))
}

/// [`scope_key`] of the schema of `label` in `namespace`.
fn label_schema_key(namespace: NamespaceId, label: &str) -> u64 {
    use core::hash::BuildHasher;
    rustc_hash::FxBuildHasher.hash_one((namespace, label))
}

impl ClaimSet {
    /// An empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a claim, keeping duplicates out: whether it was added. The same
    /// condition stated twice by two statements of one attempt is one
    /// condition; the copy stated again is dropped.
    pub fn insert(&mut self, claim: Claim) -> bool {
        let slots = self.by_scope.entry(scope_key(&claim.scope)).or_default();
        if slots.iter().any(|&at| self.claims[at as usize] == claim) {
            return false;
        }
        // A set of more than u32::MAX claims exhausts any guard budget long
        // before; the position fits.
        slots.push(self.claims.len() as u32);
        self.claims.push(claim);
        true
    }

    /// How many claims to make room for so that one more fits: none while one
    /// does, and otherwise as many as are held, so that stating them one by
    /// one moves each a constant number of times.
    pub fn more_to_fit_one(&self) -> usize {
        let len = self.claims.len();
        if len < self.claims.capacity() && self.by_scope.len() < self.by_scope.capacity() {
            0
        } else {
            len.max(4)
        }
    }

    /// The bytes holding `more` claims beside those held can take, at most:
    /// their slots, and the index's table grown to fit them. What the claims
    /// own themselves (a tuple, a name) is the caller's to count.
    pub fn room_for(&self, more: usize) -> usize {
        let len = self.claims.len() + more;
        let slots = if len > self.claims.capacity() {
            (len - self.claims.capacity()) * core::mem::size_of::<Claim>()
        } else {
            0
        };
        let table = if len > self.by_scope.capacity() {
            // A table at most half empty after growing, a control byte per
            // bucket beside each slot.
            len.next_power_of_two() * 2 * (core::mem::size_of::<ScopeSlot>() + 1)
        } else {
            0
        };
        // A scope stated with several predicates spills its positions to
        // the heap, which at most doubles them.
        let spilled = more * 2 * core::mem::size_of::<u32>();
        slots + table + spilled
    }

    /// Make room for `more` claims, so inserting them grows nothing whose
    /// bytes [`Self::room_for`] did not count.
    pub fn reserve(&mut self, more: usize) {
        self.claims.reserve_exact(more);
        self.by_scope.reserve(more);
    }

    /// The claims held, in the order they were stated.
    pub fn claims(&self) -> &[Claim] {
        &self.claims
    }

    /// Whether the set holds a claim, of any predicate, on `scope` itself.
    pub fn covers(&self, scope: &ClaimScope) -> bool {
        self.by_scope.get(&scope_key(scope)).is_some_and(|slots| {
            slots
                .iter()
                .any(|&at| self.claims[at as usize].scope == *scope)
        })
    }

    /// Whether the set holds the claim on the unique value `tuple` of
    /// `generation` with `predicate`, under `revision`: what stating it
    /// would add nothing to, asked without building the claim.
    pub fn holds_unique(
        &self,
        generation: GenerationId,
        tuple: &[u8],
        predicate: &ClaimPredicate,
        revision: u64,
    ) -> bool {
        self.by_scope
            .get(&unique_key(generation, tuple))
            .is_some_and(|slots| {
                slots.iter().any(|&at| {
                    let claim = &self.claims[at as usize];
                    matches!(
                        &claim.scope,
                        ClaimScope::UniqueValue { generation: g, tuple: t }
                            if *g == generation && t.as_slice() == tuple
                    ) && claim.predicate == *predicate
                        && claim.schema_revision == revision
                })
            })
    }

    /// Whether the set holds the claim on the schema of `label` in
    /// `namespace` with `predicate`, under `revision`: what stating it would
    /// add nothing to, asked without building the claim.
    pub fn holds_label_schema(
        &self,
        namespace: NamespaceId,
        label: &str,
        predicate: &ClaimPredicate,
        revision: u64,
    ) -> bool {
        self.by_scope
            .get(&label_schema_key(namespace, label))
            .is_some_and(|slots| {
                slots.iter().any(|&at| {
                    let claim = &self.claims[at as usize];
                    matches!(
                        &claim.scope,
                        ClaimScope::LabelSchema { namespace: n, label: l }
                            if *n == namespace && l == label
                    ) && claim.predicate == *predicate
                        && claim.schema_revision == revision
                })
            })
    }

    /// Change each claim's predicate in place by `restate`, which sees the
    /// scope it covers and cannot move it, then drop a claim that became
    /// equal to one stated before it: one of each stays held, in the order
    /// first stated. Nothing is allocated: the claims kept are moved down
    /// over those dropped, and each position the index holds is rewritten
    /// or removed where it stands.
    pub fn restate(&mut self, mut restate: impl FnMut(&ClaimScope, &mut ClaimPredicate)) {
        for claim in &mut self.claims {
            restate(&claim.scope, &mut claim.predicate);
        }
        // Positions below `kept` hold the claims kept so far, already moved
        // there and so named in the index; positions from `read` on are not
        // looked at yet. Equal claims share their scope, so a duplicate is
        // looked for among one scope's positions alone.
        let mut kept = 0usize;
        for read in 0..self.claims.len() {
            // Every claim is indexed by its scope where it stands, as
            // `insert` put it; a claim is never dropped for missing there.
            let slots = self.by_scope.get_mut(&scope_key(&self.claims[read].scope));
            debug_assert!(slots.is_some(), "a claim missing from the index");
            if let Some(slots) = slots
                && let Some(slot) = slots.iter().position(|&at| at as usize == read)
            {
                if slots.iter().any(|&at| {
                    (at as usize) < kept && self.claims[at as usize] == self.claims[read]
                }) {
                    slots.remove(slot);
                    continue;
                }
                // Fewer claims than were stated: the position fits.
                slots[slot] = kept as u32;
            }
            self.claims.swap(kept, read);
            kept += 1;
        }
        self.claims.truncate(kept);
    }

    /// Whether the set holds nothing.
    pub fn is_empty(&self) -> bool {
        self.claims.is_empty()
    }

    /// How many claims are held. The guard budget is counted in these, so a
    /// caller that has to bound its admission asks here.
    pub fn len(&self) -> usize {
        self.claims.len()
    }

    /// Whether every claim of this attempt can coexist with every claim of
    /// another.
    ///
    /// Compatibility is not transitive and is not summarised: each pair is
    /// asked, because one incompatible pair is enough to exclude the attempt
    /// however many compatible ones surround it.
    pub fn compatible_with(&self, other: &ClaimSet) -> bool {
        self.claims
            .iter()
            .all(|a| other.claims.iter().all(|b| a.compatible_with(b)))
    }

    /// The first pair of claims that cannot coexist, for a caller that has to
    /// say which condition refused the attempt rather than that one did.
    pub fn first_conflict<'a>(&'a self, other: &'a ClaimSet) -> Option<(&'a Claim, &'a Claim)> {
        self.claims.iter().find_map(|a| {
            other
                .claims
                .iter()
                .find(|b| !a.compatible_with(b))
                .map(|b| (a, b))
        })
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests;
