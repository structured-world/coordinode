//! Deciding a claim against authoritative state and the attempt's own writes.
//!
//! The registry answers whether two attempts can coexist. This answers the
//! other half: whether the condition an attempt validated against is still
//! true where it counts. A coherent earlier snapshot is not that proof, so
//! the evaluation reads the authoritative state at the moment it is asked and
//! applies the attempt's staged mutations on top, because a node and its
//! mandatory edge created together are one valid post-state and the
//! intermediate absence of the edge is not a violation.
//!
//! The two cardinality measures are counted from different places and neither
//! is inferred from the other. Distinct neighbours come from the adjacency
//! posting, which is a set of neighbours by construction. Edge instances come
//! from the edge-property entries, one per discriminator value, because two
//! instances to one neighbour are two identities and one neighbour. Asking
//! the posting for an instance count would answer the wrong question with a
//! plausible number.

use std::rc::Rc;

use coordinode_core::budget::{BatchedWork, BudgetStop, MemoryCharge, QueryBudget};
use coordinode_core::graph::edge::{PostingList, encode_adj_key_forward, encode_adj_key_reverse};
use coordinode_core::graph::node::NodeId;
use coordinode_core::index::derive::EntryOwner;
use coordinode_core::txn::invariant::{
    Adjacency, Claim, ClaimPredicate, ClaimScope, ClaimSet, Direction, UncoveredSource,
};

use crate::engine::core::StorageEngine;
use crate::engine::node_deltas::NodeDeltas;
use crate::engine::partition::Partition;
use crate::error::StorageResult;

pub(crate) mod edge_type;
mod implication;
pub mod sought;

pub use edge_type::{IncomingRules, definition_contradiction, identity_contradiction};

/// The attempt's own staged adjacency mutations, in the order they were
/// staged, so the evaluation sees the post-state rather than the state before
/// the attempt ran.
pub type StagedAdj<'a> = crate::engine::cardinality::StagedAdj<'a>;

/// The attempt's staged point writes, as the commit will apply them: `Some`
/// for a value written, `None` for a row deleted.
///
/// The evaluation needs them for the same reason it needs the adjacency
/// operands. A node and the edge attached to it, created by one statement,
/// are one valid post-state; reading only committed state would find the node
/// absent and call the edge dangling, refusing the most ordinary write there
/// is.
pub type StagedPoints<'a> = crate::engine::cardinality::StagedPoints<'a>;

/// Whether a claim still holds.
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// The condition holds over the whole post-state.
    Holds,
    /// The condition does not hold; the attempt must not be admitted.
    Broken,
    /// This evaluator cannot decide the claim, so nothing may be concluded
    /// from it. A caller treats it as a refusal rather than as a pass: an
    /// undecidable condition is not a satisfied one.
    Undecidable,
    /// A unique value the attempt takes is held by another node in the
    /// post-state.
    HeldBy {
        /// The node holding it.
        holder: NodeId,
        /// The values the holder has in the index.
        values: Vec<coordinode_core::graph::types::Value>,
    },
    /// Deciding the claim would read more than `limit` stored rows. Nothing
    /// is concluded either way; the same attempt may be admitted once the
    /// work needed shrinks.
    OverLimit {
        /// The most rows the decision reads.
        limit: u64,
    },
    /// A node the attempt writes breaks a rule the claim holds it to.
    Violates(LabelSchemaViolation),
    /// Stored relationships do not fit the definition of their type the
    /// attempt makes current, for the reason given.
    Contradicts(String),
}

/// Decide `claim` against the engine's authoritative state plus the attempt's
/// staged adjacency writes.
pub fn evaluate(
    engine: &StorageEngine,
    claim: &Claim,
    staged: StagedAdj<'_>,
    staged_points: StagedPoints<'_>,
    read_ts: u64,
) -> StorageResult<Verdict> {
    Evaluation::new(engine, staged, staged_points, read_ts).decide(claim)
}

/// One attempt's claims decided together, against one authoritative state.
///
/// What every claim of the attempt reads the same way is read once: the edge
/// types a destroyed node is probed under do not change between two deletions
/// of one commit, and a bulk delete would otherwise list them per node.
pub struct Evaluation<'a> {
    engine: &'a StorageEngine,
    staged: StagedAdj<'a>,
    staged_points: StagedPoints<'a>,
    /// What the attempt changes node rows by through document deltas.
    node_deltas: Option<&'a NodeDeltas>,
    /// The changes to kept cardinality counts the attempt derived.
    kept_counts: Option<&'a rustc_hash::FxHashMap<Vec<u8>, i64>>,
    /// The view the attempt's state reads are compared at.
    read_ts: u64,
    /// The first sequence number the attempt could not have seen: a write at
    /// or after it is one its reads missed. Below `read_ts` when commits were
    /// in flight under the view as it was taken.
    unseen_from: u64,
    /// The budget of the statement committing: it pays for what a decision
    /// reads, and stops the reading.
    budget: Option<&'a QueryBudget>,
    /// Every claim of the attempt, for one decided from what the others
    /// state.
    claims: Option<&'a ClaimSet>,
    /// Every edge type by name, with what pays for the list.
    edge_types: core::cell::OnceCell<(Vec<String>, Option<MemoryCharge<'a>>)>,
    /// Whether the attempt's publications close a cycle of `IMPLIES` over
    /// the definitions there are now, searched for once however many of
    /// those it read have changed.
    published_cycle: core::cell::OnceCell<Verdict>,
    /// The labels the nodes the attempt writes carry, found on first use.
    carried: core::cell::OnceCell<implication::Carried<'a>>,
}

impl<'a> Evaluation<'a> {
    /// The context of one attempt viewing the store at `read_ts`.
    pub fn new(
        engine: &'a StorageEngine,
        staged: StagedAdj<'a>,
        staged_points: StagedPoints<'a>,
        read_ts: u64,
    ) -> Self {
        Self {
            engine,
            staged,
            staged_points,
            node_deltas: None,
            kept_counts: None,
            read_ts,
            unseen_from: read_ts,
            budget: None,
            claims: None,
            edge_types: core::cell::OnceCell::new(),
            published_cycle: core::cell::OnceCell::new(),
            carried: core::cell::OnceCell::new(),
        }
    }

    /// The first sequence number the attempt could not have seen, when
    /// commits in flight under its view put it below the view.
    pub fn with_unseen_from(mut self, unseen_from: u64) -> Self {
        self.unseen_from = unseen_from.min(self.read_ts);
        self
    }

    /// The budget of the attempt: the check of a definition over the stored
    /// relationships and the owners of a unique value take their memory from
    /// it and end with it. Without one they are read against no limit.
    pub fn with_budget(mut self, budget: Option<&'a QueryBudget>) -> Self {
        self.budget = budget;
        self
    }

    /// The changes to kept cardinality counts the attempt derived from its
    /// edge effects. A bound over a covered count is decided from the count
    /// these leave; without them it is decided by enumeration, which reads
    /// the same post-state.
    pub fn with_kept_counts(mut self, kept: &'a rustc_hash::FxHashMap<Vec<u8>, i64>) -> Self {
        self.kept_counts = Some(kept);
        self
    }

    /// The node rows the attempt changes through document deltas, whose
    /// committed bytes are not their post-state.
    pub fn with_node_deltas(mut self, node_deltas: &'a NodeDeltas) -> Self {
        self.node_deltas = Some(node_deltas);
        self
    }

    /// Every claim of the attempt. Without them a search for a cycle whose
    /// definitions changed is not made again, and the claim is broken.
    pub fn with_claims(mut self, claims: &'a ClaimSet) -> Self {
        self.claims = Some(claims);
        self
    }

    /// Whether the search for a cycle that read `label`, bound to `id`, at
    /// `revision` still answers for the attempt.
    ///
    /// A definition nobody wrote since is not read again. One that was has
    /// the search made again, once for the attempt, over the definitions
    /// there are now: that a candidate came into force, or was withdrawn, is
    /// no refusal by itself. The nodes the attempt writes under the label
    /// answered to the definition it read, the candidate in it included:
    /// with any such node, a change that did more than settle that candidate
    /// refuses the attempt, as it does any writer of the label.
    fn implications_still_answered(
        &self,
        label: &str,
        id: Option<coordinode_core::schema::label_id::LabelId>,
        revision: u64,
    ) -> StorageResult<Verdict> {
        let pointer = coordinode_core::schema::definition::encode_label_current_revision_key(label);
        let binding = stored_binding(self.engine, label, &pointer)?;
        let now = binding.and_then(|b| b.live_id());
        // The first identity a name gets takes no other's place.
        if id.is_some() && now != id {
            return Ok(Verdict::Broken);
        }
        if definition_unwritten(self.engine, &pointer, binding, revision, self.unseen_from)? {
            return Ok(Verdict::Holds);
        }
        let cycle = match (self.published_cycle.get(), self.claims) {
            (Some(known), _) => known,
            (None, None) => return Ok(Verdict::Broken),
            (None, Some(claims)) => {
                let found = implication::published_cycle(
                    self.engine,
                    self.staged_points,
                    claims,
                    self.budget,
                )?;
                self.published_cycle.get_or_init(|| found)
            }
        };
        if *cycle != Verdict::Holds {
            return Ok(cycle.clone());
        }
        let Some(binding) = binding.filter(|b| b.live_id().is_some()) else {
            return Ok(Verdict::Holds);
        };
        if !self.writes_a_carrier(binding.id)? || self.only_settled(label, binding, revision)? {
            return Ok(Verdict::Holds);
        }
        Ok(Verdict::Broken)
    }

    /// Whether all that became of `label`, bound by `now`, since the attempt
    /// read its definition at `revision` is that its candidate was decided.
    fn only_settled(
        &self,
        label: &str,
        now: coordinode_core::schema::label_id::LabelBinding,
        revision: u64,
    ) -> StorageResult<bool> {
        use coordinode_core::schema::definition::{LabelSchema, encode_label_schema_key};

        if revision == 0 {
            return Ok(false);
        }
        let read_key = encode_label_schema_key(now.id, revision);
        let current_key = encode_label_schema_key(now.id, now.declared_revision());
        let (Some(read), Some(current)) = (
            self.engine.get(Partition::Schema, &read_key)?,
            self.engine.get(Partition::Schema, &current_key)?,
        ) else {
            return Ok(false);
        };
        // Rewritten in place since, the body no longer says what candidate
        // the attempt saw. Present, it is asked without reading history.
        if self
            .engine
            .written_since_snapshot(Partition::Schema, &read_key, self.unseen_from)?
        {
            return Ok(false);
        }
        let bound = LabelSchema::decode_bound(&read) + LabelSchema::decode_bound(&current);
        let _paid = self.budget.map(|b| b.reserve(bound as u64)).transpose()?;
        let decode = |body: &[u8]| {
            LabelSchema::from_msgpack(body).map_err(|e| {
                crate::error::StorageError::Serialization(format!("label schema '{label}': {e}"))
            })
        };
        Ok(decode(&current)?.only_settles(decode(&read)?))
    }

    /// Whether the attempt writes a node that carries `label`, or may once
    /// the candidates there are have been decided.
    fn writes_a_carrier(
        &self,
        label: coordinode_core::schema::label_id::LabelId,
    ) -> StorageResult<bool> {
        // What a document delta leaves of a node takes its stored record to
        // tell: any is taken for a carrier.
        if self.changes_nodes_by_deltas() {
            return Ok(true);
        }
        let carried = match self.carried.get() {
            Some(carried) => carried,
            None => {
                let found = implication::carried(self.engine, self.staged_points, self.budget)?;
                self.carried.get_or_init(|| found)
            }
        };
        Ok(carried.contains(label))
    }

    /// Whether the attempt changes a node row through a document delta.
    fn changes_nodes_by_deltas(&self) -> bool {
        self.node_deltas.is_some_and(|deltas| !deltas.is_empty())
    }

    /// Whether the labels of the nodes the attempt writes were found already,
    /// and `label` is none of them. Never looks for them itself: an attempt
    /// that had no other need to has its nodes read once, by the check asked
    /// for.
    fn known_to_write_no_carrier(&self, label: &str) -> StorageResult<bool> {
        if self.changes_nodes_by_deltas() {
            return Ok(false);
        }
        let Some(carried) = self.carried.get() else {
            return Ok(false);
        };
        Ok(current_binding(self.engine, label, self.staged_points)?
            .and_then(|b| b.live_id())
            .is_none_or(|id| !carried.contains(id)))
    }

    /// Every edge type the store knows by name, listed on first use.
    fn edge_types(&self) -> StorageResult<&[String]> {
        if let Some((types, _paid)) = self.edge_types.get() {
            return Ok(types);
        }
        let mut paid = self.budget.map(QueryBudget::empty_charge);
        let types = crate::engine::metadata::edge_type_names(self.engine, paid.as_mut())?;
        let (types, _paid) = self.edge_types.get_or_init(|| (types, paid));
        Ok(types)
    }

    /// Decide `claim` in this context.
    pub fn decide(&self, claim: &Claim) -> StorageResult<Verdict> {
        let Self {
            engine,
            staged,
            staged_points,
            node_deltas,
            read_ts,
            unseen_from,
            budget,
            ..
        } = *self;
        match (&claim.scope, &claim.predicate) {
            (
                ClaimScope::Incident {
                    node,
                    edge_type,
                    direction,
                },
                ClaimPredicate::CardinalityBound { measure, bound, .. },
            ) => {
                // A kept count is only as good as the changes derived for
                // this attempt: an evaluation that was not handed them reads
                // the scope instead.
                // A kept count is never below zero, so an attempt that adds to
                // the scope's count proves a lower bound by its own change,
                // without folding the scope's count, which on a node many
                // writers add to is a long chain of changes.
                if *bound == coordinode_core::txn::invariant::CardinalityBound::AtLeastOne
                    && let Some(kept) = self.kept_counts
                    && crate::engine::cardinality::kept_change(
                        engine, *node, edge_type, *direction, *measure, kept, budget,
                    )?
                    .is_some_and(|change| change >= 1)
                {
                    return Ok(Verdict::Holds);
                }
                let kept = match self.kept_counts {
                    Some(kept) => crate::engine::cardinality::kept_count(
                        engine, *node, edge_type, *direction, *measure, kept, budget,
                    )?,
                    None => None,
                };
                let count = match kept {
                    Some(Ok(count)) => count,
                    // A count below zero or out of range is corruption: no
                    // bound is decided from it.
                    Some(Err(_)) => return Ok(Verdict::Undecidable),
                    None => {
                        let Some(count) = crate::engine::cardinality::enumerated_count(
                            engine,
                            *node,
                            edge_type,
                            *direction,
                            staged,
                            staged_points,
                            budget,
                        )?
                        else {
                            return Ok(Verdict::Undecidable);
                        };
                        count.of(*measure)
                    }
                };
                Ok(if bound.admits(count) {
                    Verdict::Holds
                } else {
                    Verdict::Broken
                })
            }

            // A footprint: it keeps a second count of the pair out while this
            // one is derived, and asserts nothing about the pair itself.
            (ClaimScope::Pair { .. }, ClaimPredicate::PairCounted { .. }) => Ok(Verdict::Holds),

            (
                ClaimScope::Pair {
                    source,
                    target,
                    edge_type,
                },
                ClaimPredicate::PairAdjacency { observed },
            ) => pair_observation_survived(
                engine, *source, *target, edge_type, *observed, read_ts, budget,
            ),

            // A footprint, not a condition: it exists so the registry keeps an
            // erase of the pair out while this write is in flight, and there is
            // nothing about the pair this write's result depends on.
            (ClaimScope::Pair { .. }, ClaimPredicate::PairInstanceWritten) => Ok(Verdict::Holds),

            // The erase enumerated the pair's instances at its view; an
            // instance committed since is one it never removed.
            (
                ClaimScope::Pair {
                    source,
                    target,
                    edge_type,
                },
                ClaimPredicate::PairInstancesComplete,
            ) => pair_instances_unchanged(engine, *source, *target, edge_type, read_ts),

            (ClaimScope::Node(node), ClaimPredicate::EndpointAlive) => {
                endpoint_alive(engine, *node, staged_points, read_ts)
            }

            // The registry excludes the reference rights still in flight; this
            // answers for the ones that already committed. A reference committed
            // after the attempt's view is one its decision to delete never saw.
            (ClaimScope::Node(node), ClaimPredicate::EndpointDestroyed) => endpoint_unreferenced(
                engine,
                self.edge_types()?,
                *node,
                staged,
                staged_points,
                read_ts,
                budget,
            ),

            // An enumeration is proved by what it enumerated over: the attempt
            // read the whole incident set at its view, and the claim is that
            // nothing joined or left it since. A member added after the scan is
            // exactly the one the scan could not have found.
            (
                ClaimScope::Incident {
                    node,
                    edge_type,
                    direction,
                },
                ClaimPredicate::IncidentSetComplete,
            ) => incident_set_unchanged(engine, *node, edge_type, *direction, read_ts, budget),

            // The whole node: every edge type the store knows at the commit,
            // which includes one created after the attempt read, in both
            // directions.
            (ClaimScope::Node(node), ClaimPredicate::IncidentSetComplete) => {
                for edge_type in self.edge_types()? {
                    for direction in [Direction::Outgoing, Direction::Incoming] {
                        let now = incident_set_unchanged(
                            engine, *node, edge_type, direction, read_ts, budget,
                        )?;
                        if now == Verdict::Broken {
                            return Ok(Verdict::Broken);
                        }
                    }
                }
                Ok(Verdict::Holds)
            }

            // The condition was evaluated against one version of the record, so
            // any later write to it is a renewal that invalidates the condition,
            // whatever it wrote.
            (ClaimScope::Record(key), ClaimPredicate::CleanupCondition { observed_version }) => Ok(
                if engine.written_since_snapshot(
                    Partition::of_node_row(key),
                    key,
                    *observed_version,
                )? {
                    Verdict::Broken
                } else {
                    Verdict::Holds
                },
            ),

            // The registry and the write scope keep admissions in flight out;
            // this answers for those already committed, whose references and
            // upload pins are in the counts as they stand now.
            (ClaimScope::Record(key), ClaimPredicate::BlobRetired { .. }) => {
                blob_content_unheld(engine, key)
            }

            // The writes were validated under the schema the attempt read. Any
            // write to its pointer or to the revision it named since then is a
            // different schema, including a property edited in place at the
            // same revision.
            (ClaimScope::LabelSchema { label, .. }, ClaimPredicate::SchemaRead { revision }) => {
                label_schema_unchanged(engine, label, *revision, unseen_from)
            }

            // The registry keeps publications in flight out; this answers for
            // those already committed, and for candidates settled at any time.
            (
                ClaimScope::LabelSchema { label, .. },
                ClaimPredicate::ImplicationsRead { id, revision },
            ) => self.implications_still_answered(label, *id, *revision),

            // The new schema governs the nodes already stored, so every one of
            // them must satisfy it. The registry keeps writers validated under
            // the old schema out while this runs, and those that committed
            // before are in the state read here. The types linked to the label
            // by IMPLIES must agree with it too, which reads no node and so
            // is asked first.
            (
                ClaimScope::LabelSchema { label, .. },
                ClaimPredicate::SchemaActivated { revision },
            ) => match implication::agrees(engine, label, *revision, staged_points, self.budget)? {
                Verdict::Holds => label_schema_admits_stored_nodes(
                    engine,
                    label,
                    *revision,
                    staged_points,
                    self.budget,
                ),
                refused => Ok(refused),
            },

            // A footprint: it keeps a reader of the set out while the type
            // joins or leaves it.
            (ClaimScope::ImplyingTypes { .. }, ClaimPredicate::ImplicationChanged) => {
                Ok(Verdict::Holds)
            }

            // The registry keeps changes in flight out; this answers for
            // those already committed past the attempt's view.
            (ClaimScope::ImplyingTypes { label, .. }, ClaimPredicate::ImplyingTypesComplete) => {
                implication::implying_types_unchanged(engine, *label, read_ts, unseen_from)
            }

            // Relationships are stored in the shape their type's definition
            // gives them, so they stand only under the one the view showed.
            (
                ClaimScope::EdgeTypeSchema { edge_type, .. },
                ClaimPredicate::WrittenUnderDefinition,
            ) => edge_type::unchanged_since(engine, edge_type, unseen_from),

            // As for a label: the registry keeps writers under the old
            // definition out, and those that committed before are read here.
            (
                ClaimScope::EdgeTypeSchema { edge_type, .. },
                ClaimPredicate::SchemaActivated { revision },
            ) => edge_type::admits_stored(engine, edge_type, *revision, staged_points, self.budget),

            // Publishing a candidate decides nothing over the data: its proof
            // does, after the commit. The registry is what keeps writers
            // under the previous revision out while it lands. The types
            // linked to the label by IMPLIES are decided now: they need no
            // node to disagree, and the proof reads only nodes.
            (
                ClaimScope::LabelSchema { label, .. },
                ClaimPredicate::CandidatePublished { revision },
            ) => implication::agrees(engine, label, *revision, staged_points, self.budget),

            // The proof of a candidate covers what was stored when it began;
            // a node written after it is held to the candidate here, so the
            // records read are only the attempt's own.
            (ClaimScope::LabelSchema { label, .. }, ClaimPredicate::CandidateAdmits { .. })
                if self.known_to_write_no_carrier(label)? =>
            {
                Ok(Verdict::Holds)
            }
            (
                ClaimScope::LabelSchema { label, .. },
                ClaimPredicate::CandidateAdmits { revision },
            ) => candidate_admits_written_nodes(
                engine,
                label,
                *revision,
                staged_points,
                node_deltas,
                self.budget,
            ),

            // A published index answers for the value through its entries,
            // one per owner, as they stand committed now and as the attempt
            // leaves them: another owner there holds it. While the index is
            // being built, a node the build has not reached holds its value
            // without an entry, and only reading those nodes tells.
            (
                ClaimScope::UniqueValue { generation, tuple },
                ClaimPredicate::UniqueHolder {
                    node,
                    uncovered,
                    timeline,
                },
            ) => {
                let unlimited;
                let budget = match self.budget {
                    Some(budget) => budget,
                    None => {
                        unlimited = QueryBudget::new(u64::MAX);
                        &unlimited
                    }
                };
                let staged = Staged {
                    points: staged_points,
                    deltas: node_deltas,
                };
                if let Some(source) = uncovered {
                    let mut held = budget.empty_charge();
                    let mut wanted = WantedValues::default();
                    wanted.add(tuple, *node, &mut held)?;
                    let known = (&**source, timeline.as_ref());
                    return uncovered_holders(engine, wanted, known, staged, budget);
                }
                // The values reported are left to the caller, who knows
                // which it took.
                let contesting = contesting_owner(
                    engine,
                    (*generation, tuple),
                    (*node, timeline.as_ref()),
                    staged,
                    budget,
                    |_| true,
                )?;
                Ok(contesting.map_or(Verdict::Holds, |owner| Verdict::HeldBy {
                    holder: NodeId::from_raw(owner.node_id),
                    values: Vec::new(),
                }))
            }

            // A footprint: it keeps a second creation of the pattern out
            // while this one is in flight. What was committed before is
            // decided by [`sought::committed_since`].
            (ClaimScope::SoughtMatch { .. }, ClaimPredicate::FoundOrCreated) => Ok(Verdict::Holds),

            // An overlap this evaluator has no evidence for stays undecided, and
            // a caller treats that as a refusal rather than a pass.
            _ => Ok(Verdict::Undecidable),
        }
    }
}

/// An owner other than `node` holding `tuple` in the unique index generation
/// `generation` at an instant `node` does, by the value's entries as the
/// attempt leaves them (committed and not removed, or staged); `None` when
/// there is none. An owner `counts` turns down is passed over.
///
/// An entry names its owner: a node, holding the value at every instant,
/// or one version of a temporal node, holding it over the version's valid
/// time as its record in the attempt's post-state states it, and not at all
/// when that version is a deletion. Without a `timeline` every owner holds
/// it at every instant. Only the owners of this value are read, never a
/// node's whole history, and of a version only what bounds its valid time:
/// `budget` pays for that, not for the rest of the record.
pub(crate) fn contesting_owner(
    engine: &StorageEngine,
    (generation, tuple): (coordinode_core::index::identity::GenerationId, &[u8]),
    (node, timeline): (
        NodeId,
        Option<&coordinode_core::txn::invariant::OwnerTimeline>,
    ),
    staged: Staged<'_>,
    budget: &QueryBudget,
    mut counts: impl FnMut(EntryOwner) -> bool,
) -> StorageResult<Option<EntryOwner>> {
    use crate::engine::merge::project_node_charged;
    use coordinode_core::graph::node::{ValidSpan, VersionBounds, encode_temporal_node_key};
    use coordinode_core::index::encoding::{decode_entry, entry_value_prefix};
    use smallvec::SmallVec;

    let staged_points = staged.points;
    // The value's prefix, and the copies the scan makes of it: the stored
    // form and the two ends of its range.
    let prefix_bytes = coordinode_core::index::encoding::entry_value_prefix_bytes(tuple);
    let _scanning = budget.reserve(4 * prefix_bytes as u64)?;
    let start = (Partition::Idx, entry_value_prefix(generation, tuple));
    let prefix = start.1.as_slice();
    // The attempt's own entries of this value: their range of the ordered
    // buffer, not every key the attempt staged.
    let mut own_entries = staged_points
        .range::<(Partition, Vec<u8>), _>((
            core::ops::Bound::Included(&start),
            core::ops::Bound::Unbounded,
        ))
        .map(|((part, key), value)| (*part, key.as_slice(), value.is_some()))
        .take_while(|(part, key, _)| *part == Partition::Idx && key.starts_with(prefix))
        .map(|(_, key, put)| (key, put))
        .peekable();
    // Every owner of the value as the attempt leaves it, each once. A value
    // held once takes no list.
    let mut held = budget.empty_charge();
    let mut owners: SmallVec<[EntryOwner; 2]> = SmallVec::new();
    let mut add = |owners: &mut SmallVec<[EntryOwner; 2]>, (node_id, valid_from)| {
        if owners.len() == owners.capacity() {
            // The lists it moved from are paid for too, until this returns.
            let room = 2 * owners.capacity();
            held.grow((room * core::mem::size_of::<EntryOwner>()) as u64)?;
            owners.grow(room);
        }
        owners.push(EntryOwner {
            node_id,
            valid_from,
        });
        Ok::<(), BudgetStop>(())
    };
    // Both in key order, merged: an own write of a key stands for the
    // committed entry under it.
    for guard in engine.prefix_scan(Partition::Idx, prefix)? {
        budget.work(1)?;
        let (key, value) = guard.into_inner()?;
        let _row = budget.reserve((key.len() + value.len()) as u64)?;
        while let Some((own, put)) = own_entries.next_if(|(own, _)| *own < &key[..]) {
            if put && let Some(owner) = decode_entry(generation, own) {
                add(&mut owners, owner)?;
            }
        }
        let own = own_entries.next_if(|(own, _)| *own == &key[..]);
        if own.is_none_or(|(_, put)| put)
            && let Some(owner) = decode_entry(generation, &key)
        {
            add(&mut owners, owner)?;
        }
    }
    for (own, put) in own_entries {
        if put && let Some(owner) = decode_entry(generation, own) {
            add(&mut owners, owner)?;
        }
    }
    let mut others = owners.iter().filter(|o| o.node_id != node.as_raw());
    let Some(timeline) = timeline else {
        return Ok(others.find(|&&owner| counts(owner)).copied());
    };
    // Nobody to compare the times of this node's own versions with.
    if others.clone().next().is_none() {
        return Ok(None);
    }
    // The field ids bounding a version's valid time. One the claim did not
    // know, a property no record had carried when it was made, is looked
    // up in the dictionary as it stands, once: the attempt may have written
    // it since.
    let mut spans = RecordSpans {
        engine,
        known: Some(timeline),
        fields: None,
    };
    let mut span = |owner: EntryOwner| -> StorageResult<Option<ValidSpan>> {
        let Some(valid_from) = owner.valid_from else {
            return Ok(Some(ValidSpan::ALWAYS));
        };
        let row = (
            Partition::NodeHistory,
            encode_temporal_node_key(
                timeline.shard_id,
                NodeId::from_raw(owner.node_id),
                valid_from,
            ),
        );
        // The version as the attempt leaves it: staged whole or stored, under
        // the document deltas the attempt adds to it, in order.
        // A stored one is read where the tree holds it.
        let (valid_to, deleted) = spans.fields()?;
        let bounding: SmallVec<[u32; 2]> = [valid_to, deleted].into_iter().flatten().collect();
        let held_over = |bytes: Option<&[u8]>| {
            // An entry whose version is gone is no evidence of a free value:
            // it counts at every instant until repaired.
            let Some(bytes) = bytes else {
                return Ok(Some(ValidSpan::ALWAYS));
            };
            let mut read = budget.empty_charge();
            let record = project_node_charged(
                bytes,
                staged.deltas.into_iter().flat_map(|all| all.of(&row.1)),
                (&bounding, &[]),
                &mut read,
            )
            .map_err(unread_row)?;
            let bounds = VersionBounds::of(&record, valid_to, deleted);
            Ok(ValidSpan::of_version(valid_from, bounds))
        };
        match staged_points.get(&row) {
            Some(staged) => held_over(staged.as_deref()),
            None => engine.with_latest_value(row.0, &row.1, held_over)?,
        }
    };
    let own = owners.iter().filter(|o| o.node_id == node.as_raw());
    let mut times = budget.empty_charge();
    let mut taken: SmallVec<[ValidSpan; 2]> = SmallVec::new();
    let count = own.clone().count();
    if count > taken.capacity() {
        times.grow((count * core::mem::size_of::<ValidSpan>()) as u64)?;
        taken.reserve_exact(count);
    }
    for &owner in own {
        taken.extend(span(owner)?);
    }
    for &owner in others {
        if let Some(over) = span(owner)?
            && taken.iter().any(|t| t.overlaps(&over))
            && counts(owner)
        {
            return Ok(Some(owner));
        }
    }
    Ok(None)
}

/// What an attempt staged, as a unique value's owners are read from it:
/// its point writes and its document deltas.
#[derive(Clone, Copy)]
pub(crate) struct Staged<'a> {
    pub(crate) points: StagedPoints<'a>,
    pub(crate) deltas: Option<&'a NodeDeltas>,
}

/// A node taking a unique value.
pub(crate) struct Taker {
    node: NodeId,
    /// When the attempt leaves it holding the value in the index: a node at
    /// every instant, each of its versions over that version's valid time.
    over: smallvec::SmallVec<[coordinode_core::graph::node::ValidSpan; 1]>,
}

/// The unique values an attempt takes in one index generation, each keyed by
/// its encoded tuple and naming the nodes taking it: several may, over times
/// that do not meet.
#[derive(Default)]
pub(crate) struct WantedValues<'a> {
    takers: rustc_hash::FxHashMap<&'a [u8], smallvec::SmallVec<[Taker; 1]>>,
}

/// Bytes of a table's room for one more `T`: a table at most doubles as it
/// grows, is at least half of seven eighths full after it, stands beside
/// the one it moves from, and ends with a group of control bytes.
pub(in crate::engine) const fn grown_bytes<T>() -> u64 {
    4 * (core::mem::size_of::<T>() as u64 + 1) + 16
}

impl<'a> WantedValues<'a> {
    /// Add that `node` takes `tuple`, paid by `held`, which has to outlive
    /// these.
    pub(crate) fn add(
        &mut self,
        tuple: &'a [u8],
        node: NodeId,
        held: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        if !self.takers.contains_key(tuple) {
            held.grow(grown_bytes::<(&[u8], smallvec::SmallVec<[Taker; 1]>)>())?;
        }
        let takers = self.takers.entry(tuple).or_default();
        if takers.iter().any(|taker| taker.node == node) {
            return Ok(());
        }
        if !takers.is_empty() {
            held.grow(grown_bytes::<Taker>())?;
        }
        takers.push(Taker {
            node,
            over: smallvec::SmallVec::new(),
        });
        Ok(())
    }
}

/// The values an attempt takes in one index generation, with the source the
/// uncovered nodes of it are found by.
pub(crate) type WantedOf<'a> = (
    &'a UncoveredSource,
    Option<coordinode_core::txn::invariant::OwnerTimeline>,
    WantedValues<'a>,
);

/// The unique values of `claims` that index entries cannot decide, together
/// by index generation, paid by `held` before they are kept: it has to
/// outlive them.
pub(crate) fn wanted_by_generation<'a>(
    claims: &'a [Claim],
    held: &mut MemoryCharge<'_>,
) -> Result<
    rustc_hash::FxHashMap<coordinode_core::index::identity::GenerationId, WantedOf<'a>>,
    BudgetStop,
> {
    let mut groups = rustc_hash::FxHashMap::default();
    for claim in claims {
        let (
            ClaimScope::UniqueValue { generation, tuple },
            ClaimPredicate::UniqueHolder {
                node,
                uncovered: Some(source),
                timeline,
            },
        ) = (&claim.scope, &claim.predicate)
        else {
            continue;
        };
        // Asked for its entry the table already grows.
        if !groups.contains_key(generation) {
            held.grow(grown_bytes::<(
                coordinode_core::index::identity::GenerationId,
                WantedOf<'_>,
            )>())?;
        }
        let (group, _, wanted): &mut WantedOf<'a> = groups
            .entry(*generation)
            .or_insert_with(|| (&**source, *timeline, WantedValues::default()));
        // Coverage only grows, so the oldest cursor stated is a bound that
        // holds for every claim of the group (no cursor sorts first).
        if source.covered_through < group.covered_through {
            *group = &**source;
        }
        wanted.add(tuple, *node, held)?;
    }
    Ok(groups)
}

/// The verdict on the unique values `wanted` that the index entries cannot
/// decide, its generation being built or known to disagree with its records:
/// `HeldBy` a node of `source`'s label, other than the one taking the value,
/// whose post-state record holds one of them at an instant the taker does,
/// among the stored nodes after the key the build covered through and the
/// attempt's own node writes; `Holds` when none does. One read decides every
/// value of the generation, so a statement taking many values reads the
/// uncovered nodes once.
///
/// The nodes up to that key need no reading: the build committed their
/// entries, which the attempt's entry key meets as any holder's does. A node
/// the attempt changes is judged as it leaves it: a row written whole by what
/// was written, one changed by document deltas by its stored record under
/// them. A delta that leaves the value alone rewrites no entry, so an entry
/// that was lost stays lost.
///
/// Of a row only its labels, the properties the index covers and what bounds
/// its valid time are decoded, paid from `budget`. The read is bounded by
/// `source.read_limit` stored rows; past it the claim is `OverLimit`, which
/// is neither a pass nor a duplicate.
pub(crate) fn uncovered_holders(
    engine: &StorageEngine,
    wanted: WantedValues<'_>,
    (source, known): (
        &UncoveredSource,
        Option<&coordinode_core::txn::invariant::OwnerTimeline>,
    ),
    staged: Staged<'_>,
    budget: &QueryBudget,
) -> StorageResult<Verdict> {
    use coordinode_core::graph::node::encode_node_key;

    let mut search = HolderSearch::new(engine, wanted, (source, known), staged, budget)?;
    let prefix = encode_node_key(source.shard_id, NodeId::from_raw(0))[..8].to_vec();
    let start = match &source.covered_through {
        // The smallest key after the covered one.
        Some(covered) => {
            let mut start = covered.clone();
            start.push(0);
            start
        }
        None => prefix.clone(),
    };
    // Inclusive end past every node key of the shard: the keys are at most
    // 25 bytes, the prefix 8.
    let mut end = prefix.clone();
    end.extend_from_slice(&[0xFF; 32]);
    let mut read = 0u64;
    // Nodes' own records and versions of temporal nodes, each past the
    // covered key in their one key order.
    for part in NODE_ROW_PARTITIONS {
        // The rows the attempt writes whole, in the same order: what is
        // stored of them is not read, and what is written is judged below.
        let from = (part, start.clone());
        let written = staged
            .points
            .range::<(Partition, Vec<u8>), _>(&from..)
            .map(|((part, key), _)| (*part, key.as_slice()))
            .take_while(|(of, _)| *of == part)
            .map(|(_, key)| key)
            .peekable();
        let written = core::cell::RefCell::new(written);
        let judged = |key: &[u8]| {
            let mut written = written.borrow_mut();
            while written.next_if(|own| *own < key).is_some() {}
            key.starts_with(&prefix)
                && Partition::of_node_row(key) == part
                && written.peek() != Some(&key)
        };
        for guard in engine.range_scan(part, &start, &end)? {
            budget.work(1)?;
            let (key, Some(value)) = guard.into_inner_if(|key| judged(key))? else {
                continue;
            };
            if is_node_copy(&value) {
                continue;
            }
            read += 1;
            if read > source.read_limit {
                return Ok(Verdict::OverLimit {
                    limit: source.read_limit,
                });
            }
            if let Some(held) = search.held_by(&key, &value)? {
                return Ok(held);
            }
        }
    }
    for ((part, key), value) in staged.points.iter() {
        if Partition::of_node_row(key) != *part || !key.starts_with(&prefix) {
            continue;
        }
        if let Some(bytes) = value
            && let Some(held) = search.held_by(key, bytes)?
        {
            return Ok(held);
        }
    }
    Ok(Verdict::Holds)
}

/// The node a node row's key names, with the start of the version's valid
/// time when the row is one version of a temporal node: such a node holds
/// the values of each of its versions, over that version's valid time.
/// `None` for another key or another shard's.
fn node_row_of(shard_id: u16, key: &[u8]) -> Option<(NodeId, Option<i64>)> {
    use coordinode_core::graph::node::{decode_node_key, decode_temporal_node_key};
    let (shard, node, valid_from) = match decode_node_key(key) {
        Some((shard, node)) => (shard, node, None),
        None => {
            let (shard, node, valid_from) = decode_temporal_node_key(key)?;
            (shard, node, Some(valid_from))
        }
    };
    (shard == shard_id).then_some((node, valid_from))
}

/// A node row that could not be read, or the refusal of the budget to.
fn unread_row(e: crate::engine::merge::DeltaOperandError) -> crate::error::StorageError {
    use crate::engine::merge::DeltaOperandError;
    match e {
        DeltaOperandError::Budget(stop) => crate::error::StorageError::Budget(stop),
        e => crate::error::StorageError::Serialization(format!("node record: {e}")),
    }
}

/// Reads the valid time node records hold their values over.
struct RecordSpans<'e> {
    engine: &'e StorageEngine,
    /// The fields bounding a version's valid time, as the claim knows them.
    known: Option<&'e coordinode_core::txn::invariant::OwnerTimeline>,
    /// Their ids, one the claim could not know read from the dictionary:
    /// resolved once a version is met.
    fields: Option<(Option<u32>, Option<u32>)>,
}

impl RecordSpans<'_> {
    /// The valid time `record` holds its values over: every instant for a
    /// node's own record, the version's for one starting at `valid_from`;
    /// `None` for a version that is a deletion.
    fn of(
        &mut self,
        record: &coordinode_core::graph::node::NodeRecord,
        valid_from: Option<i64>,
    ) -> StorageResult<Option<coordinode_core::graph::node::ValidSpan>> {
        use coordinode_core::graph::node::{ValidSpan, VersionBounds};
        let Some(valid_from) = valid_from else {
            return Ok(Some(ValidSpan::ALWAYS));
        };
        let (valid_to, deleted) = self.fields()?;
        let bounds = VersionBounds::of(record, valid_to, deleted);
        Ok(ValidSpan::of_version(valid_from, bounds))
    }

    /// The ids of the fields holding a version's valid end and its deletion.
    fn fields(&mut self) -> StorageResult<(Option<u32>, Option<u32>)> {
        if let Some(fields) = self.fields {
            return Ok(fields);
        }
        let known = self.known.map_or((None, None), |f| (f.valid_to, f.deleted));
        let id = |known: Option<u32>, name| match known {
            Some(id) => Ok(Some(id)),
            None => crate::engine::metadata::field_id(self.engine, name),
        };
        let fields = (id(known.0, "valid_to")?, id(known.1, "__deleted__")?);
        self.fields = Some(fields);
        Ok(fields)
    }
}

/// Finds the node rows holding one of the values an attempt takes against
/// the node taking it.
struct HolderSearch<'e> {
    wanted: WantedValues<'e>,
    source: &'e UncoveredSource,
    staged: Staged<'e>,
    closures: Closures<'e>,
    spans: RecordSpans<'e>,
    /// What is read of a row: the fields and names of the properties the
    /// index covers, and once a version is met the fields bounding it.
    fields: Vec<u32>,
    names: Vec<&'e str>,
    /// The nodes the attempt writes. One of them takes a value only over the
    /// times its rows leave it holding it; any other over every instant.
    written: rustc_hash::FxHashSet<NodeId>,
    /// Pays for what the search keeps.
    held: MemoryCharge<'e>,
    budget: &'e QueryBudget,
}

/// What a node row holds in the index: the values, their tuples, and over
/// which time.
struct RowValues {
    values: Vec<coordinode_core::graph::types::Value>,
    tuples: Vec<Vec<u8>>,
    over: coordinode_core::graph::node::ValidSpan,
}

impl<'e> HolderSearch<'e> {
    fn new(
        engine: &'e StorageEngine,
        wanted: WantedValues<'e>,
        (source, known): (
            &'e UncoveredSource,
            Option<&'e coordinode_core::txn::invariant::OwnerTimeline>,
        ),
        staged: Staged<'e>,
        budget: &'e QueryBudget,
    ) -> StorageResult<Self> {
        let index = &source.interpretation;
        let covered = || {
            let filter = index.filter.as_ref().map(|filter| filter.property());
            index.properties.iter().chain(filter)
        };
        // Beside the properties, the two fields that bound a version.
        let room = covered().count() + 2;
        let mut held = budget.empty_charge();
        held.grow((room * (core::mem::size_of::<u32>() + core::mem::size_of::<&str>())) as u64)?;
        let mut fields = Vec::with_capacity(room);
        fields.extend(covered().filter_map(|property| property.field));
        let mut names = Vec::with_capacity(room);
        names.extend(covered().map(|property| property.name.as_str()));
        let mut search = Self {
            wanted,
            source,
            staged,
            closures: Closures::new(engine, staged.points, Some(budget)),
            spans: RecordSpans {
                engine,
                known,
                fields: None,
            },
            fields,
            names,
            written: rustc_hash::FxHashSet::default(),
            held,
            budget,
        };
        for ((part, key), value) in staged.points.iter() {
            if is_node_row(*part, key) {
                budget.work(1)?;
                search.take(key, value.as_deref())?;
            }
        }
        // The rows changed by deltas alone, each once.
        let mut last: Option<&[u8]> = None;
        for (key, _) in staged.deltas.into_iter().flat_map(NodeDeltas::iter) {
            if last.replace(key) == Some(key) {
                continue;
            }
            budget.work(1)?;
            let part = Partition::of_node_row(key);
            if !staged.points.contains_key(&(part, key.to_vec())) {
                engine.with_latest_value(part, key, |stored| {
                    search.take(key, stored.filter(|bytes| !is_node_copy(bytes)))
                })??;
            }
        }
        Ok(search)
    }

    /// Note which of the wanted values the attempt leaves its own node row
    /// `key` holding, as `bytes` under its deltas, and when.
    fn take(&mut self, key: &[u8], bytes: Option<&[u8]>) -> StorageResult<()> {
        let Some((taker, valid_from)) = node_row_of(self.source.shard_id, key) else {
            return Ok(());
        };
        if !self.written.contains(&taker) {
            self.held.grow(grown_bytes::<NodeId>())?;
            self.written.insert(taker);
        }
        let Some(bytes) = bytes else {
            return Ok(());
        };
        let mut read = self.budget.empty_charge();
        let Some(row) = self.row_values(key, bytes, valid_from, &mut read)? else {
            return Ok(());
        };
        for tuple in &row.tuples {
            let Some(takers) = self.wanted.takers.get_mut(tuple.as_slice()) else {
                continue;
            };
            for own in takers.iter_mut().filter(|own| own.node == taker) {
                if !own.over.is_empty() {
                    self.held
                        .grow(grown_bytes::<coordinode_core::graph::node::ValidSpan>())?;
                }
                own.over.push(row.over);
            }
        }
        Ok(())
    }

    /// What the row `key`, `bytes` under the deltas the attempt adds to it,
    /// holds in the index; `None` for one without its label, for one the
    /// index leaves out and for a version that is a deletion. `read` pays for
    /// it.
    fn row_values(
        &mut self,
        key: &[u8],
        bytes: &[u8],
        valid_from: Option<i64>,
        read: &mut MemoryCharge<'_>,
    ) -> StorageResult<Option<RowValues>> {
        // The index covers every node carrying its label, in any role: its
        // type, implied by its type, or auxiliary.
        let labels = crate::engine::merge::node_labels_charged(bytes, read).map_err(unread_row)?;
        if !self.closures.carries_named(&labels, &self.source.label)? {
            return Ok(None);
        }
        if valid_from.is_some() && self.spans.fields.is_none() {
            let (valid_to, deleted) = self.spans.fields()?;
            self.fields
                .extend([valid_to, deleted].into_iter().flatten());
        }
        let record = crate::engine::merge::project_node_charged(
            bytes,
            self.staged.deltas.into_iter().flat_map(|all| all.of(key)),
            (&self.fields, &self.names),
            read,
        )
        .map_err(unread_row)?;
        let Some(over) = self.spans.of(&record, valid_from)? else {
            return Ok(None);
        };
        // The values are copies of the record's.
        read.grow(record.held_bytes())?;
        let Some(values) = self.source.interpretation.record_membership(&record) else {
            return Ok(None);
        };
        let tuples = coordinode_core::index::derive::tuples_held::<crate::error::StorageError>(
            &values, read,
        )?;
        Ok(Some(RowValues {
            values,
            tuples,
            over,
        }))
    }

    /// `HeldBy` the node of row `key` when it holds a wanted value against
    /// a node taking it.
    fn held_by(&mut self, key: &[u8], bytes: &[u8]) -> StorageResult<Option<Verdict>> {
        let Some((holder, valid_from)) = node_row_of(self.source.shard_id, key) else {
            return Ok(None);
        };
        let mut read = self.budget.empty_charge();
        let Some(row) = self.row_values(key, bytes, valid_from, &mut read)? else {
            return Ok(None);
        };
        // A node taking a value it already holds holds it still; another
        // holds it against the taker only where their times meet.
        let meets = |taker: &Taker| {
            taker.node != holder
                && if self.written.contains(&taker.node) {
                    taker.over.iter().any(|span| span.overlaps(&row.over))
                } else {
                    true
                }
        };
        let conflicts = row.tuples.iter().any(|tuple| {
            let takers = self.wanted.takers.get(tuple.as_slice());
            takers.is_some_and(|takers| takers.iter().any(meets))
        });
        Ok(conflicts.then_some(Verdict::HeldBy {
            holder,
            values: row.values,
        }))
    }
}

/// Whether the incident set is still the one the attempt enumerated.
///
/// A scan that decides what to delete, redirect or move is only as good as
/// its completeness, and completeness is not preserved by reading rows: a
/// member that arrives after the scan passed is invisible to it and to
/// first-committer-wins alike, because the two write different keys.
///
/// Any change to the set breaks it, in either direction. A member that left
/// matters as much as one that joined: an enumeration that carries a row
/// which no longer exists is describing a different operation than the one
/// being committed.
fn incident_set_unchanged(
    engine: &StorageEngine,
    node: NodeId,
    edge_type: &str,
    direction: Direction,
    read_ts: u64,
    budget: Option<&QueryBudget>,
) -> StorageResult<Verdict> {
    let key = match direction {
        Direction::Outgoing => encode_adj_key_forward(edge_type, node),
        Direction::Incoming => encode_adj_key_reverse(edge_type, node),
    };
    let (_before_paid, before) =
        engine.with_snapshot_value(&read_ts, Partition::Adj, &key, |stored| {
            posting(&key, stored, budget)
        })??;
    let (_now_paid, now) = committed_posting(engine, &key, budget)?;

    Ok(if before.as_slice() == now.as_slice() {
        Verdict::Holds
    } else {
        Verdict::Broken
    })
}

/// Whether `label`'s schema is still the one an attempt read at `revision`,
/// `unseen_from` being the first sequence number it could not have seen.
///
/// Decided from the current state: the pointer must name `revision` now
/// (be absent for `0`), and neither it nor that revision's body may have been
/// written since. Only keys present now are asked "written since", which
/// reads no history, so a view below the retention horizon decides as well.
fn label_schema_unchanged(
    engine: &StorageEngine,
    label: &str,
    revision: u64,
    unseen_from: u64,
) -> StorageResult<Verdict> {
    let pointer = coordinode_core::schema::definition::encode_label_current_revision_key(label);
    let binding = stored_binding(engine, label, &pointer)?;
    Ok(
        if definition_unwritten(engine, &pointer, binding, revision, unseen_from)? {
            Verdict::Holds
        } else {
            Verdict::Broken
        },
    )
}

/// The binding of label `name`, stored at `pointer`, as committed now.
fn stored_binding(
    engine: &StorageEngine,
    name: &str,
    pointer: &[u8],
) -> StorageResult<Option<coordinode_core::schema::label_id::LabelBinding>> {
    engine
        .get(Partition::Schema, pointer)?
        .map(|bytes| decode_binding(name, &bytes))
        .transpose()
}

/// [`label_schema_unchanged`] for the label whose binding is stored at
/// `pointer`, given what that is now.
fn definition_unwritten(
    engine: &StorageEngine,
    pointer: &[u8],
    binding: Option<coordinode_core::schema::label_id::LabelBinding>,
    revision: u64,
    unseen_from: u64,
) -> StorageResult<bool> {
    use coordinode_core::schema::definition::encode_label_schema_key;

    // No definition now (no binding, or one without a definition): the read
    // stands only if it saw none either.
    let named = binding.map_or(0, |b| b.declared_revision());
    if named != revision {
        return Ok(false);
    }
    let Some(binding) = binding.filter(|_| revision != 0) else {
        return Ok(true);
    };
    // The binding names the same revision; a rewrite of it or of the body
    // in place since the view is still a different schema. The body of the
    // revision the binding names is present, so neither probe reads history.
    let body = encode_label_schema_key(binding.id, revision);
    Ok(
        !engine.written_since_snapshot(Partition::Schema, pointer, unseen_from)?
            && !engine.written_since_snapshot(Partition::Schema, &body, unseen_from)?,
    )
}

/// The binding of label `name` from its stored bytes.
fn decode_binding(
    name: &str,
    bytes: &[u8],
) -> StorageResult<coordinode_core::schema::label_id::LabelBinding> {
    coordinode_core::schema::label_id::LabelBinding::decode(bytes).ok_or_else(|| {
        crate::error::StorageError::Serialization(format!(
            "label binding '{name}': {} bytes",
            bytes.len()
        ))
    })
}

/// A Schema record as an attempt leaves it, read where it is held.
pub(crate) enum SchemaRecord<'s> {
    Staged(&'s [u8]),
    Stored(bytes::Bytes),
}

impl core::ops::Deref for SchemaRecord<'_> {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Staged(bytes) => bytes,
            Self::Stored(bytes) => bytes,
        }
    }
}

/// A Schema record as the attempt leaves it: its own staged write over the
/// stored one.
pub(crate) fn staged_schema_read<'s>(
    engine: &StorageEngine,
    staged_points: StagedPoints<'s>,
    key: Vec<u8>,
) -> StorageResult<Option<SchemaRecord<'s>>> {
    let at = (Partition::Schema, key);
    match staged_points.get(&at) {
        Some(value) => Ok(value.as_deref().map(SchemaRecord::Staged)),
        None => Ok(engine.get(at.0, &at.1)?.map(SchemaRecord::Stored)),
    }
}

/// The identity record of label `id`, holding its name: every label a node
/// stores has one.
fn identity_record<'s>(
    engine: &StorageEngine,
    staged_points: StagedPoints<'s>,
    id: coordinode_core::schema::label_id::LabelId,
) -> StorageResult<SchemaRecord<'s>> {
    let key = coordinode_core::schema::label_id::label_id_key(id).to_vec();
    staged_schema_read(engine, staged_points, key)?.ok_or_else(|| {
        crate::error::StorageError::Serialization(format!("label {id} has no identity record"))
    })
}

/// The name in `record`, the [`identity_record`] of label `id`.
fn identity_name(
    id: coordinode_core::schema::label_id::LabelId,
    record: &[u8],
) -> StorageResult<&str> {
    core::str::from_utf8(record)
        .map_err(|e| crate::error::StorageError::Serialization(format!("name of label {id}: {e}")))
}

/// The binding of label `name` as the attempt leaves it.
pub(crate) fn current_binding(
    engine: &StorageEngine,
    name: &str,
    staged_points: StagedPoints<'_>,
) -> StorageResult<Option<coordinode_core::schema::label_id::LabelBinding>> {
    let key = coordinode_core::schema::definition::encode_label_current_revision_key(name);
    staged_schema_read(engine, staged_points, key)?
        .map(|bytes| decode_binding(name, &bytes))
        .transpose()
}

/// Take `bytes` from `budget`, when there is one, for as long as the charge
/// is kept.
fn paid(budget: Option<&QueryBudget>, bytes: usize) -> StorageResult<Option<MemoryCharge<'_>>> {
    Ok(budget.map(|b| b.reserve(bytes as u64)).transpose()?)
}

/// Make room in `list` for one more: one place at first, then as many again
/// as it has. Under a budget `paid` grows by the whole new room before it is
/// taken, since a list that moves holds both rooms at once.
pub(in crate::engine) fn make_room<T>(
    list: &mut Vec<T>,
    paid: &mut Option<MemoryCharge<'_>>,
) -> StorageResult<()> {
    let Some(paid) = paid else {
        return Ok(());
    };
    let places = list.capacity();
    if list.len() < places {
        return Ok(());
    }
    let more = places.max(1);
    paid.grow(((places + more) * size_of::<T>()) as u64)?;
    list.reserve_exact(more);
    paid.shrink((places * size_of::<T>()) as u64);
    Ok(())
}

/// A decoded label definition, and what pays for it while it is held.
struct LabelDefinition<'b> {
    schema: coordinode_core::schema::definition::LabelSchema,
    paid: Option<MemoryCharge<'b>>,
}

impl core::ops::Deref for LabelDefinition<'_> {
    type Target = coordinode_core::schema::definition::LabelSchema;

    fn deref(&self) -> &Self::Target {
        &self.schema
    }
}

impl<'b> LabelDefinition<'b> {
    /// The definition of `label` encoded in `body`, paid for before it is
    /// decoded and kept at what it holds.
    fn decode(label: &str, body: &[u8], budget: Option<&'b QueryBudget>) -> StorageResult<Self> {
        use coordinode_core::schema::definition::LabelSchema;

        let bound = LabelSchema::decode_bound(body);
        let mut paid = paid(budget, bound)?;
        let schema = LabelSchema::from_msgpack(body).map_err(|e| {
            crate::error::StorageError::Serialization(format!("label schema '{label}': {e}"))
        })?;
        if let Some(paid) = &mut paid {
            // What is decoded holds no more than the decoding took.
            paid.shrink(bound as u64 - schema.held_bytes());
        }
        Ok(Self { schema, paid })
    }
}

/// The definition of `label` at `revision`, as the attempt leaves it; `None`
/// when the label has no identity or the revision is stored nowhere. `budget`
/// pays for it.
fn label_body<'b>(
    engine: &StorageEngine,
    label: &str,
    revision: u64,
    staged_points: StagedPoints<'_>,
    budget: Option<&'b QueryBudget>,
) -> StorageResult<Option<LabelDefinition<'b>>> {
    use coordinode_core::schema::definition::encode_label_schema_key;

    let Some(binding) = current_binding(engine, label, staged_points)? else {
        return Ok(None);
    };
    let key = encode_label_schema_key(binding.id, revision);
    staged_schema_read(engine, staged_points, key)?
        .map(|body| LabelDefinition::decode(label, &body, budget))
        .transpose()
}

/// What the definition of `label` encoded in `body` implies, its candidate in
/// force when `candidate`, and what pays for the names. Nothing else of the
/// definition is decoded.
fn implication_facts<'b>(
    label: &str,
    body: &[u8],
    candidate: bool,
    budget: Option<&'b QueryBudget>,
) -> StorageResult<(
    coordinode_core::schema::definition::ImplicationFacts,
    Option<MemoryCharge<'b>>,
)> {
    use coordinode_core::schema::definition::LabelSchema;

    let undecodable = |e| {
        crate::error::StorageError::Serialization(format!("what label '{label}' implies: {e:?}"))
    };
    let bound = LabelSchema::implication_facts_bound(body).map_err(undecodable)?;
    let paid = paid(budget, bound)?;
    let facts =
        LabelSchema::implication_facts_from_msgpack(body, candidate).map_err(undecodable)?;
    Ok((facts, paid))
}

/// Whether every stored node carrying `label` satisfies the schema the
/// attempt activates at `revision`: its kind, the whole definition for the
/// nodes it types and the explicit constraints for the others.
///
/// The attempt's own staged node writes are part of the post-state and
/// replace what is stored under the same key.
fn label_schema_admits_stored_nodes(
    engine: &StorageEngine,
    label: &str,
    revision: u64,
    staged_points: StagedPoints<'_>,
    budget: Option<&QueryBudget>,
) -> StorageResult<Verdict> {
    // Removing the schema admits everything.
    if revision == 0 {
        return Ok(Verdict::Holds);
    }
    let Some(schema) = label_body(engine, label, revision, staged_points, budget)? else {
        // An activation of a revision that is nowhere describes nothing the
        // nodes could be checked against.
        return Ok(Verdict::Undecidable);
    };
    // The kind binds the stored nodes as the properties do: none may have an
    // auxiliary label as its type. A type that has stored nodes cannot come
    // to imply labels either: their lookup postings and index entries would
    // be missing until reconciled, which only an ALTER of the implication
    // performs. Nor can the nodes of a type implying it come to carry more
    // through it, which a name implied before it was declared would let them.
    // Checked here, at the commit, so a writer storing a node of such a type
    // while the declaration was prepared is seen. A revision keeping the
    // implication in force changes nobody's membership.
    let implies_other = changes_implication(engine, &schema, budget)?;
    if (schema.is_auxiliary() || implies_other)
        && let Some(binding) = current_binding(engine, label, staged_points)?
        && let Some(id) = binding.live_id()
    {
        let unlimited = QueryBudget::new(u64::MAX);
        let spending = budget.unwrap_or(&unlimited);
        let mut paid = spending.empty_charge();
        let mut types = if implies_other {
            implication::types_gaining_labels(engine, id, staged_points, spending, &mut paid)?
        } else {
            Vec::new()
        };
        types.push(id);
        types.sort_unstable();
        if first_node_typed_by(engine, &types, staged_points, budget)?.is_some() {
            return Ok(Verdict::Broken);
        }
    }
    Ok(
        match first_label_schema_violation(engine, &schema, staged_points, budget)? {
            None => Verdict::Holds,
            Some(_) => Verdict::Broken,
        },
    )
}

/// Whether `schema` makes its label imply other labels than the revision in
/// force before the attempt does: none for a label not declared yet.
fn changes_implication(
    engine: &StorageEngine,
    schema: &coordinode_core::schema::definition::LabelSchema,
    budget: Option<&QueryBudget>,
) -> StorageResult<bool> {
    use coordinode_core::schema::definition::encode_label_schema_key;

    let nothing_staged = crate::engine::transaction::WriteBuffer::new();
    let in_force = match current_binding(engine, &schema.name, &nothing_staged)?
        .filter(|binding| binding.declared_revision() != 0)
    {
        Some(binding) => {
            let key = encode_label_schema_key(binding.id, binding.declared_revision());
            staged_schema_read(engine, &nothing_staged, key)?
        }
        None => None,
    };
    let Some(in_force) = in_force else {
        return Ok(!schema.implies().is_empty());
    };
    // Kept with what pays for it, which goes after it.
    let before = implication_facts(&schema.name, &in_force, false, budget)?;
    // A definition keeps the labels it implies sorted.
    Ok(before.0.implies != schema.implies())
}

/// What each type met implies, under the definitions an attempt leaves (its
/// own staged schema writes over the stored ones), compiled once per type,
/// with the label identities it met: a judgement over many records reads no
/// definition per record.
pub(crate) struct Closures<'e> {
    engine: &'e StorageEngine,
    staged_points: StagedPoints<'e>,
    implied: coordinode_core::schema::labels::ImpliedCache,
    ids: rustc_hash::FxHashMap<String, Option<coordinode_core::schema::label_id::LabelId>>,
    /// Whether a label's candidate, when it has one, answers for it instead
    /// of the facts in force.
    candidates: bool,
    budget: Option<&'e QueryBudget>,
    /// Pays for what is kept of the labels met.
    paid: Option<MemoryCharge<'e>>,
}

/// What a label a type implies takes at most while that is compiled: a place
/// in the list of its facts, and one each in the queue and in the answer,
/// which grow by doubling with the one outgrown beside them.
const PER_IMPLIED: usize = 7 * size_of::<coordinode_core::schema::label_id::LabelId>();

impl<'e> Closures<'e> {
    /// `budget` pays for everything read of the catalog.
    pub(crate) fn new(
        engine: &'e StorageEngine,
        staged_points: StagedPoints<'e>,
        budget: Option<&'e QueryBudget>,
    ) -> Self {
        Self {
            engine,
            staged_points,
            implied: coordinode_core::schema::labels::ImpliedCache::default(),
            ids: rustc_hash::FxHashMap::default(),
            candidates: false,
            budget,
            paid: budget.map(QueryBudget::empty_charge),
        }
    }

    /// [`Self::new`] under the catalog the published candidates would leave:
    /// what each type implies once its candidate is put in force.
    fn of_candidates(
        engine: &'e StorageEngine,
        staged_points: StagedPoints<'e>,
        budget: Option<&'e QueryBudget>,
    ) -> Self {
        Self {
            candidates: true,
            ..Self::new(engine, staged_points, budget)
        }
    }

    /// Pay for `bytes` more of what is kept.
    fn keep(&mut self, bytes: u64) -> StorageResult<()> {
        if let Some(paid) = &mut self.paid {
            paid.grow(bytes)?;
        }
        Ok(())
    }

    /// The identity label `name` is bound to now; `None` when it has none,
    /// which no stored node can carry.
    pub(crate) fn label_id(
        &mut self,
        name: &str,
    ) -> StorageResult<Option<coordinode_core::schema::label_id::LabelId>> {
        if let Some(id) = self.ids.get(name) {
            return Ok(*id);
        }
        let id = current_binding(self.engine, name, self.staged_points)?.and_then(|b| b.live_id());
        self.keep(
            grown_bytes::<(String, Option<coordinode_core::schema::label_id::LabelId>)>()
                + name.len() as u64,
        )?;
        self.ids.insert(name.to_string(), id);
        Ok(id)
    }

    /// Compile into `implied` what type `primary` implies, unless it is there.
    fn compile_into(
        &mut self,
        implied: &mut coordinode_core::schema::labels::ImpliedCache,
        primary: coordinode_core::schema::label_id::LabelId,
    ) -> StorageResult<()> {
        use coordinode_core::schema::label_id::LabelId;
        use coordinode_core::schema::labels::ImpliedLabels;

        if implied.implied(primary).is_some() {
            return Ok(());
        }
        self.keep(grown_bytes::<(LabelId, ImpliedLabels)>())?;
        let mut compiling = self.budget.map(QueryBudget::empty_charge);
        let mut walked = self.budget.map(BatchedWork::new);
        implied
            .compile(
                primary,
                |id| self.facts(id, &mut compiling),
                |units| Ok(walked.as_mut().map_or(Ok(()), |walked| walked.add(units))?),
            )?
            .map_err(|e| {
                crate::error::StorageError::Serialization(format!(
                    "labels imply one another in a cycle: {e:?}"
                ))
            })?;
        if let Some(walked) = walked {
            walked.hand_over()?;
        }
        // The answer was paid for as it was compiled: what it takes stays
        // paid, the rest is given back.
        if let (Some(compiling), Some(paid)) = (&mut compiling, &mut self.paid) {
            let kept = implied
                .implied(primary)
                .map_or(0, |labels| size_of_val(labels.as_slice()));
            compiling.transfer(kept as u64, paid).map_err(|e| {
                crate::error::StorageError::Serialization(format!(
                    "what label {primary} implies was not paid for: {e}"
                ))
            })?;
        }
        Ok(())
    }

    /// What type `primary` implies, compiled on first use.
    pub(crate) fn implied(
        &mut self,
        primary: coordinode_core::schema::label_id::LabelId,
    ) -> StorageResult<&coordinode_core::schema::labels::ImpliedLabels> {
        let mut implied = core::mem::take(&mut self.implied);
        let compiled = self.compile_into(&mut implied, primary);
        self.implied = implied;
        compiled?;
        self.compiled(primary)
    }

    /// What type `primary` implies, compiled before.
    fn compiled(
        &self,
        primary: coordinode_core::schema::label_id::LabelId,
    ) -> StorageResult<&coordinode_core::schema::labels::ImpliedLabels> {
        self.implied.implied(primary).ok_or_else(|| {
            crate::error::StorageError::Serialization(format!(
                "what label {primary} implies was not compiled"
            ))
        })
    }

    /// What the catalog the attempt leaves says about label `id`: the
    /// definition its name is bound to while that binding is still `id`, and
    /// nothing (a FLEXIBLE type) for an identity without one. `compiling`
    /// pays for what compiling takes of them.
    fn facts(
        &mut self,
        id: coordinode_core::schema::label_id::LabelId,
        compiling: &mut Option<MemoryCharge<'_>>,
    ) -> StorageResult<coordinode_core::schema::labels::LabelFacts> {
        use coordinode_core::schema::definition::encode_label_schema_key;
        use coordinode_core::schema::labels::LabelFacts;

        let record = identity_record(self.engine, self.staged_points, id)?;
        let name = identity_name(id, &record)?;
        let Some(binding) = current_binding(self.engine, name, self.staged_points)?
            .filter(|b| b.live_id() == Some(id) && b.declared_revision() != 0)
        else {
            return Ok(LabelFacts::default());
        };
        let key = encode_label_schema_key(id, binding.declared_revision());
        let Some(body) = staged_schema_read(self.engine, self.staged_points, key)? else {
            return Ok(LabelFacts::default());
        };
        // Kept with what pays for it, which goes after it.
        let read = implication_facts(name, &body, self.candidates, self.budget)?;
        let declared = &read.0;
        let count = declared.implies.len();
        if let Some(compiling) = compiling
            && count > 0
        {
            // One more for the room the answer starts with.
            compiling.grow(((count + 1) * PER_IMPLIED) as u64)?;
        }
        let mut implies = Vec::with_capacity(count);
        let mut bound = self.budget.map(BatchedWork::new);
        for implied in &declared.implies {
            if let Some(bound) = &mut bound {
                bound.add(1)?;
            }
            let Some(implied_id) = self.label_id(implied)? else {
                return Err(crate::error::StorageError::Serialization(format!(
                    ":{name} implies :{implied}, which has no identity"
                )));
            };
            implies.push(implied_id);
        }
        if let Some(bound) = bound {
            bound.hand_over()?;
        }
        Ok(LabelFacts {
            kind: declared.kind,
            implies: implies.into(),
        })
    }

    /// The name label `id` was allocated for. A stored record names only
    /// allocated labels, so an id without a record is damage.
    pub(crate) fn name_of(
        &self,
        id: coordinode_core::schema::label_id::LabelId,
    ) -> StorageResult<String> {
        let record = identity_record(self.engine, self.staged_points, id)?;
        identity_name(id, &record).map(str::to_string)
    }

    /// Whether a node storing `stored` carries `label`: stored, or implied
    /// by its type.
    fn carries(
        &mut self,
        stored: &[coordinode_core::schema::label_id::LabelId],
        label: coordinode_core::schema::label_id::LabelId,
    ) -> StorageResult<bool> {
        if stored.contains(&label) {
            return Ok(true);
        }
        match stored.first() {
            Some(primary) => Ok(self.implied(*primary)?.contains(label)),
            None => Ok(false),
        }
    }

    /// [`Self::carries`] for a label named `label`; a label without an
    /// identity is carried by no node.
    fn carries_named(
        &mut self,
        stored: &[coordinode_core::schema::label_id::LabelId],
        label: &str,
    ) -> StorageResult<bool> {
        match self.label_id(label)? {
            Some(id) => self.carries(stored, id),
            None => Ok(false),
        }
    }
}

/// The labels `schema`'s candidate makes its type imply that the facts in
/// force do not, each with explicit constraints a node carrying it must
/// meet: the definitions its carriers answer to once the candidate is put in
/// force. Empty for a schema without a candidate or one leaving the
/// implication as it is.
fn newly_implied<'b>(
    engine: &StorageEngine,
    schema: &coordinode_core::schema::definition::LabelSchema,
    staged_points: StagedPoints<'_>,
    budget: Option<&'b QueryBudget>,
) -> StorageResult<Gained<'b>> {
    let mut gained = Gained {
        labels: Vec::new(),
        paid: budget.map(QueryBudget::empty_charge),
    };
    if !schema.candidate_changes_implies() {
        return Ok(gained);
    }
    let mut in_force = Closures::new(engine, staged_points, budget);
    let Some(id) = in_force.label_id(&schema.name)? else {
        return Ok(gained);
    };
    let before = in_force.implied(id)?;
    let mut proposed = Closures::of_candidates(engine, staged_points, budget);
    for &label in proposed.implied(id)?.as_slice() {
        if before.contains(label) {
            continue;
        }
        let record = identity_record(engine, staged_points, label)?;
        let name = identity_name(label, &record)?;
        // An undeclared label is a FLEXIBLE type with nothing to refuse.
        let Some(binding) = current_binding(engine, name, staged_points)?
            .filter(|b| b.live_id() == Some(label) && b.declared_revision() != 0)
        else {
            continue;
        };
        let revision = binding.declared_revision();
        let Some(implied) = label_body(engine, name, revision, staged_points, budget)? else {
            continue;
        };
        if implied.constraints().iter().any(|c| c.checks_each_node()) {
            make_room(&mut gained.labels, &mut gained.paid)?;
            gained.labels.push(implied);
        }
    }
    Ok(gained)
}

/// The definitions of the labels a type comes to imply, and what pays for the
/// list of them.
struct Gained<'b> {
    labels: Vec<LabelDefinition<'b>>,
    paid: Option<MemoryCharge<'b>>,
}

/// What a node carrying a type breaks among the explicit constraints of the
/// labels `gained` its type comes to imply, named by the label.
fn gained_violation(
    gained: &Gained<'_>,
    record: &coordinode_core::graph::node::NodeRecord,
    names: &FieldNames<'_>,
) -> StorageResult<Option<String>> {
    for implied in &gained.labels {
        if let Some(why) = carrier_violation(implied, record, false, names)? {
            return Ok(Some(format!("as a member of :{}: {why}", implied.name)));
        }
    }
    Ok(None)
}

/// The names of the properties of the records judged, each read once from the
/// dictionary as a record holding it is met.
struct FieldNames<'e> {
    engine: &'e StorageEngine,
    known: rustc_hash::FxHashMap<u32, Rc<str>>,
    /// The ids of the known names. Hashed against chosen names: a user names
    /// the properties.
    // no-std: hashbrown::HashMap
    ids: std::collections::HashMap<Rc<str>, u32>,
    budget: Option<&'e QueryBudget>,
    /// Pays for the names.
    paid: Option<MemoryCharge<'e>>,
}

impl<'e> FieldNames<'e> {
    fn new(engine: &'e StorageEngine, budget: Option<&'e QueryBudget>) -> Self {
        Self {
            engine,
            known: rustc_hash::FxHashMap::default(),
            ids: std::collections::HashMap::new(),
            budget,
            paid: budget.map(QueryBudget::empty_charge),
        }
    }

    /// Read the names of the properties of `record` not met before.
    ///
    /// # Errors
    ///
    /// A property stored under an id no name is bound to: what the record
    /// holds is not known, so nothing is judged by it.
    fn learn(&mut self, record: &coordinode_core::graph::node::NodeRecord) -> StorageResult<()> {
        /// The two counts an [`Rc`] keeps beside its value.
        const SHARED: u64 = 2 * size_of::<usize>() as u64;

        for &id in record.props.keys() {
            if self.known.contains_key(&id) {
                continue;
            }
            let bytes = field_name_record(self.engine, id)?;
            let name = field_name(id, &bytes)?;
            if let Some(paid) = &mut self.paid {
                paid.grow(
                    grown_bytes::<(u32, Rc<str>)>()
                        + grown_bytes::<(Rc<str>, u32)>()
                        + SHARED
                        + name.len() as u64,
                )?;
            }
            let name: Rc<str> = name.into();
            self.known.insert(id, Rc::clone(&name));
            self.ids.insert(name, id);
        }
        Ok(())
    }

    /// The name of property `id` of a record learned.
    fn of(&self, id: u32) -> StorageResult<&str> {
        let name = self.known.get(&id);
        Ok(name.ok_or(coordinode_core::graph::intern::DictionaryError::Unbound(id))?)
    }

    /// The id `name` is stored under in the records learned; `None` when none
    /// of them holds a property of that name under an id.
    fn id_of(&self, name: &str) -> Option<u32> {
        self.ids.get(name).copied()
    }
}

/// The record naming the property `id` of a stored record.
fn field_name_record(engine: &StorageEngine, id: u32) -> StorageResult<bytes::Bytes> {
    use coordinode_core::graph::intern::{DictionaryError, field_id_key};

    let record = engine.get(Partition::Schema, &field_id_key(id))?;
    // The property is stored: without its name the record cannot be read.
    Ok(record.ok_or(DictionaryError::Unbound(id))?)
}

/// The name a [`field_name_record`] of `id` holds.
fn field_name(id: u32, record: &[u8]) -> StorageResult<&str> {
    core::str::from_utf8(record).map_err(|_| {
        coordinode_core::graph::intern::DictionaryError::Malformed(format!(
            "the binding record of id {id} is not UTF-8"
        ))
        .into()
    })
}

/// Bytes of a node row that count as one unit of work beside the row itself.
const ROW_WORK_BYTES: u64 = 1024;

/// Count one element visited by a pass over node rows, whether or not it
/// turns out to be a row the pass reads.
pub(in crate::engine) fn count_visited(visited: &mut Option<BatchedWork<'_>>) -> StorageResult<()> {
    if let Some(visited) = visited {
        visited.add(1)?;
    }
    Ok(())
}

/// Count the reading of the row `bytes`, beside its visit.
fn count_read(visited: &mut Option<BatchedWork<'_>>, bytes: &[u8]) -> StorageResult<()> {
    if let Some(visited) = visited {
        visited.add(bytes.len() as u64 / ROW_WORK_BYTES)?;
    }
    Ok(())
}

/// The labels of the node row `bytes`, and what pays for them. The pass that
/// hands the row over counts the work.
fn row_labels<'b>(
    bytes: &[u8],
    budget: Option<&'b QueryBudget>,
) -> StorageResult<(
    Vec<coordinode_core::schema::label_id::LabelId>,
    Option<MemoryCharge<'b>>,
)> {
    let Some(budget) = budget else {
        let labels = coordinode_core::graph::node::NodeRecord::labels_from_msgpack(bytes)
            .map_err(|e| crate::error::StorageError::Serialization(format!("node labels: {e}")))?;
        return Ok((labels, None));
    };
    let mut paid = budget.empty_charge();
    let labels = crate::engine::merge::node_labels_charged(bytes, &mut paid).map_err(unread_row)?;
    Ok((labels, Some(paid)))
}

/// The node row `bytes`, with `paid` growing by the most its decoding takes
/// before that and kept at what the row holds.
fn decoded_node(
    bytes: &[u8],
    paid: &mut Option<MemoryCharge<'_>>,
) -> StorageResult<coordinode_core::graph::node::NodeRecord> {
    use coordinode_core::graph::node::NodeRecord;

    let malformed = |e| crate::error::StorageError::Serialization(format!("node record: {e}"));
    let Some(paid) = paid else {
        return NodeRecord::from_msgpack(bytes).map_err(malformed);
    };
    let bound = size_of::<NodeRecord>() + NodeRecord::decode_bound(bytes).map_err(malformed)?;
    paid.grow(bound as u64)?;
    let record = NodeRecord::from_msgpack(bytes).map_err(malformed)?;
    let spare = (bound as u64).checked_sub(record.held_bytes());
    paid.shrink(spare.ok_or_else(|| {
        crate::error::StorageError::Serialization(
            "a node record holds more than its decoding takes".into(),
        )
    })?);
    Ok(record)
}

/// Whether every node the attempt writes carrying `label` satisfies the
/// candidate the label's schema carried at `revision`.
///
/// Only the attempt's own node writes are read: a record staged whole, or a
/// stored one, under the document deltas the attempt adds to it. A revision
/// without a candidate (activated or withdrawn since) holds nothing more;
/// the attempt's own read of the schema is decided by its `SchemaRead`.
fn candidate_admits_written_nodes(
    engine: &StorageEngine,
    label: &str,
    revision: u64,
    staged_points: StagedPoints<'_>,
    node_deltas: Option<&NodeDeltas>,
    budget: Option<&QueryBudget>,
) -> StorageResult<Verdict> {
    use coordinode_core::graph::doc_delta::PREFIX_DOC_DELTA;

    let unlimited;
    let budget = match budget {
        Some(budget) => budget,
        None => {
            unlimited = QueryBudget::new(u64::MAX);
            &unlimited
        }
    };
    let Some(mut candidate) = label_body(engine, label, revision, staged_points, Some(budget))?
    else {
        return Ok(Verdict::Undecidable);
    };
    // A candidate changing what the type implies holds its carriers to the
    // explicit constraints of the labels they come to carry as well.
    let gained = newly_implied(engine, &candidate, staged_points, Some(budget))?;
    if !candidate.schema.activate_candidate() {
        return Ok(Verdict::Holds);
    }

    let deltas = || node_deltas.into_iter().flat_map(NodeDeltas::iter);
    let mut names = FieldNames::new(engine, Some(budget));
    let mut closures = Closures::new(engine, staged_points, Some(budget));
    let Some(label_id) = closures.label_id(label)? else {
        // A label without an identity is carried by no node.
        return Ok(Verdict::Holds);
    };
    // The verdict on the row `key`, `bytes` under the attempt's deltas of it.
    let mut judged = |key: &[u8], bytes: &[u8]| -> StorageResult<Verdict> {
        // Kept with what pays for them, which goes after them.
        let read = row_labels(bytes, Some(budget))?;
        let labels = &read.0;
        if !closures.carries(labels, label_id)? {
            return Ok(Verdict::Holds);
        }
        let mut held = Some(budget.empty_charge());
        let mut record = decoded_node(bytes, &mut held)?;
        if let Some(held) = &mut held {
            let mut decoded = budget.empty_charge();
            let of_the_row = node_deltas.into_iter().flat_map(|all| all.of(key));
            let deltas = crate::engine::merge::decode_delta_operands(of_the_row, &mut decoded)
                .map_err(unread_row)?;
            crate::engine::merge::apply_doc_deltas_charged(&mut record, &deltas, held)?;
        }
        names.learn(&record)?;
        // A carrier answers to the candidate as the proof holds it: whole
        // as its type, by its explicit constraints otherwise.
        let typed = labels.first() == Some(&label_id);
        let broken = match gained_violation(&gained, &record, &names)? {
            Some(as_member) => Some(as_member),
            None => carrier_violation(&candidate, &record, typed, &names)?,
        };
        Ok(broken.map_or(Verdict::Holds, |reason| {
            Verdict::Violates(LabelSchemaViolation {
                node: node_of_record_key(key),
                reason,
            })
        }))
    };

    // Every write of the attempt passed over counts, not only those judged.
    let mut visited = Some(BatchedWork::new(budget));
    // Only a document delta is known to leave the labels as they are.
    for (_, operand) in deltas() {
        count_visited(&mut visited)?;
        if operand.first() != Some(&PREFIX_DOC_DELTA) {
            return Ok(Verdict::Undecidable);
        }
    }
    for ((part, key), value) in staged_points.iter() {
        count_visited(&mut visited)?;
        let Some(bytes) = value else {
            continue;
        };
        if !is_node_row(*part, key) {
            continue;
        }
        count_read(&mut visited, bytes)?;
        let verdict = judged(key, bytes)?;
        if verdict != Verdict::Holds {
            return Ok(verdict);
        }
    }
    // The rows changed by deltas alone, each once.
    let mut last: Option<&[u8]> = None;
    for (key, _) in deltas() {
        count_visited(&mut visited)?;
        if last.replace(key) == Some(key) || !is_node_record_key(key) {
            continue;
        }
        let row = (Partition::of_node_row(key), key.to_vec());
        if staged_points.contains_key(&row) {
            continue;
        }
        let verdict = engine.with_latest_value(row.0, key, |stored| {
            let Some(stored) = stored.filter(|bytes| !is_node_copy(bytes)) else {
                return Ok(Verdict::Holds);
            };
            count_read(&mut visited, stored)?;
            judged(key, stored)
        })??;
        if verdict != Verdict::Holds {
            return Ok(verdict);
        }
    }
    if let Some(visited) = visited {
        visited.hand_over()?;
    }
    Ok(Verdict::Holds)
}

/// A stored node that breaks a label schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LabelSchemaViolation {
    /// The node.
    pub node: NodeId,
    /// What it breaks, as the write path would report it.
    pub reason: String,
}

/// The first stored node carrying `schema`'s label that breaks it, or `None`
/// when every one satisfies it.
///
/// A node whose type the label is answers for the whole definition; one
/// carrying it implied or auxiliary answers for its explicit constraints
/// (`carrier_violation`). `staged_points` are writes of the attempt asking:
/// they are part of the state checked and replace what is stored under the
/// same key. Overflow properties count under the names they were stored by.
/// `budget` pays for what is decoded, one record at a time, and stops the
/// scan with its statement.
///
/// # Errors
///
/// A record of the label or a catalog record does not decode, or the refusal
/// of the budget.
pub fn first_label_schema_violation(
    engine: &StorageEngine,
    schema: &coordinode_core::schema::definition::LabelSchema,
    staged_points: StagedPoints<'_>,
    budget: Option<&QueryBudget>,
) -> StorageResult<Option<LabelSchemaViolation>> {
    // Nothing a stored node could break: the scan is skipped.
    if !schema.can_refuse_nodes() {
        return Ok(None);
    }

    let mut names = FieldNames::new(engine, budget);
    let mut closures = Closures::new(engine, staged_points, budget);
    let Some(label) = closures.label_id(&schema.name)? else {
        // A label without an identity is carried by no node.
        return Ok(None);
    };
    first_node_row(engine, staged_points, budget, |key, bytes| {
        // Kept with what pays for them, which goes after them.
        let read = row_labels(bytes, budget)?;
        let labels = &read.0;
        if !closures.carries(labels, label)? {
            return Ok(None);
        }
        let mut held = budget.map(QueryBudget::empty_charge);
        let record = decoded_node(bytes, &mut held)?;
        names.learn(&record)?;
        let typed = labels.first() == Some(&label);
        let broken = carrier_violation(schema, &record, typed, &names)?;
        Ok(broken.map(|reason| LabelSchemaViolation {
            node: node_of_record_key(key),
            reason,
        }))
    })
}

/// What `asked` answers first of the node rows, each handed over with its
/// key: the stored ones that `staged_points` do not replace, then the staged.
///
/// Every element visited counts as work of `budget`, one passed over too, and
/// a row handed over by its size besides: a long run of elements that are no
/// rows ends with its statement.
fn first_node_row<T>(
    engine: &StorageEngine,
    staged_points: StagedPoints<'_>,
    budget: Option<&QueryBudget>,
    mut asked: impl FnMut(&[u8], &[u8]) -> StorageResult<Option<T>>,
) -> StorageResult<Option<T>> {
    let mut visited = budget.map(BatchedWork::new);
    let answer = 'rows: {
        for part in NODE_ROW_PARTITIONS {
            for guard in engine.prefix_scan(part, NODE_KEY_PREFIX)? {
                count_visited(&mut visited)?;
                let (key, value) = guard.into_inner()?;
                if !is_node_row(part, &key)
                    || is_node_copy(&value)
                    || (!staged_points.is_empty()
                        && staged_points.contains_key(&(part, key.to_vec())))
                {
                    continue;
                }
                count_read(&mut visited, &value)?;
                let answer = asked(&key, &value)?;
                if answer.is_some() {
                    break 'rows answer;
                }
            }
        }
        for ((part, key), value) in staged_points.iter() {
            count_visited(&mut visited)?;
            let Some(bytes) = value else {
                continue;
            };
            if !is_node_row(*part, key) {
                continue;
            }
            count_read(&mut visited, bytes)?;
            let answer = asked(key, bytes)?;
            if answer.is_some() {
                break 'rows answer;
            }
        }
        None
    };
    if let Some(visited) = visited {
        visited.hand_over()?;
    }
    Ok(answer)
}

/// The first stored node whose type is one of `types`, given in id order;
/// `None` when they type none. What a declaration that no stored node of a type may predate asks:
/// an auxiliary label types no node, and the nodes of a type gain implied
/// labels only through the reconciliation that covers them. One pass over
/// the stored nodes, however many types there are.
///
/// Only labels are decoded. `staged_points` are the asking attempt's own
/// writes and replace what is stored under their keys. `budget` pays for the
/// labels and stops the scan with its statement.
///
/// # Errors
///
/// A stored record's labels do not decode, or the refusal of the budget.
pub fn first_node_typed_by(
    engine: &StorageEngine,
    types: &[coordinode_core::schema::label_id::LabelId],
    staged_points: StagedPoints<'_>,
    budget: Option<&QueryBudget>,
) -> StorageResult<Option<NodeId>> {
    debug_assert!(types.is_sorted(), "{types:?}");
    first_node_row(engine, staged_points, budget, |key, bytes| {
        // Kept with what pays for them, which goes after them.
        let labels = row_labels(bytes, budget)?;
        let Some(typed) = labels.0.first() else {
            return Ok(None);
        };
        Ok(types
            .binary_search(typed)
            .is_ok()
            .then(|| node_of_record_key(key)))
    })
}

/// For each of `schemas` (one per label), the first stored node carrying that
/// label, its type or not, that breaks it, in one pass over the stored nodes;
/// labels every node satisfies are absent from the answer. The pass stops
/// early once every label has a violation.
///
/// # Errors
///
/// A record of one of the labels or a catalog record does not decode.
pub fn label_schema_violations(
    engine: &StorageEngine,
    schemas: &[coordinode_core::schema::definition::LabelSchema],
) -> StorageResult<Vec<(String, LabelSchemaViolation)>> {
    // Only definitions that can refuse a node are read for.
    let refusing = schemas.iter().filter(|s| s.can_refuse_nodes());
    first_violations(
        engine,
        refusing.map(|schema| (schema.name.as_str(), schema)),
        |schema, record, typed, names| carrier_violation(schema, record, typed, names),
    )
}

/// For each of the labels `judged`, the first stored node carrying it that
/// `broken` tells a reason of, given what stands beside the label, the node
/// and whether the label is its type, in one pass over the stored nodes.
fn first_violations<'s, J>(
    engine: &StorageEngine,
    judged: impl Iterator<Item = (&'s str, J)>,
    broken: impl Fn(
        &J,
        &coordinode_core::graph::node::NodeRecord,
        bool,
        &FieldNames<'_>,
    ) -> StorageResult<Option<String>>,
) -> StorageResult<Vec<(String, LabelSchemaViolation)>> {
    let nothing_staged = crate::engine::transaction::WriteBuffer::new();
    let mut closures = Closures::new(engine, &nothing_staged, None);
    let mut pending = Vec::new();
    for (name, by) in judged {
        // A label without an identity is carried by no node.
        if let Some(id) = closures.label_id(name)? {
            pending.push((id, name, by));
        }
    }
    let mut found = Vec::new();
    if pending.is_empty() {
        return Ok(found);
    }
    let mut names = FieldNames::new(engine, None);
    first_node_row(engine, &nothing_staged, None, |key, bytes| {
        let (labels, _) = row_labels(bytes, None)?;
        // Decoded once, for the first label pending that the node carries.
        let mut record = None;
        let mut at = 0;
        while let Some((id, name, by)) = pending.get(at) {
            at += 1;
            if !closures.carries(&labels, *id)? {
                continue;
            }
            let record = match &record {
                Some(record) => record,
                None => {
                    let decoded = decoded_node(bytes, &mut None)?;
                    names.learn(&decoded)?;
                    record.insert(decoded)
                }
            };
            let typed = labels.first() == Some(id);
            if let Some(reason) = broken(by, record, typed, &names)? {
                let node = node_of_record_key(key);
                found.push((name.to_string(), LabelSchemaViolation { node, reason }));
                at -= 1;
                pending.swap_remove(at);
            }
        }
        Ok(pending.is_empty().then_some(()))
    })?;
    Ok(found)
}

/// For each of `schemas` whose candidate changes what its type implies, the
/// first stored node carrying the type that breaks an explicit constraint of
/// a label the candidate makes it imply, in one pass over the stored nodes;
/// labels whose carriers all hold are absent from the answer.
///
/// # Errors
///
/// A record of one of the types or a catalog record does not decode.
pub fn implication_violations(
    engine: &StorageEngine,
    schemas: &[coordinode_core::schema::definition::LabelSchema],
) -> StorageResult<Vec<(String, LabelSchemaViolation)>> {
    let nothing_staged = crate::engine::transaction::WriteBuffer::new();
    let mut gaining = Vec::new();
    for schema in schemas {
        let gained = newly_implied(engine, schema, &nothing_staged, None)?;
        if !gained.labels.is_empty() {
            gaining.push((schema.name.as_str(), gained));
        }
    }
    first_violations(engine, gaining.into_iter(), |gained, record, _, names| {
        gained_violation(gained, record, names)
    })
}

/// The node a record key addresses: the id follows `node:<shard:2>:`.
fn node_of_record_key(key: &[u8]) -> NodeId {
    let mut id = [0u8; 8];
    // `is_node_record_key` admitted only keys at least 16 bytes long.
    id.copy_from_slice(&key[8..16]);
    NodeId::from_raw(u64::from_be_bytes(id))
}

/// The prefix every node record key starts with.
const NODE_KEY_PREFIX: &[u8] = b"node:";

/// Whether `key` addresses a node record: the current record of a node, or
/// one valid-time version of a temporal one.
fn is_node_record_key(key: &[u8]) -> bool {
    key.starts_with(NODE_KEY_PREFIX) && (key.len() == 16 || key.len() == 25)
}

/// Whether `key` of `part` is a node row: a node's own record in
/// [`Partition::Node`] or a version of a temporal node in its timeline.
fn is_node_row(part: Partition, key: &[u8]) -> bool {
    is_node_record_key(key) && Partition::of_node_row(key) == part
}

/// The partitions holding node rows, read one after the other.
const NODE_ROW_PARTITIONS: [Partition; 2] = [Partition::Node, Partition::NodeHistory];

/// Whether a stored value under a node key is a copy of a temporal node's
/// state, which is no node row.
fn is_node_copy(value: &[u8]) -> bool {
    coordinode_core::graph::node_history::is_node_copy(value)
}

/// What `record`, of a node carrying the label of `schema`, breaks in it: the
/// whole definition when the label is the node's type (`typed`), only the
/// explicit constraints when the node carries it implied or auxiliary. `None`
/// for one that breaks nothing. `names` has learned the record, whose overflow
/// properties count under the names they were stored by.
fn carrier_violation(
    schema: &coordinode_core::schema::definition::LabelSchema,
    record: &coordinode_core::graph::node::NodeRecord,
    typed: bool,
    names: &FieldNames<'_>,
) -> StorageResult<Option<String>> {
    use coordinode_core::schema::definition::TEMPORAL_ENGINE_FIELDS;
    use coordinode_core::schema::validation::{check_node_constraints, validate_properties};

    // The engine stamps every version of a temporal node with its own
    // metadata after the write was validated; the definition answers only
    // for what users wrote.
    let stamped = |name: &str| typed && schema.temporal && TEMPORAL_ENGINE_FIELDS.contains(&name);
    // Looked up, not searched for: a definition asks for as many names as it
    // declares, of a record holding as many.
    let value_of = |name: &str| {
        let id = names.id_of(name).filter(|_| !stamped(name));
        id.and_then(|id| record.props.get(&id))
            .or_else(|| record.extra.as_ref()?.get(name))
    };
    let judged = if typed {
        let written = record.props.iter().filter_map(|(id, value)| {
            let name = names.of(*id).map(|name| (!stamped(name)).then_some(name));
            Some(name.transpose()?.map(|name| (name, value)))
        });
        let overflow = record.extra.iter().flatten();
        let overflow = overflow.map(|(name, value)| Ok((name.as_str(), value)));
        validate_properties(schema, written.chain(overflow), value_of, names.budget)?
    } else {
        check_node_constraints(schema, value_of)
    };
    Ok(judged.err().map(|e| e.to_string()))
}

/// A list of neighbours, and what pays for it while it is held.
pub(in crate::engine) type PaidPosting<'b> = (Option<MemoryCharge<'b>>, PostingList);

/// The list `stored` at the adjacency `key`, with what pays for it: none of
/// either when the key is absent.
pub(in crate::engine) fn posting<'b>(
    key: &[u8],
    stored: Option<&[u8]>,
    budget: Option<&'b QueryBudget>,
) -> StorageResult<PaidPosting<'b>> {
    match stored {
        Some(bytes) => edge_type::posting(key, bytes, budget),
        None => Ok((None, PostingList::new())),
    }
}

/// The [`posting`] at the adjacency `key` as committed now, decoded where the
/// store holds it.
pub(in crate::engine) fn committed_posting<'b>(
    engine: &StorageEngine,
    key: &[u8],
    budget: Option<&'b QueryBudget>,
) -> StorageResult<PaidPosting<'b>> {
    engine.with_latest_value(Partition::Adj, key, |stored| posting(key, stored, budget))?
}

/// Whether the pair's instances are the ones the erase enumerated.
///
/// Every instance of a pair lives under the pair's own edge-property key or
/// directly beneath it (one key per version or discriminator), so one prefix
/// covers them all. Only the keys are compared: an instance rewritten in place
/// is the same key, and the erase deletes that key, which first-committer-wins
/// already decides.
fn pair_instances_unchanged(
    engine: &StorageEngine,
    source: NodeId,
    target: NodeId,
    edge_type: &str,
    read_ts: u64,
) -> StorageResult<Verdict> {
    let prefix = coordinode_core::graph::edge::encode_edgeprop_key(edge_type, source, target);
    let mut at_view = engine.snapshot_prefix_iter(&read_ts, Partition::EdgeProp, &prefix)?;
    let mut now = engine.prefix_scan(Partition::EdgeProp, &prefix)?;
    loop {
        match (at_view.next(), now.next()) {
            (None, None) => return Ok(Verdict::Holds),
            (Some(seen), Some(current)) => {
                if seen.key()? != current.key()? {
                    return Ok(Verdict::Broken);
                }
            }
            _ => return Ok(Verdict::Broken),
        }
    }
}

/// Whether the observation an attempt built its result on still stands.
///
/// The question is not what the pair looks like now: the attempt is usually
/// the reason it looks different, and asking that of a MERGE would refuse
/// every MERGE for having done what the observation told it to do. The
/// question is whether somebody else moved the pair under it, which is the
/// comparison between the state its view showed and the state now.
///
/// Two attempts that observed the same thing and act the same way are left
/// alone here, as they are in the registry: both add the same member to a set
/// and the result is one edge either way. What this catches is the erase of
/// the last qualifying row racing the insertion that was built on its absence,
/// or the reverse, where the two write different keys and first-committer-wins
/// sees nothing.
fn pair_observation_survived(
    engine: &StorageEngine,
    source: NodeId,
    target: NodeId,
    edge_type: &str,
    observed: Adjacency,
    read_ts: u64,
    budget: Option<&QueryBudget>,
) -> StorageResult<Verdict> {
    let key = encode_adj_key_forward(edge_type, source);
    // One list at a time: each is given back before the other is decoded.
    let holds = |stored: Option<&[u8]>| -> StorageResult<bool> {
        let (_paid, list) = posting(&key, stored, budget)?;
        Ok(list.contains(target.as_raw()))
    };
    let at_view = engine.with_snapshot_value(&read_ts, Partition::Adj, &key, holds)??;
    let now = engine.with_latest_value(Partition::Adj, &key, holds)??;

    // The view has to agree with what the attempt says it saw; a claim whose
    // own observation was already stale when it was made is no evidence.
    let seen = match observed {
        Adjacency::Present => true,
        Adjacency::Absent => false,
    };
    Ok(if at_view == seen && now == seen {
        Verdict::Holds
    } else {
        Verdict::Broken
    })
}

/// Whether the identity an attempt is attaching to survived until its commit.
///
/// The claim is about destruction, not about existence. An attempt that
/// references a node needs that node not to be reclaimed under it; whether the
/// node was ever materialised is a different question, answered where the
/// statement resolves its endpoints, and answering it here would turn every
/// writer of an edge into an enforcer of referential integrity and refuse the
/// bulk paths (restore, import) that write adjacency before node rows.
///
/// So the row's absence alone decides nothing. What decides is absence
/// together with a write to that row after the attempt's snapshot: the node
/// was there when the attempt built its result and is gone now, which is
/// exactly the destruction the claim guards against.
fn endpoint_alive(
    engine: &StorageEngine,
    node: NodeId,
    staged_points: StagedPoints<'_>,
    read_ts: u64,
) -> StorageResult<Verdict> {
    let shard = engine.node_shard();
    let key = coordinode_core::graph::node::encode_node_key(shard, node);

    // The attempt's own writes decide first. A node it is creating is alive
    // for its own edge, and one it is deleting in the same breath it attaches
    // to is a result it cannot have both halves of.
    //
    // The emptiness check is not a micro-optimisation dressed as a guard: the
    // lookup key has to be built by cloning, and an attempt that staged no
    // point writes at all (every plain edge attachment) would pay that
    // allocation to look inside an empty map.
    if !staged_points.is_empty()
        && let Some(staged) = staged_points.get(&(Partition::Node, key.clone()))
    {
        return Ok(if staged.is_some() {
            Verdict::Holds
        } else {
            Verdict::Broken
        });
    }

    // The ordinary answer is decided without reading the node at all. Nobody
    // has touched the row since this attempt's view, so whatever it was then
    // it still is, and nothing was taken away. This is the case nearly every
    // edge write is in, and it costs one key-only probe: reading the record
    // to prove a node was not deleted copies a value the answer never uses.
    if !engine.written_since_snapshot(Partition::Node, &key, read_ts)? {
        return Ok(Verdict::Holds);
    }

    // The row moved under the attempt, so what it is now has to be looked at.
    // An update is not a destruction; only an absence is.
    if engine.with_latest_value(Partition::Node, &key, |stored| stored.is_some())? {
        return Ok(Verdict::Holds);
    }

    // A label in temporal mode stores its nodes only as versions under the
    // per-version key, so the plain row is absent for a node that very much
    // exists.
    let prefix = coordinode_core::graph::node::temporal_node_id_prefix(shard, node);
    // The versions the attempt writes of this node, and no other write of it.
    let own = staged_points
        .range((Partition::NodeHistory, prefix.clone())..)
        .take_while(|((part, k), _)| *part == Partition::NodeHistory && k.starts_with(&prefix));
    if own.map(|(_, value)| value).any(Option::is_some) {
        return Ok(Verdict::Holds);
    }
    // Any version will do. One that cannot be read is evidence of neither
    // answer.
    let mut stored = engine.prefix_scan(Partition::NodeHistory, &prefix)?;
    let first = stored.next().map(|guard| guard.into_inner());
    Ok(match first.transpose()? {
        Some(_) => Verdict::Holds,
        None => Verdict::Broken,
    })
}

/// Whether a node being destroyed gained no edge the attempt did not see.
///
/// A deletion decides on the incident set at its view: a plain DELETE that
/// found none, a DETACH that removes the ones it found. An edge committed to
/// the node afterwards, of any type and in either direction, is a member that
/// decision never accounted for, and admitting the deletion would leave it
/// pointing at a node that is gone. The probe is key-only per edge type; the
/// adjacency is read only for a key that moved, and then with the attempt's
/// own removals applied, so a DETACH that removed what it saw is not refused
/// for its own work.
fn endpoint_unreferenced(
    engine: &StorageEngine,
    edge_types: &[String],
    node: NodeId,
    staged: StagedAdj<'_>,
    staged_points: StagedPoints<'_>,
    read_ts: u64,
    budget: Option<&QueryBudget>,
) -> StorageResult<Verdict> {
    let mut visited = budget.map(BatchedWork::new);
    for edge_type in edge_types {
        for direction in [Direction::Outgoing, Direction::Incoming] {
            count_visited(&mut visited)?;
            let adj_key = match direction {
                Direction::Outgoing => encode_adj_key_forward(edge_type, node),
                Direction::Incoming => encode_adj_key_reverse(edge_type, node),
            };
            if !engine.written_since_snapshot(Partition::Adj, &adj_key, read_ts)? {
                continue;
            }
            let (_paid, left) = crate::engine::cardinality::post_posting(
                engine,
                &adj_key,
                staged,
                staged_points,
                budget,
            )?;
            if !left.is_empty() {
                return Ok(Verdict::Broken);
            }
        }
    }
    if let Some(visited) = visited {
        visited.hand_over()?;
    }
    Ok(Verdict::Holds)
}

/// Whether the blob content whose catalog entry is `catalog_key` has no
/// owner referencing it and no upload holding it, as committed now.
///
/// A count below zero is a broken invariant, and an entry key that names no
/// content is not a blob claim: neither decides the retirement either way.
fn blob_content_unheld(engine: &StorageEngine, catalog_key: &[u8]) -> StorageResult<Verdict> {
    use coordinode_core::graph::blob::{
        CATALOG_PREFIX, ScopedContent, pins_counter_key, refs_counter_key,
    };

    let Some(content) = catalog_key
        .strip_prefix(CATALOG_PREFIX)
        .and_then(ScopedContent::decode)
    else {
        return Ok(Verdict::Undecidable);
    };
    for key in [refs_counter_key(&content), pins_counter_key(&content)] {
        let count = match engine.get(Partition::Counter, &key)? {
            Some(bytes) => crate::engine::merge::decode_counter(&bytes).map_err(|_| {
                crate::error::StorageError::Serialization(format!(
                    "blob count {}: holds {} bytes, expected 8",
                    crate::error::printable_key(&key),
                    bytes.len()
                ))
            })?,
            None => 0,
        };
        if count < 0 {
            return Ok(Verdict::Undecidable);
        }
        if count > 0 {
            return Ok(Verdict::Broken);
        }
    }
    Ok(Verdict::Holds)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod names_tests;
#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests;
