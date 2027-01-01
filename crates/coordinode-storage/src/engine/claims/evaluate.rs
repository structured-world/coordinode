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

use coordinode_core::graph::edge::{PostingList, encode_adj_key_forward, encode_adj_key_reverse};
use coordinode_core::graph::node::NodeId;
use coordinode_core::txn::invariant::{
    Adjacency, Claim, ClaimPredicate, ClaimScope, ClaimSet, Direction, UncoveredSource,
};

use crate::engine::core::StorageEngine;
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
    /// Node rows the attempt changes through document deltas, keyed first.
    node_deltas: &'a [(Vec<u8>, Vec<u8>)],
    /// The changes to kept cardinality counts the attempt derived.
    kept_counts: Option<&'a rustc_hash::FxHashMap<Vec<u8>, i64>>,
    /// The view the attempt's state reads are compared at.
    read_ts: u64,
    /// The first sequence number the attempt could not have seen: a write at
    /// or after it is one its reads missed. Below `read_ts` when commits were
    /// in flight under the view as it was taken.
    unseen_from: u64,
    /// What pays for reading stored relationships against a definition, and
    /// stops the reading.
    budget: Option<&'a coordinode_core::budget::QueryBudget>,
    /// Every claim of the attempt, for one decided from what the others
    /// state.
    claims: Option<&'a ClaimSet>,
    edge_types: core::cell::OnceCell<Vec<String>>,
    /// Whether the attempt's publications close a cycle of `IMPLIES` over
    /// the definitions there are now, searched for once however many of
    /// those it read have changed.
    published_cycle: core::cell::OnceCell<Verdict>,
    /// The labels the nodes the attempt writes carry, found on first use.
    carried: core::cell::OnceCell<implication::Carried<'a>>,
    /// The attempt's document deltas in key order, a key's own in the order
    /// they were made, built on first use.
    deltas_by_key: core::cell::OnceCell<Vec<(&'a [u8], &'a [u8])>>,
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
            node_deltas: &[],
            kept_counts: None,
            read_ts,
            unseen_from: read_ts,
            budget: None,
            claims: None,
            edge_types: core::cell::OnceCell::new(),
            published_cycle: core::cell::OnceCell::new(),
            carried: core::cell::OnceCell::new(),
            deltas_by_key: core::cell::OnceCell::new(),
        }
    }

    /// The attempt's document deltas in key order, a key's own in the order
    /// they were made.
    fn deltas_by_key(&self) -> &[(&'a [u8], &'a [u8])] {
        self.deltas_by_key.get_or_init(|| {
            let mut deltas: Vec<(&'a [u8], &'a [u8])> = self
                .node_deltas
                .iter()
                .map(|(key, operand)| (key.as_slice(), operand.as_slice()))
                .collect();
            // Stable: a record's deltas apply in the order they were made.
            deltas.sort_by(|a, b| a.0.cmp(b.0));
            deltas
        })
    }

    /// The first sequence number the attempt could not have seen, when
    /// commits in flight under its view put it below the view.
    pub fn with_unseen_from(mut self, unseen_from: u64) -> Self {
        self.unseen_from = unseen_from.min(self.read_ts);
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
    pub fn with_node_deltas(mut self, node_deltas: &'a [(Vec<u8>, Vec<u8>)]) -> Self {
        self.node_deltas = node_deltas;
        self
    }

    /// The budget of the attempt: a definition's check over the stored
    /// relationships takes its memory from it and ends with it.
    pub fn with_budget(mut self, budget: Option<&'a coordinode_core::budget::QueryBudget>) -> Self {
        self.budget = budget;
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
        if !self.node_deltas.is_empty() {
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

    /// Whether the labels of the nodes the attempt writes were found already,
    /// and `label` is none of them. Never looks for them itself: an attempt
    /// that had no other need to has its nodes read once, by the check asked
    /// for.
    fn known_to_write_no_carrier(&self, label: &str) -> StorageResult<bool> {
        let Some(carried) = self.carried.get().filter(|_| self.node_deltas.is_empty()) else {
            return Ok(false);
        };
        Ok(current_binding(self.engine, label, self.staged_points)?
            .and_then(|b| b.live_id())
            .is_none_or(|id| !carried.contains(id)))
    }

    /// Every edge type the store knows by name, listed on first use.
    fn edge_types(&self) -> StorageResult<&[String]> {
        if let Some(types) = self.edge_types.get() {
            return Ok(types);
        }
        let types = crate::engine::metadata::edge_type_names(self.engine)?;
        Ok(self.edge_types.get_or_init(|| types))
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
                        engine, *node, edge_type, *direction, *measure, kept,
                    )?
                    .is_some_and(|change| change >= 1)
                {
                    return Ok(Verdict::Holds);
                }
                let kept = match self.kept_counts {
                    Some(kept) => crate::engine::cardinality::kept_count(
                        engine, *node, edge_type, *direction, *measure, kept,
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
            ) => pair_observation_survived(engine, *source, *target, edge_type, *observed, read_ts),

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
            ) => incident_set_unchanged(engine, *node, edge_type, *direction, read_ts),

            // The whole node: every edge type the store knows at the commit,
            // which includes one created after the attempt read, in both
            // directions.
            (ClaimScope::Node(node), ClaimPredicate::IncidentSetComplete) => {
                for edge_type in self.edge_types()? {
                    for direction in [Direction::Outgoing, Direction::Incoming] {
                        if incident_set_unchanged(engine, *node, edge_type, direction, read_ts)?
                            == Verdict::Broken
                        {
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
                self.node_deltas,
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
            ) => match uncovered {
                None => entry_holders(
                    engine,
                    *generation,
                    tuple,
                    (*node, timeline.as_ref()),
                    Staged {
                        points: staged_points,
                        deltas: self.deltas_by_key(),
                    },
                ),
                Some(source) => uncovered_holders(
                    engine,
                    &core::iter::once((tuple.as_slice(), *node)).collect(),
                    (source, timeline.as_ref()),
                    staged_points,
                    node_deltas,
                ),
            },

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

/// The verdict on `node` taking `tuple` in the published unique index
/// generation `generation`: `HeldBy` an owner other than `node` holding it
/// at an instant `node` does, by the value's entries as the attempt leaves
/// them (committed and not removed, or staged); `Holds` when none does. The
/// values reported are left to the caller, who knows which it took.
///
/// An entry names its owner: a node, holding the value at every instant,
/// or one version of a temporal node, holding it over the version's valid
/// time as its record in the attempt's post-state states it, and not at all
/// when that version is a deletion. Without a `timeline` every owner holds
/// it at every instant. Only the owners of this value are read, never a
/// node's whole history.
fn entry_holders(
    engine: &StorageEngine,
    generation: coordinode_core::index::identity::GenerationId,
    tuple: &[u8],
    (node, timeline): (
        NodeId,
        Option<&coordinode_core::txn::invariant::OwnerTimeline>,
    ),
    staged: Staged<'_, '_>,
) -> StorageResult<Verdict> {
    use coordinode_core::graph::doc_delta::{DocDelta, PREFIX_DOC_DELTA};
    use coordinode_core::graph::node::ValidSpan;
    use coordinode_core::index::encoding::{decode_entry, entry_value_prefix};
    let staged_points = staged.points;
    let prefix = entry_value_prefix(generation, tuple);
    // Every owner of the value as the attempt leaves it, each once.
    let mut owners: Vec<(u64, Option<i64>)> = Vec::new();
    for guard in engine.prefix_scan(Partition::Idx, &prefix)? {
        let (key, _) = guard.into_inner()?;
        let removed = matches!(
            staged_points.get(&(Partition::Idx, key.to_vec())),
            Some(None)
        );
        if !removed && let Some(owner) = decode_entry(generation, &key) {
            owners.push(owner);
        }
    }
    // The attempt's own entries of this value: their range of the ordered
    // buffer, not every key the attempt staged.
    for ((_, key), value) in staged_points
        .range((Partition::Idx, prefix.clone())..)
        .take_while(|((part, key), _)| *part == Partition::Idx && key.starts_with(&prefix))
    {
        if value.is_some()
            && let Some(owner) = decode_entry(generation, key)
            && !owners.contains(&owner)
        {
            owners.push(owner);
        }
    }
    let held_by = |holder: u64| {
        Ok(Verdict::HeldBy {
            holder: NodeId::from_raw(holder),
            values: Vec::new(),
        })
    };
    let Some(timeline) = timeline else {
        return match owners.iter().find(|(owner, _)| *owner != node.as_raw()) {
            Some(&(holder, _)) => held_by(holder),
            None => Ok(Verdict::Holds),
        };
    };
    // The field ids bounding a version's valid time. One the claim did not
    // know, a property no record had carried when it was made, is looked
    // up in the dictionary as it stands, once: the attempt may have written
    // it since.
    let dictionary = core::cell::OnceCell::new();
    let fields = || -> StorageResult<(Option<u32>, Option<u32>)> {
        if timeline.valid_to.is_some() && timeline.deleted.is_some() {
            return Ok((timeline.valid_to, timeline.deleted));
        }
        if dictionary.get().is_none() {
            let loaded = crate::engine::metadata::load_field_dictionary(engine)?;
            let _ = dictionary.set(loaded);
        }
        let named = |name: &str| dictionary.get().and_then(|d| d.lookup(name));
        Ok((
            timeline.valid_to.or_else(|| named("valid_to")),
            timeline.deleted.or_else(|| named("__deleted__")),
        ))
    };
    let span = |(owner, valid_from): (u64, Option<i64>)| -> StorageResult<Option<ValidSpan>> {
        let Some(valid_from) = valid_from else {
            return Ok(Some(ValidSpan::ALWAYS));
        };
        let key = coordinode_core::graph::node::encode_temporal_node_key(
            timeline.shard_id,
            NodeId::from_raw(owner),
            valid_from,
        );
        let serialization = |e: &dyn core::fmt::Display| {
            crate::error::StorageError::Serialization(format!("node record: {e}"))
        };
        // The version as the attempt leaves it: staged whole, or the stored
        // record under the document deltas the attempt adds to it, in order.
        let record = match staged_points.get(&(Partition::NodeHistory, key.clone())) {
            Some(Some(staged)) => Some(
                coordinode_core::graph::node::NodeRecord::from_msgpack(staged)
                    .map_err(|e| serialization(&e))?,
            ),
            Some(None) => None,
            None => match engine.get(Partition::NodeHistory, &key)? {
                Some(stored) => {
                    let mut record = crate::engine::merge::decode_node_record(&stored)
                        .map_err(|e| serialization(&e))?;
                    let mut deltas = Vec::new();
                    let from = staged.deltas.partition_point(|(k, _)| *k < key.as_slice());
                    for (_, operand) in staged.deltas[from..]
                        .iter()
                        .take_while(|(k, _)| *k == key.as_slice())
                    {
                        let Some((&PREFIX_DOC_DELTA, body)) = operand.split_first() else {
                            return Err(serialization(&"an operand that is not a document delta"));
                        };
                        deltas.push(DocDelta::decode(body).map_err(|e| serialization(&e))?);
                    }
                    crate::engine::merge::apply_doc_deltas_to_record(&mut record, &deltas);
                    Some(record)
                }
                None => None,
            },
        };
        // An entry whose version is gone is no evidence of a free value:
        // it counts at every instant until repaired.
        let Some(record) = record else {
            return Ok(Some(ValidSpan::ALWAYS));
        };
        let (valid_to, deleted) = fields()?;
        let bounds = coordinode_core::graph::node::VersionBounds::of(&record, valid_to, deleted);
        Ok(ValidSpan::of_version(valid_from, bounds))
    };
    let mut taken: Vec<ValidSpan> = Vec::new();
    for &owner in owners.iter().filter(|(o, _)| *o == node.as_raw()) {
        taken.extend(span(owner)?);
    }
    for &owner in owners.iter().filter(|(o, _)| *o != node.as_raw()) {
        if let Some(held) = span(owner)?
            && taken.iter().any(|t| t.overlaps(&held))
        {
            return held_by(owner.0);
        }
    }
    Ok(Verdict::Holds)
}

/// The document deltas an attempt adds to stored node records, each with
/// the key of the record it applies to, in the order they were made.
type NodeDeltas<'a> = &'a [(Vec<u8>, Vec<u8>)];

/// What an attempt staged, as a unique value's owners are read from it:
/// its point writes and its document deltas in key order.
struct Staged<'s, 'a> {
    points: StagedPoints<'a>,
    deltas: &'s [(&'a [u8], &'a [u8])],
}

/// The unique values an attempt takes in one index generation while it is
/// being built, each keyed by its encoded tuple and naming the node taking it.
pub type WantedValues<'a> = rustc_hash::FxHashMap<&'a [u8], NodeId>;

/// The verdict on the unique values `wanted` while the index is being built:
/// `HeldBy` a node of `source`'s label, other than the one taking the value,
/// whose post-state record holds one of them, among the stored nodes after
/// the key the build covered through and the attempt's own node writes;
/// `Holds` when none does. One read decides every value of the generation,
/// so a statement taking many values reads the uncovered nodes once.
///
/// The nodes up to that key need no reading: the build committed their
/// entries, which the attempt's entry key meets as any holder's does. A node
/// the attempt changes through a document delta is not judged by its
/// committed bytes, which are not its post-state: the attempt maintained that
/// node's entries as it changed it, and its own entries are checked against
/// each other as they are staged. The read is bounded by `source.read_limit`
/// stored rows; past it the claim is `OverLimit`, which is neither a pass nor
/// a duplicate.
pub fn uncovered_holders(
    engine: &StorageEngine,
    wanted: &WantedValues<'_>,
    (source, fields): (
        &UncoveredSource,
        Option<&coordinode_core::txn::invariant::OwnerTimeline>,
    ),
    staged_points: StagedPoints<'_>,
    node_deltas: NodeDeltas<'_>,
) -> StorageResult<Verdict> {
    use coordinode_core::graph::node::encode_node_key;

    let mut search = HolderSearch::new(engine, wanted, (source, fields), staged_points)?;

    // The rows the attempt writes are judged by their post-state, below, or
    // not at all; looked up per stored row, so collected once.
    let touched: rustc_hash::FxHashSet<&[u8]> = staged_points
        .keys()
        .filter(|(part, key)| Partition::of_node_row(key) == *part)
        .map(|(_, key)| key.as_slice())
        .chain(node_deltas.iter().map(|(key, _)| key.as_slice()))
        .collect();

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
    for part in [Partition::Node, Partition::NodeHistory] {
        for guard in engine.range_scan(part, &start, &end)? {
            let (key, value) = guard.into_inner()?;
            if !key.starts_with(&prefix)
                || Partition::of_node_row(&key) != part
                || is_node_copy(&value)
                || touched.contains(&*key)
            {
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
    for ((part, key), value) in staged_points.iter() {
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

/// The node record `bytes` hold.
fn decoded_node(bytes: &[u8]) -> StorageResult<coordinode_core::graph::node::NodeRecord> {
    coordinode_core::graph::node::NodeRecord::from_msgpack(bytes)
        .map_err(|e| crate::error::StorageError::Serialization(format!("node record: {e}")))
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
        let fields = if known.0.is_some() && known.1.is_some() {
            known
        } else {
            let dictionary = crate::engine::metadata::load_field_dictionary(self.engine)?;
            (
                known.0.or_else(|| dictionary.lookup("valid_to")),
                known.1.or_else(|| dictionary.lookup("__deleted__")),
            )
        };
        self.fields = Some(fields);
        Ok(fields)
    }
}

/// Finds the node rows holding one of the values an attempt takes against
/// the node taking it.
struct HolderSearch<'e> {
    wanted: &'e WantedValues<'e>,
    source: &'e UncoveredSource,
    closures: Closures<'e>,
    spans: RecordSpans<'e>,
    /// What each node the attempt writes holds a wanted value over, in its
    /// staged records: a node at every instant, a version over its valid
    /// time. A taker whose staged records show none (written through a
    /// document delta) is held to every instant.
    taken: rustc_hash::FxHashMap<(NodeId, Vec<u8>), Vec<coordinode_core::graph::node::ValidSpan>>,
}

impl<'e> HolderSearch<'e> {
    fn new(
        engine: &'e StorageEngine,
        wanted: &'e WantedValues<'e>,
        (source, known): (
            &'e UncoveredSource,
            Option<&'e coordinode_core::txn::invariant::OwnerTimeline>,
        ),
        staged_points: StagedPoints<'e>,
    ) -> StorageResult<Self> {
        let mut search = Self {
            wanted,
            source,
            closures: Closures::new(engine, staged_points),
            spans: RecordSpans {
                engine,
                known,
                fields: None,
            },
            taken: rustc_hash::FxHashMap::default(),
        };
        for ((part, key), value) in staged_points.iter() {
            if let (Partition::Node | Partition::NodeHistory, Some(bytes)) = (*part, value) {
                search.take(key, bytes)?;
            }
        }
        Ok(search)
    }

    /// Note the wanted values the attempt's own node row `key` takes.
    fn take(&mut self, key: &[u8], bytes: &[u8]) -> StorageResult<()> {
        let Some((taker, valid_from)) = node_row_of(self.source.shard_id, key) else {
            return Ok(());
        };
        let record = decoded_node(bytes)?;
        let Some(values) = self.source.interpretation.record_membership(&record) else {
            return Ok(());
        };
        let Some(span) = self.spans.of(&record, valid_from)? else {
            return Ok(());
        };
        let tuples = coordinode_core::index::derive::tuples(&values)
            .map_err(coordinode_core::index::derive::EntryError::from)?;
        for tuple in tuples {
            if self.wanted.get(tuple.as_slice()) == Some(&taker) {
                self.taken.entry((taker, tuple)).or_default().push(span);
            }
        }
        Ok(())
    }

    /// `HeldBy` the node of row `key` when it holds a wanted value against
    /// the node taking it.
    fn held_by(&mut self, key: &[u8], bytes: &[u8]) -> StorageResult<Option<Verdict>> {
        let Some((holder, valid_from)) = node_row_of(self.source.shard_id, key) else {
            return Ok(None);
        };
        let record = decoded_node(bytes)?;
        // The index covers every node carrying its label, in any role: its
        // type, implied by its type, or auxiliary.
        if !self
            .closures
            .carries_named(&record.labels, &self.source.label)?
        {
            return Ok(None);
        }
        let Some(values) = self.source.interpretation.record_membership(&record) else {
            return Ok(None);
        };
        let Some(held_over) = self.spans.of(&record, valid_from)? else {
            return Ok(None);
        };
        // A node taking a value it already holds holds it still; another
        // holds it against the taker only where their times meet.
        let held = coordinode_core::index::derive::tuples(&values)
            .map_err(coordinode_core::index::derive::EntryError::from)?;
        let conflicts = held.into_iter().any(|t| {
            self.wanted.get(t.as_slice()).is_some_and(|taker| {
                *taker != holder
                    && self
                        .taken
                        .get(&(*taker, t))
                        .is_none_or(|spans| spans.iter().any(|s| s.overlaps(&held_over)))
            })
        });
        Ok(conflicts.then_some(Verdict::HeldBy { holder, values }))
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
) -> StorageResult<Verdict> {
    let key = match direction {
        Direction::Outgoing => encode_adj_key_forward(edge_type, node),
        Direction::Incoming => encode_adj_key_reverse(edge_type, node),
    };
    let at_view = posting(
        engine
            .snapshot_get(&read_ts, Partition::Adj, &key)?
            .as_deref(),
    )?;
    let now = posting(engine.get(Partition::Adj, &key)?.as_deref())?;

    Ok(if at_view == now {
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
enum SchemaRecord<'s> {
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
fn staged_schema_read<'s>(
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

/// The definition of `label` at `revision`, as the attempt leaves it; `None`
/// when the label has no identity or the revision is stored nowhere.
pub(crate) fn label_body(
    engine: &StorageEngine,
    label: &str,
    revision: u64,
    staged_points: StagedPoints<'_>,
) -> StorageResult<Option<coordinode_core::schema::definition::LabelSchema>> {
    use coordinode_core::schema::definition::{LabelSchema, encode_label_schema_key};

    let Some(binding) = current_binding(engine, label, staged_points)? else {
        return Ok(None);
    };
    let key = encode_label_schema_key(binding.id, revision);
    let Some(body) = staged_schema_read(engine, staged_points, key)? else {
        return Ok(None);
    };
    LabelSchema::from_msgpack(&body).map(Some).map_err(|e| {
        crate::error::StorageError::Serialization(format!("label schema '{label}': {e}"))
    })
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
    budget: Option<&coordinode_core::budget::QueryBudget>,
) -> StorageResult<Verdict> {
    // Removing the schema admits everything.
    if revision == 0 {
        return Ok(Verdict::Holds);
    }
    let Some(schema) = label_body(engine, label, revision, staged_points)? else {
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
    let implies_other = changes_implication(engine, &schema)?;
    if (schema.is_auxiliary() || implies_other)
        && let Some(binding) = current_binding(engine, label, staged_points)?
        && let Some(id) = binding.live_id()
    {
        let unlimited = coordinode_core::budget::QueryBudget::new(u64::MAX);
        let budget = budget.unwrap_or(&unlimited);
        let mut paid = budget.empty_charge();
        let mut types = if implies_other {
            implication::types_gaining_labels(engine, id, staged_points, budget, &mut paid)?
        } else {
            Vec::new()
        };
        types.push(id);
        types.sort_unstable();
        if first_node_typed_by(engine, &types, staged_points)?.is_some() {
            return Ok(Verdict::Broken);
        }
    }
    Ok(
        match first_label_schema_violation(engine, &schema, staged_points)? {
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
) -> StorageResult<bool> {
    let nothing_staged = crate::engine::transaction::WriteBuffer::new();
    let in_force = match current_binding(engine, &schema.name, &nothing_staged)? {
        Some(binding) if binding.declared_revision() != 0 => label_body(
            engine,
            &schema.name,
            binding.declared_revision(),
            &nothing_staged,
        )?,
        _ => None,
    };
    let before: &[String] = in_force.as_ref().map_or(&[], |s| s.implies());
    let mut after = schema.implies().to_vec();
    let mut before = before.to_vec();
    after.sort_unstable();
    before.sort_unstable();
    Ok(after != before)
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
}

impl<'e> Closures<'e> {
    pub(crate) fn new(engine: &'e StorageEngine, staged_points: StagedPoints<'e>) -> Self {
        Self {
            engine,
            staged_points,
            implied: coordinode_core::schema::labels::ImpliedCache::default(),
            ids: rustc_hash::FxHashMap::default(),
            candidates: false,
        }
    }

    /// [`Self::new`] under the catalog the published candidates would leave:
    /// what each type implies once its candidate is put in force.
    pub(crate) fn of_candidates(
        engine: &'e StorageEngine,
        staged_points: StagedPoints<'e>,
    ) -> Self {
        Self {
            candidates: true,
            ..Self::new(engine, staged_points)
        }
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
        self.ids.insert(name.to_string(), id);
        Ok(id)
    }

    /// What type `primary` implies, compiled on first use.
    pub(crate) fn implied(
        &mut self,
        primary: coordinode_core::schema::label_id::LabelId,
    ) -> StorageResult<&coordinode_core::schema::labels::ImpliedLabels> {
        let mut implied = core::mem::take(&mut self.implied);
        let compiled = implied.compile(primary, |id| self.facts(id));
        self.implied = implied;
        compiled?.map_err(|e| {
            crate::error::StorageError::Serialization(format!(
                "labels imply one another in a cycle: {e:?}"
            ))
        })?;
        self.implied.implied(primary).ok_or_else(|| {
            crate::error::StorageError::Serialization(format!(
                "what label {primary} implies was not compiled"
            ))
        })
    }

    /// What the catalog the attempt leaves says about label `id`: the
    /// definition its name is bound to while that binding is still `id`, and
    /// nothing (a FLEXIBLE type) for an identity without one.
    fn facts(
        &mut self,
        id: coordinode_core::schema::label_id::LabelId,
    ) -> StorageResult<coordinode_core::schema::labels::LabelFacts> {
        use coordinode_core::schema::labels::LabelFacts;

        let name = self.name_of(id)?;
        let Some(binding) = current_binding(self.engine, &name, self.staged_points)?
            .filter(|b| b.live_id() == Some(id))
        else {
            return Ok(LabelFacts::default());
        };
        let revision = binding.declared_revision();
        if revision == 0 {
            return Ok(LabelFacts::default());
        }
        let Some(mut schema) = label_body(self.engine, &name, revision, self.staged_points)? else {
            return Ok(LabelFacts::default());
        };
        if self.candidates
            && let Some(candidate) = schema.candidate_schema()
        {
            schema = candidate;
        }
        let mut implies = Vec::with_capacity(schema.implies().len());
        for implied in schema.implies() {
            let Some(implied_id) = self.label_id(implied)? else {
                return Err(crate::error::StorageError::Serialization(format!(
                    ":{name} implies :{implied}, which has no identity"
                )));
            };
            implies.push(implied_id);
        }
        Ok(LabelFacts {
            kind: schema.kind(),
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
fn newly_implied(
    engine: &StorageEngine,
    schema: &coordinode_core::schema::definition::LabelSchema,
    staged_points: StagedPoints<'_>,
) -> StorageResult<Vec<coordinode_core::schema::definition::LabelSchema>> {
    let Some(candidate) = schema.candidate_schema() else {
        return Ok(Vec::new());
    };
    if candidate.implies() == schema.implies() {
        return Ok(Vec::new());
    }
    let mut in_force = Closures::new(engine, staged_points);
    let Some(id) = in_force.label_id(&schema.name)? else {
        return Ok(Vec::new());
    };
    let before = in_force.implied(id)?.as_slice().to_vec();
    let mut proposed = Closures::of_candidates(engine, staged_points);
    let after = proposed.implied(id)?.as_slice().to_vec();
    let mut gained = Vec::new();
    for label in after.into_iter().filter(|l| !before.contains(l)) {
        let name = in_force.name_of(label)?;
        // An undeclared label is a FLEXIBLE type with nothing to refuse.
        let Some(binding) = current_binding(engine, &name, staged_points)?
            .filter(|b| b.live_id() == Some(label) && b.declared_revision() != 0)
        else {
            continue;
        };
        let Some(implied) = label_body(engine, &name, binding.declared_revision(), staged_points)?
        else {
            continue;
        };
        if implied.constraints().iter().any(|c| c.checks_each_node()) {
            gained.push(implied);
        }
    }
    Ok(gained)
}

/// What a node carrying a type breaks among the explicit constraints of the
/// labels `gained` its type comes to imply, named by the label.
fn gained_violation(
    gained: &[coordinode_core::schema::definition::LabelSchema],
    record: &coordinode_core::graph::node::NodeRecord,
    names: &std::collections::HashMap<u32, String>,
    frontier: u32,
) -> Option<String> {
    gained.iter().find_map(|implied| {
        carrier_violation(implied, record.clone(), false, true, names, frontier)
            .map(|why| format!("as a member of :{}: {why}", implied.name))
    })
}

/// Whether every node the attempt writes carrying `label` satisfies the
/// candidate the label's schema carried at `revision`.
///
/// Only the attempt's own node writes are read: a whole record staged, or a
/// stored one under the document deltas the attempt adds to it. A revision
/// without a candidate (activated or withdrawn since) holds nothing more;
/// the attempt's own read of the schema is decided by its `SchemaRead`.
fn candidate_admits_written_nodes(
    engine: &StorageEngine,
    label: &str,
    revision: u64,
    staged_points: StagedPoints<'_>,
    node_deltas: &[(Vec<u8>, Vec<u8>)],
) -> StorageResult<Verdict> {
    use coordinode_core::graph::doc_delta::{DocDelta, PREFIX_DOC_DELTA};
    use coordinode_core::graph::node::NodeRecord;

    let serialization = |what: &str, e: &dyn core::fmt::Display| {
        crate::error::StorageError::Serialization(format!("{what}: {e}"))
    };
    let Some(schema) = label_body(engine, label, revision, staged_points)? else {
        return Ok(Verdict::Undecidable);
    };
    let Some(candidate) = schema.candidate_schema() else {
        return Ok(Verdict::Holds);
    };
    // A candidate changing what the type implies holds its carriers to the
    // explicit constraints of the labels they come to carry as well.
    let gained = newly_implied(engine, &schema, staged_points)?;

    let mut names: Option<(std::collections::HashMap<u32, String>, u32)> = None;
    let mut closures = Closures::new(engine, staged_points);
    let Some(label_id) = closures.label_id(label)? else {
        // A label without an identity is carried by no node.
        return Ok(Verdict::Holds);
    };
    let mut check = |key: &[u8], record: NodeRecord| -> StorageResult<Option<Verdict>> {
        if !closures.carries(&record.labels, label_id)? {
            return Ok(None);
        }
        let typed = record.primary_label() == Some(label_id);
        if names.is_none() {
            let dictionary = crate::engine::metadata::load_field_dictionary(engine)?;
            names = Some((
                dictionary
                    .iter()
                    .map(|(name, id)| (id, name.to_string()))
                    .collect(),
                dictionary.frontier(),
            ));
        }
        let Some((names, frontier)) = names.as_ref() else {
            return Ok(None);
        };
        // A carrier answers to the candidate as the proof holds it: whole
        // as its type, by its explicit constraints otherwise.
        let as_member = gained_violation(&gained, &record, names, *frontier);
        Ok(as_member
            .or_else(|| carrier_violation(&candidate, record, typed, true, names, *frontier))
            .map(|reason| {
                Verdict::Violates(LabelSchemaViolation {
                    node: node_of_record_key(key),
                    reason,
                })
            }))
    };

    for ((part, key), value) in staged_points.iter() {
        let Some(bytes) = value else {
            continue;
        };
        if !is_node_row(*part, key) {
            continue;
        }
        let record =
            NodeRecord::from_msgpack(bytes).map_err(|e| serialization("node record", &e))?;
        if let Some(verdict) = check(key, record)? {
            return Ok(verdict);
        }
    }
    // A document delta on a stored node: the record it leaves is the stored
    // one with every delta of the attempt applied, in order.
    let mut deltas: rustc_hash::FxHashMap<&[u8], Vec<DocDelta>> = rustc_hash::FxHashMap::default();
    for (key, operand) in node_deltas {
        let Some((&PREFIX_DOC_DELTA, body)) = operand.split_first() else {
            return Ok(Verdict::Undecidable);
        };
        let delta = DocDelta::decode(body).map_err(|e| serialization("node document delta", &e))?;
        deltas.entry(key.as_slice()).or_default().push(delta);
    }
    for (key, deltas) in deltas {
        if !is_node_record_key(key) {
            continue;
        }
        let Some(stored) = engine.get(Partition::of_node_row(key), key)? else {
            continue;
        };
        let mut record = crate::engine::merge::decode_node_record(&stored)
            .map_err(|e| serialization("node record under a delta", &e))?;
        crate::engine::merge::apply_doc_deltas_to_record(&mut record, &deltas);
        if let Some(verdict) = check(key, record)? {
            return Ok(verdict);
        }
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
///
/// # Errors
///
/// A stored record or the field dictionary does not decode.
pub fn first_label_schema_violation(
    engine: &StorageEngine,
    schema: &coordinode_core::schema::definition::LabelSchema,
    staged_points: StagedPoints<'_>,
) -> StorageResult<Option<LabelSchemaViolation>> {
    use coordinode_core::graph::node::NodeRecord;

    // Nothing a stored node could break: the scan is skipped.
    if !schema.can_refuse_nodes() {
        return Ok(None);
    }

    let dictionary = crate::engine::metadata::load_field_dictionary(engine)?;
    let names: std::collections::HashMap<u32, String> = dictionary
        .iter()
        .map(|(name, id)| (id, name.to_string()))
        .collect();
    let mut closures = Closures::new(engine, staged_points);
    let Some(label) = closures.label_id(&schema.name)? else {
        // A label without an identity is carried by no node.
        return Ok(None);
    };
    let mut check = |key: &[u8], bytes: &[u8]| -> StorageResult<Option<LabelSchemaViolation>> {
        let record = NodeRecord::from_msgpack(bytes)
            .map_err(|e| crate::error::StorageError::Serialization(format!("node record: {e}")))?;
        let typed = record.primary_label() == Some(label);
        let carried = closures.carries(&record.labels, label)?;
        Ok(carrier_violation(
            schema,
            record,
            typed,
            carried,
            &names,
            dictionary.frontier(),
        )
        .map(|reason| LabelSchemaViolation {
            node: node_of_record_key(key),
            reason,
        }))
    };

    for part in NODE_ROW_PARTITIONS {
        for guard in engine.prefix_scan(part, NODE_KEY_PREFIX)? {
            let (key, value) = guard.into_inner()?;
            if !is_node_row(part, &key)
                || is_node_copy(&value)
                || staged_points.contains_key(&(part, key.to_vec()))
            {
                continue;
            }
            if let Some(violation) = check(&key, &value)? {
                return Ok(Some(violation));
            }
        }
    }
    for ((part, key), value) in staged_points.iter() {
        if !is_node_row(*part, key) {
            continue;
        }
        if let Some(bytes) = value
            && let Some(violation) = check(key, bytes)?
        {
            return Ok(Some(violation));
        }
    }
    Ok(None)
}

/// The first stored node whose type is one of `types`, given in id order;
/// `None` when they type none. What a declaration that no stored node of a type may predate asks:
/// an auxiliary label types no node, and the nodes of a type gain implied
/// labels only through the reconciliation that covers them. One pass over
/// the stored nodes, however many types there are.
///
/// Only labels are decoded. `staged_points` are the asking attempt's own
/// writes and replace what is stored under their keys.
///
/// # Errors
///
/// A stored record's labels do not decode.
pub fn first_node_typed_by(
    engine: &StorageEngine,
    types: &[coordinode_core::schema::label_id::LabelId],
    staged_points: StagedPoints<'_>,
) -> StorageResult<Option<NodeId>> {
    use coordinode_core::graph::node::NodeRecord;

    debug_assert!(types.is_sorted(), "{types:?}");
    let breaks = |bytes: &[u8]| -> StorageResult<bool> {
        let labels = NodeRecord::labels_from_msgpack(bytes)
            .map_err(|e| crate::error::StorageError::Serialization(format!("node labels: {e}")))?;
        Ok(labels
            .first()
            .is_some_and(|label| types.binary_search(label).is_ok()))
    };

    for part in NODE_ROW_PARTITIONS {
        for guard in engine.prefix_scan(part, NODE_KEY_PREFIX)? {
            let (key, value) = guard.into_inner()?;
            if !is_node_row(part, &key)
                || is_node_copy(&value)
                || staged_points.contains_key(&(part, key.to_vec()))
            {
                continue;
            }
            if breaks(&value)? {
                return Ok(Some(node_of_record_key(&key)));
            }
        }
    }
    for ((part, key), value) in staged_points.iter() {
        if !is_node_row(*part, key) {
            continue;
        }
        if let Some(bytes) = value
            && breaks(bytes)?
        {
            return Ok(Some(node_of_record_key(key)));
        }
    }
    Ok(None)
}

/// For each of `schemas` (one per label), the first stored node whose
/// primary label is that label and that breaks it, in one pass over the
/// stored nodes; labels every node satisfies are absent from the answer.
/// The pass stops early once every label has a violation.
///
/// # Errors
///
/// A stored record or the field dictionary does not decode.
pub fn label_schema_violations(
    engine: &StorageEngine,
    schemas: &[coordinode_core::schema::definition::LabelSchema],
) -> StorageResult<Vec<(String, LabelSchemaViolation)>> {
    use coordinode_core::graph::node::NodeRecord;

    // Only definitions that can refuse a node are read for.
    let nothing_staged = crate::engine::transaction::WriteBuffer::new();
    let mut closures = Closures::new(engine, &nothing_staged);
    // A label without an identity is carried by no node.
    let mut pending: rustc_hash::FxHashMap<
        coordinode_core::schema::label_id::LabelId,
        &coordinode_core::schema::definition::LabelSchema,
    > = rustc_hash::FxHashMap::default();
    for schema in schemas.iter().filter(|s| s.can_refuse_nodes()) {
        if let Some(id) = closures.label_id(&schema.name)? {
            pending.insert(id, schema);
        }
    }
    let mut found = Vec::new();
    if pending.is_empty() {
        return Ok(found);
    }
    let dictionary = crate::engine::metadata::load_field_dictionary(engine)?;
    let names: std::collections::HashMap<u32, String> = dictionary
        .iter()
        .map(|(name, id)| (id, name.to_string()))
        .collect();
    let rows = NODE_ROW_PARTITIONS
        .iter()
        .map(|&part| Ok((part, engine.prefix_scan(part, NODE_KEY_PREFIX)?)))
        .collect::<StorageResult<Vec<_>>>()?
        .into_iter()
        .flat_map(|(part, scan)| scan.map(move |guard| (part, guard)));
    for (part, guard) in rows {
        let (key, value) = guard.into_inner()?;
        if !is_node_row(part, &key) || is_node_copy(&value) {
            continue;
        }
        let record = NodeRecord::from_msgpack(&value)
            .map_err(|e| crate::error::StorageError::Serialization(format!("node record: {e}")))?;
        // Each pending label the node carries, its type's implied ones
        // included, judges it.
        let mut carried: Vec<(
            coordinode_core::schema::label_id::LabelId,
            &coordinode_core::schema::definition::LabelSchema,
        )> = Vec::new();
        for (id, schema) in &pending {
            if closures.carries(&record.labels, *id)? {
                carried.push((*id, schema));
            }
        }
        for (id, schema) in carried {
            let typed = record.primary_label() == Some(id);
            let Some(reason) = carrier_violation(
                schema,
                record.clone(),
                typed,
                true,
                &names,
                dictionary.frontier(),
            ) else {
                continue;
            };
            found.push((
                schema.name.clone(),
                LabelSchemaViolation {
                    node: node_of_record_key(&key),
                    reason,
                },
            ));
            pending.remove(&id);
        }
        if pending.is_empty() {
            break;
        }
    }
    Ok(found)
}

/// For each of `schemas` whose candidate changes what its type implies, the
/// first stored node carrying the type that breaks an explicit constraint of
/// a label the candidate makes it imply, in one pass over the stored nodes;
/// labels whose carriers all hold are absent from the answer.
///
/// # Errors
///
/// A stored record, a definition or the field dictionary does not decode.
pub fn implication_violations(
    engine: &StorageEngine,
    schemas: &[coordinode_core::schema::definition::LabelSchema],
) -> StorageResult<Vec<(String, LabelSchemaViolation)>> {
    use coordinode_core::graph::node::NodeRecord;

    let nothing_staged = crate::engine::transaction::WriteBuffer::new();
    let mut closures = Closures::new(engine, &nothing_staged);
    let mut pending: Vec<(
        coordinode_core::schema::label_id::LabelId,
        &str,
        Vec<coordinode_core::schema::definition::LabelSchema>,
    )> = Vec::new();
    for schema in schemas {
        let gained = newly_implied(engine, schema, &nothing_staged)?;
        if gained.is_empty() {
            continue;
        }
        if let Some(id) = closures.label_id(&schema.name)? {
            pending.push((id, schema.name.as_str(), gained));
        }
    }
    let mut found = Vec::new();
    if pending.is_empty() {
        return Ok(found);
    }
    let dictionary = crate::engine::metadata::load_field_dictionary(engine)?;
    let names: std::collections::HashMap<u32, String> = dictionary
        .iter()
        .map(|(name, id)| (id, name.to_string()))
        .collect();
    let rows = NODE_ROW_PARTITIONS
        .iter()
        .map(|&part| Ok((part, engine.prefix_scan(part, NODE_KEY_PREFIX)?)))
        .collect::<StorageResult<Vec<_>>>()?
        .into_iter()
        .flat_map(|(part, scan)| scan.map(move |guard| (part, guard)));
    for (part, guard) in rows {
        let (key, value) = guard.into_inner()?;
        if !is_node_row(part, &key) || is_node_copy(&value) {
            continue;
        }
        let record = NodeRecord::from_msgpack(&value)
            .map_err(|e| crate::error::StorageError::Serialization(format!("node record: {e}")))?;
        let mut index = 0;
        while index < pending.len() {
            let (type_id, name, gained) = &pending[index];
            if closures.carries(&record.labels, *type_id)?
                && let Some(reason) =
                    gained_violation(gained, &record, &names, dictionary.frontier())
            {
                found.push((
                    (*name).to_string(),
                    LabelSchemaViolation {
                        node: node_of_record_key(&key),
                        reason,
                    },
                ));
                pending.swap_remove(index);
                continue;
            }
            index += 1;
        }
        if pending.is_empty() {
            break;
        }
    }
    Ok(found)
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

/// What `record` breaks in `schema`: the whole definition when the label is
/// the node's type (`typed`), only the explicit constraints declared on the
/// label when the node carries it implied or auxiliary (`carried`, which the
/// caller judges with what the type implies). `None` for a node that does
/// not carry the label or breaks nothing.
fn carrier_violation(
    schema: &coordinode_core::schema::definition::LabelSchema,
    record: coordinode_core::graph::node::NodeRecord,
    typed: bool,
    carried: bool,
    names: &std::collections::HashMap<u32, String>,
    frontier: u32,
) -> Option<String> {
    if typed {
        return record_violation(schema, record, names, frontier);
    }
    if !carried {
        return None;
    }
    let value_of = |name: &str| {
        names
            .iter()
            .find(|(_, n)| n.as_str() == name)
            .and_then(|(id, _)| record.props.get(id))
            .or_else(|| record.get_extra(name))
            .cloned()
    };
    coordinode_core::schema::validation::check_node_constraints(schema, &value_of)
        .err()
        .map(|e| e.to_string())
}

/// What `record` breaks in `schema`, its overflow properties included (they
/// are properties of the node under the names they were stored by), or
/// `None` when it satisfies it.
fn record_violation(
    schema: &coordinode_core::schema::definition::LabelSchema,
    record: coordinode_core::graph::node::NodeRecord,
    names: &std::collections::HashMap<u32, String>,
    frontier: u32,
) -> Option<String> {
    use coordinode_core::schema::validation::validate_properties;

    let first = |errors: Vec<coordinode_core::schema::validation::ValidationError>| {
        errors
            .into_iter()
            .next()
            .map_or_else(|| "invalid".to_string(), |e| e.to_string())
    };
    let mut props = record.props;
    // The engine stamps every version of a temporal node with its own
    // metadata after the write was validated; the definition answers only
    // for what users wrote.
    if schema.temporal {
        props.retain(|id, _| {
            !names.get(id).is_some_and(|name| {
                coordinode_core::schema::definition::TEMPORAL_ENGINE_FIELDS.contains(&name.as_str())
            })
        });
    }
    let Some(extra) = record.extra.filter(|e| !e.is_empty()) else {
        return validate_properties(schema, &props, names).err().map(first);
    };
    // The overflow names take ids past every bound one, so they can neither
    // collide with a stored property nor resolve to another name.
    let mut names = names.clone();
    for (offset, (name, value)) in extra.into_iter().enumerate() {
        let Some(id) = u32::try_from(offset)
            .ok()
            .and_then(|o| frontier.checked_add(o))
        else {
            return Some(format!(
                "more overflow properties than field ids, at '{name}'"
            ));
        };
        names.insert(id, name);
        props.insert(id, value);
    }
    validate_properties(schema, &props, &names).err().map(first)
}

/// Decode an adjacency posting, refusing bytes that do not decode.
///
/// A claim decided on a posting it could not read would be decided on an
/// empty set, which can pass an absence or an unchanged-set check that the
/// real data fails. Corruption is an error here, never an answer.
fn decode_posting(bytes: &[u8]) -> StorageResult<PostingList> {
    PostingList::from_bytes(bytes)
        .map_err(|e| crate::error::StorageError::Serialization(format!("adjacency posting: {e}")))
}

/// The members of an adjacency posting, or none when the key is absent.
fn posting(bytes: Option<&[u8]>) -> StorageResult<Vec<u64>> {
    Ok(match bytes {
        Some(b) => decode_posting(b)?.as_slice().to_vec(),
        None => Vec::new(),
    })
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
) -> StorageResult<Verdict> {
    let key = encode_adj_key_forward(edge_type, source);

    let at_view = posting(
        engine
            .snapshot_get(&read_ts, Partition::Adj, &key)?
            .as_deref(),
    )?
    .contains(&target.as_raw());
    let now = posting(engine.get(Partition::Adj, &key)?.as_deref())?.contains(&target.as_raw());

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
    if engine.get(Partition::Node, &key)?.is_some() {
        return Ok(Verdict::Holds);
    }

    // A label in temporal mode stores its nodes only as versions under the
    // per-version key, so the plain row is absent for a node that very much
    // exists.
    let prefix = coordinode_core::graph::node::temporal_node_id_prefix(shard, node);
    if staged_points.iter().any(|((part, k), value)| {
        *part == Partition::NodeHistory && k.starts_with(&prefix) && value.is_some()
    }) {
        return Ok(Verdict::Holds);
    }
    for guard in engine.prefix_scan(Partition::NodeHistory, &prefix)? {
        if guard.into_inner().is_ok() {
            return Ok(Verdict::Holds);
        }
    }

    Ok(Verdict::Broken)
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
) -> StorageResult<Verdict> {
    for edge_type in edge_types {
        for direction in [Direction::Outgoing, Direction::Incoming] {
            let adj_key = match direction {
                Direction::Outgoing => encode_adj_key_forward(edge_type, node),
                Direction::Incoming => encode_adj_key_reverse(edge_type, node),
            };
            if engine.written_since_snapshot(Partition::Adj, &adj_key, read_ts)?
                && !crate::engine::cardinality::post_posting(
                    engine,
                    &adj_key,
                    staged,
                    staged_points,
                )?
                .is_empty()
            {
                return Ok(Verdict::Broken);
            }
        }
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
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests;
