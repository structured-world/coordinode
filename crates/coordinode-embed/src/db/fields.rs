//! The database's field dictionary: the verified view queries read from, and
//! the registrar that publishes new bindings through the write pipeline.
//!
//! The authoritative bindings live in the Schema partition and change only
//! through applied [`MetadataCommand`]s. This handle keeps an immutable view
//! of them and refreshes it whenever the engine's dictionary generation has
//! moved, which covers every way a binding arrives: this handle's own
//! registration, a replica applying the leader's, a replay after a restart
//! and a snapshot installed over the store. A reader compares one counter per
//! query; no lock is held while a query runs or while a registration waits
//! for the pipeline.

use std::sync::Arc;

// no-std: spin::RwLock
use parking_lot::RwLock;

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_core::graph::intern::{
    DictionaryError, FieldInterner, FieldRegistrar, MAX_REGISTRATION_BATCH, validate_registration,
};
use coordinode_core::txn::proposal::{
    MetadataCommand, Mutation, ProposalError, ProposalIdGenerator, ProposalPipeline, RaftProposal,
};
use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::metadata::{field_bindings_above, load_field_dictionary};
use coordinode_storage::error::StorageError;

/// Schema key the dictionary was kept under by releases that wrote it as one
/// whole-table value after the data.
const LEGACY_DICTIONARY_KEY: &[u8] = b"meta:field_interner";

/// The longest a statement's wait for a lock another registration holds
/// goes without looking at its deadline and cancellation.
const LOCK_CHECK_SLICE: std::time::Duration = std::time::Duration::from_millis(50);

/// Take `lock` on behalf of the statement whose budget is `stop`: a wait
/// behind another holder ends with the statement's deadline or cancellation.
/// Without a statement the wait is the holder's.
pub(crate) fn lock_within<'a>(
    lock: &'a parking_lot::Mutex<()>,
    stop: Option<&QueryBudget>,
) -> Result<parking_lot::MutexGuard<'a, ()>, BudgetStop> {
    let Some(stop) = stop else {
        return Ok(lock.lock());
    };
    loop {
        stop.check()?;
        // No longer than the statement has left, nor than a slice.
        let slice = stop.time_left_nanos().map_or(LOCK_CHECK_SLICE, |left| {
            LOCK_CHECK_SLICE.min(std::time::Duration::from_nanos(left))
        });
        if let Some(guard) = lock.try_lock_for(slice) {
            // Checked again with the lock in hand: a stop that landed while
            // it was waited for is not overtaken.
            stop.check()?;
            return Ok(guard);
        }
    }
}

/// Why the log did not publish a registration, as the statement that needed
/// it is refused. One this member stopped leading under may still be taken
/// by another leader, which only binds names early; the statement waiting
/// for it ran nothing, so it is refused as any write on a member that does
/// not lead is, not with an unknown outcome.
fn registration_refusal(e: ProposalError) -> DictionaryError {
    match e {
        ProposalError::NotLeader { leader_id } => DictionaryError::NotLeader { leader_id },
        ProposalError::LeadershipLost { .. } | ProposalError::ShuttingDown => {
            DictionaryError::NotLeader { leader_id: None }
        }
        ProposalError::LeadershipChanged { term } => DictionaryError::LeadershipChanged { term },
        // Refused as any write past the limit is, and reported the same way.
        ProposalError::CapacityExhausted {
            endpoint_id,
            used_bytes,
            hard_limit_bytes,
        } => DictionaryError::CapacityExhausted {
            endpoint_id,
            used_bytes,
            hard_limit_bytes,
        },
        ProposalError::NamespaceDropped(namespace) => DictionaryError::NamespaceDropped(namespace),
        // The principal the registration acted for lacks the right: final,
        // and the same refusal its statement's commit would give.
        ProposalError::AccessRefused(refusal) => DictionaryError::AccessRefused(refusal),
        other => DictionaryError::Registration(other.to_string()),
    }
}

/// A published view and the engine generations it covers.
struct Published {
    view: FieldInterner,
    generation: u64,
    epoch: u64,
}

/// The field dictionary of one database.
pub struct FieldDictionary {
    engine: Arc<StorageEngine>,
    pipeline: Arc<dyn ProposalPipeline>,
    proposal_ids: Arc<ProposalIdGenerator>,
    oracle: Arc<TimestampOracle>,
    published: RwLock<Published>,
    /// Held while a registration of field names is proposed: a concurrent
    /// first use of the same names waits for it and finds them bound,
    /// instead of proposing them again.
    registering: parking_lot::Mutex<()>,
    /// The same for label identities.
    binding: parking_lot::Mutex<()>,
}

impl FieldDictionary {
    /// Load and verify the stored dictionary.
    ///
    /// # Errors
    ///
    /// The stored records are inconsistent; the store still holds the
    /// dictionary in the format that could lose bindings, which this release
    /// cannot prove complete; or the store holds properties while the
    /// dictionary is empty. Each would serve stored data with no meaning, so
    /// the database refuses to open instead.
    pub(crate) fn open(
        engine: Arc<StorageEngine>,
        pipeline: Arc<dyn ProposalPipeline>,
        proposal_ids: Arc<ProposalIdGenerator>,
        oracle: Arc<TimestampOracle>,
    ) -> Result<Self, StorageError> {
        let generation = engine.field_dictionary_generation();
        let epoch = engine.field_dictionary_epoch();
        if engine
            .get(
                coordinode_storage::engine::partition::Partition::Schema,
                LEGACY_DICTIONARY_KEY,
            )?
            .is_some()
        {
            return Err(DictionaryError::Malformed(
                "the store keeps its field dictionary in the whole-table format, whose \
                 bindings cannot be proven complete; it was written by an earlier release, \
                 which this one does not open"
                    .into(),
            )
            .into());
        }
        let view = load_field_dictionary(&engine)?;
        if view.is_empty() {
            refuse_unbound_properties(&engine)?;
        }
        Ok(Self {
            engine,
            pipeline,
            proposal_ids,
            oracle,
            published: RwLock::new(Published {
                view,
                generation,
                epoch,
            }),
            registering: parking_lot::Mutex::new(()),
            binding: parking_lot::Mutex::new(()),
        })
    }

    /// The current verified view: every binding applied here so far.
    ///
    /// # Errors
    ///
    /// The stored records the refresh read are inconsistent.
    #[inline]
    pub fn current(&self) -> Result<FieldInterner, StorageError> {
        let generation = self.engine.field_dictionary_generation();
        {
            let published = self.published.read();
            if published.generation == generation {
                return Ok(published.view.clone());
            }
        }
        self.refresh()
    }

    #[cold]
    fn refresh(&self) -> Result<FieldInterner, StorageError> {
        let mut published = self.published.write();
        // Read before the records: a binding applied after this is picked
        // up by the next refresh, never skipped.
        let generation = self.engine.field_dictionary_generation();
        let epoch = self.engine.field_dictionary_epoch();
        if published.generation == generation {
            return Ok(published.view.clone());
        }
        published.view = if published.epoch == epoch {
            // Registrations only ever add ids above the frontier.
            let added = field_bindings_above(&self.engine, published.view.frontier())?;
            published.view.extended(added)?
        } else {
            // Adopted or installed bindings can land anywhere: reread all.
            load_field_dictionary(&self.engine)?
        };
        published.generation = generation;
        published.epoch = epoch;
        Ok(published.view.clone())
    }

    /// The term a statement's or a publication's registration is asked for
    /// in. Its caller holds the database, so a leader not ready for its term
    /// refuses the registration at once ([`DictionaryError::LeadershipChanged`])
    /// and the caller waits for that unlocked, or answers a clean conflict.
    pub(crate) fn asked_in(&self) -> u64 {
        self.engine.pending_commits().applied_term()
    }

    /// Publish `command`, acting for `principal` when one is named: the
    /// member applying it checks it against the principal's rights there.
    /// Only a leader in the term `asked_in` publishes it; `None` waits for a
    /// new leader to be ready instead.
    fn propose(
        &self,
        principal: Option<&coordinode_core::access::PrincipalId>,
        command: MetadataCommand,
        stop: Option<&QueryBudget>,
        asked_in: Option<u64>,
    ) -> Result<(), DictionaryError> {
        if let Some(stop) = stop {
            stop.check().map_err(DictionaryError::Stopped)?;
        }
        // Held as not yet logged until the entry is handed over, so no
        // closed bound passes over it meanwhile.
        let (commit_ts, held) = self
            .engine
            .pending_commits()
            .obligate(|| self.oracle.next().as_raw());
        // The acting principal, when there is one, is the unit's first
        // operation, where the unit's checks look for it; then the namespace
        // whose dictionary it is; then the command. The host's own unit names
        // no principal.
        let mut mutations = Vec::with_capacity(3);
        if let Some(principal) = principal {
            mutations.push(Mutation::Actor(principal.clone()));
        }
        mutations.push(Mutation::Namespace(self.engine.namespace()));
        mutations.push(Mutation::Command(command));
        let proposal = RaftProposal {
            id: self.proposal_ids.next(),
            mutations,
            commit_ts: Timestamp::from_raw(commit_ts),
            start_ts: Timestamp::from_raw(0),
            bypass_rate_limiter: false,
        };
        // The proposal carries the whole registration.
        match asked_in {
            Some(term) => held.seal_in_term(proposal.id, term),
            None => held.seal(proposal.id),
        }
        // A registration promises nothing on its own: it is logged ahead of
        // every entry that uses its ids, so the sync those entries wait for
        // covers it, and a crash before that loses it together with them.
        // Its wait spends the statement's time: one out of it ends there,
        // its own write not yet handed over, whatever the registration
        // comes to.
        let (concern, cut_by_deadline) = match stop.and_then(QueryBudget::time_left) {
            Some(left) => self.engine.bookkeeping_concern().within(left),
            None => (self.engine.bookkeeping_concern(), false),
        };
        match self.pipeline.propose_with_concern(&proposal, &concern) {
            Ok(_) => Ok(()),
            Err(ProposalError::WriteConcernTimeout { .. }) if cut_by_deadline => {
                Err(DictionaryError::Stopped(BudgetStop::Deadline))
            }
            Err(e) => Err(registration_refusal(e)),
        }
    }

    fn view_or_err(&self) -> Result<FieldInterner, DictionaryError> {
        self.current().map_err(|e| match e {
            StorageError::FieldDictionary(e) => e,
            other => DictionaryError::Registration(other.to_string()),
        })
    }
}

impl FieldRegistrar for FieldDictionary {
    fn register(
        &self,
        names: &[&str],
        stop: Option<&QueryBudget>,
    ) -> Result<Vec<u32>, DictionaryError> {
        self.register_acting(None, names, stop, None)
    }

    fn adopt(&self, bindings: &FieldInterner) -> Result<(), DictionaryError> {
        let mut pairs: Vec<(String, u32)> = bindings
            .iter()
            .map(|(name, id)| (name.to_owned(), id))
            .collect();
        pairs.sort_unstable_by_key(|&(_, id)| id);
        for batch in pairs.chunks(MAX_REGISTRATION_BATCH) {
            // A restore's own adoption, made for no statement.
            self.propose(
                None,
                MetadataCommand::AdoptFields {
                    bindings: batch.to_vec(),
                },
                None,
                None,
            )?;
        }
        let view = self.view_or_err()?;
        match pairs
            .iter()
            .find(|(name, id)| view.lookup(name) != Some(*id))
        {
            None => Ok(()),
            Some((name, id)) => Err(DictionaryError::Registration(format!(
                "{name:?} could not be bound to {id}: it contradicts a published binding"
            ))),
        }
    }

    fn view(&self) -> Result<FieldInterner, DictionaryError> {
        self.view_or_err()
    }
}

impl FieldDictionary {
    /// Bind the field names `names` needs, acting for `principal` when one
    /// is named: a registration the principal may not make is refused where
    /// the log applies it ([`DictionaryError::AccessRefused`]), and nothing
    /// is bound. `asked_in` as [`Self::asked_in`] gives it.
    pub(crate) fn register_acting(
        &self,
        principal: Option<&coordinode_core::access::PrincipalId>,
        names: &[&str],
        stop: Option<&QueryBudget>,
        asked_in: Option<u64>,
    ) -> Result<Vec<u32>, DictionaryError> {
        let mut view = self.view_or_err()?;
        let missing_from = |view: &FieldInterner| {
            let mut missing: Vec<&str> = Vec::new();
            for &name in names {
                if view.lookup(name).is_none() && !missing.contains(&name) {
                    missing.push(name);
                }
            }
            missing
        };
        if !missing_from(&view).is_empty() {
            // One registration at a time: the names one waited for are
            // bound by the time it runs, and are not proposed again.
            let _registering =
                lock_within(&self.registering, stop).map_err(DictionaryError::Stopped)?;
            view = self.view_or_err()?;
            for batch in missing_from(&view).chunks(MAX_REGISTRATION_BATCH) {
                validate_registration(batch)?;
                self.propose(
                    principal,
                    MetadataCommand::RegisterFields {
                        names: batch.iter().map(|n| (*n).to_owned()).collect(),
                    },
                    stop,
                    asked_in,
                )?;
            }
            view = self.view_or_err()?;
        }
        names
            .iter()
            .map(|name| {
                view.lookup(name).ok_or_else(|| {
                    // The application refused the batch: nothing else stops a
                    // valid batch from binding a name.
                    if view.frontier() == u32::MAX {
                        DictionaryError::Exhausted
                    } else {
                        DictionaryError::Registration(format!(
                            "{name:?} was not bound; the registration was refused"
                        ))
                    }
                })
            })
            .collect()
    }
}

/// The dictionary as one statement registers through it: the field names and
/// label identities its writes need for the first time are proposed acting
/// for the statement's principal, so the member applying them checks the
/// registration against the principal's right to write there, as it checks
/// the statement's own commit. The host's statement names no principal.
pub(crate) struct ActingFields<'a> {
    pub(crate) fields: &'a FieldDictionary,
    /// Borrowed from the statement's transaction for as long as it runs: a
    /// copy is taken only for the registration that writes it into the log.
    pub(crate) principal: Option<&'a coordinode_core::access::PrincipalId>,
}

impl FieldRegistrar for ActingFields<'_> {
    fn register(
        &self,
        names: &[&str],
        stop: Option<&QueryBudget>,
    ) -> Result<Vec<u32>, DictionaryError> {
        self.fields
            .register_acting(self.principal, names, stop, Some(self.fields.asked_in()))
    }

    /// A restore's adoption is the host's alone, whoever runs the statement.
    fn adopt(&self, bindings: &FieldInterner) -> Result<(), DictionaryError> {
        self.fields.adopt(bindings)
    }

    fn view(&self) -> Result<FieldInterner, DictionaryError> {
        self.fields.view()
    }
}

impl coordinode_core::schema::label_id::LabelRegistrar for ActingFields<'_> {
    fn bind_labels(
        &self,
        names: &[&str],
        stop: Option<&QueryBudget>,
    ) -> Result<Vec<coordinode_core::schema::label_id::LabelId>, DictionaryError> {
        self.fields
            .bind_labels_acting(self.principal, names, stop, Some(self.fields.asked_in()))
    }
}

/// The label identities a write uses for the first time are published
/// through the same ordered path as field bindings: each is a metadata
/// command whose application decides the identity, so concurrent first uses
/// converge on one.
impl coordinode_core::schema::label_id::LabelRegistrar for FieldDictionary {
    fn bind_labels(
        &self,
        names: &[&str],
        stop: Option<&QueryBudget>,
    ) -> Result<Vec<coordinode_core::schema::label_id::LabelId>, DictionaryError> {
        self.bind_labels_acting(None, names, stop, None)
    }
}

impl FieldDictionary {
    /// Bind the label identities `names` needs, acting for `principal` when
    /// one is named: a binding the principal may not make is refused where
    /// the log applies it ([`DictionaryError::AccessRefused`]), and nothing
    /// is bound. `asked_in` as [`Self::asked_in`] gives it.
    pub(crate) fn bind_labels_acting(
        &self,
        principal: Option<&coordinode_core::access::PrincipalId>,
        names: &[&str],
        stop: Option<&QueryBudget>,
        asked_in: Option<u64>,
    ) -> Result<Vec<coordinode_core::schema::label_id::LabelId>, DictionaryError> {
        use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
        let store = LocalSchemaStore::new(&self.engine);
        let bound = |store: &LocalSchemaStore<'_>, name: &str| {
            store
                .label_id(name)
                .map_err(|e| DictionaryError::Registration(e.to_string()))
        };
        let missing_from = |store: &LocalSchemaStore<'_>| {
            let mut missing: Vec<&str> = Vec::new();
            for &name in names {
                if bound(store, name)?.is_none() && !missing.contains(&name) {
                    missing.push(name);
                }
            }
            Ok::<_, DictionaryError>(missing)
        };
        if missing_from(&store)?.is_empty() {
            return names
                .iter()
                .map(|name| {
                    bound(&store, name)?.ok_or_else(|| {
                        DictionaryError::Registration(format!("label {name:?} is not bound"))
                    })
                })
                .collect();
        }
        // One binding at a time: the labels one waited for are bound by the
        // time it runs, and are not proposed again.
        let _binding = lock_within(&self.binding, stop).map_err(DictionaryError::Stopped)?;
        let missing = missing_from(&store)?;
        for batch in missing.chunks(MAX_REGISTRATION_BATCH) {
            validate_registration(batch)?;
            // A binding refused because a retirement of the name carries a
            // later timestamp than the command is proposed again, at a fresh
            // one; anything else that leaves a name unbound is reported below.
            // A refusal for access is final: it is not proposed again.
            for _ in 0..MAX_BINDING_ATTEMPTS {
                self.propose(
                    principal,
                    MetadataCommand::BindLabels {
                        names: batch.iter().map(|n| (*n).to_owned()).collect(),
                    },
                    stop,
                    asked_in,
                )?;
                if batch.iter().try_fold(true, |all, name| {
                    Ok::<_, DictionaryError>(all && bound(&store, name)?.is_some())
                })? {
                    break;
                }
            }
        }
        names
            .iter()
            .map(|name| {
                bound(&store, name)?.ok_or_else(|| {
                    DictionaryError::Registration(format!(
                        "label {name:?} was not bound; the binding was refused"
                    ))
                })
            })
            .collect()
    }
}

/// Proposals of one label binding batch before its refusal is reported: a
/// batch is refused only while a concurrent retirement of one of its names
/// carries a later timestamp, which a fresh proposal moves past.
const MAX_BINDING_ATTEMPTS: usize = 4;

/// Refuse an empty dictionary over stored properties: the bindings their ids
/// need are gone. Nodes without properties need none, so the check reads node
/// records until the first one that has a property.
fn refuse_unbound_properties(engine: &StorageEngine) -> Result<(), StorageError> {
    use coordinode_core::graph::node::NodeRecord;
    use coordinode_storage::engine::partition::Partition;

    // Nodes' own records and versions of temporal nodes.
    for part in [Partition::Node, Partition::NodeHistory] {
        for guard in engine.prefix_scan(part, b"node:")? {
            let (key, value) = guard.into_inner()?;
            if Partition::of_node_row(&key) != part {
                continue;
            }
            let Ok(record) = NodeRecord::from_msgpack(&value) else {
                continue;
            };
            if let Some(&id) = record.props.keys().next() {
                return Err(DictionaryError::Unbound(id).into());
            }
        }
    }
    if engine
        .prefix_scan(Partition::EdgeProp, b"edgeprop:")?
        .next()
        .is_some()
    {
        return Err(DictionaryError::Malformed(
            "edge properties are stored but the field dictionary is empty".into(),
        )
        .into());
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) mod tests;
