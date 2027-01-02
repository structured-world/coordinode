//! Schema store — DDL state for labels, edge types, and per-label
//! placement metadata.
//!
//! All schema state lives in [`Partition::Schema`]. The store hides:
//!
//! - Key format (`schema:label:<id>:<revision>`,
//!   `schema:current_revision:label:<name>`, mirrors for edge types).
//! - Label identity: a name is bound to a catalog identity
//!   ([`coordinode_core::schema::label_id`]), allocated on the label's first
//!   use or declaration and retired when it is dropped; definitions live
//!   under the identity.
//! - Revision indirection: callers read "current schema" without
//!   knowing the revision pointer trick.
//! - Atomic write composition: saving a schema writes the body AND
//!   updates the name binding in a single batch, so readers never
//!   observe a binding that names a missing revision.
//!
//! Schema DDL is Raft-replicated above this layer; the store assumes
//! the caller already holds the appropriate write authority (leader,
//! valid revision number, …).

use coordinode_core::budget::{
    MemoryCharge, QueryBudget, push_charged, reserve_charged, tree_bytes,
};
use coordinode_core::graph::doc_delta::EncodedLen;
use coordinode_core::graph::intern::validate_name_len;
use coordinode_core::schema::definition::{
    DeclaredImplications, EDGE_TYPE_CURRENT_REVISION_KEY_PREFIX, EDGE_TYPE_SCHEMA_KEY_PREFIX,
    EdgeTypeIdentity, EdgeTypeSchema, ImplicationOutcomes, LabelSchema, RowFacts,
    decode_label_binding_history_commit, encode_constraint_name_key,
    encode_edge_type_current_revision_key, encode_edge_type_schema_key,
    encode_label_binding_history_prefix, encode_label_current_revision_key,
    encode_label_schema_key,
};
use coordinode_core::schema::label_id::{
    BindingState, ImplicationState, LabelBinding, LabelId, decode_implied_by_key, implied_by_key,
    implied_by_prefix, label_id_key,
};
use coordinode_core::schema::labels::{LabelDeclarationError, implication_cycle};
use coordinode_core::schema::names::{GraphNameKind, validate_graph_names};
use coordinode_core::txn::invariant::{Claim, ClaimPredicate, ClaimScope, ClaimSet};
use coordinode_storage::engine::batch::WriteBatch;
use coordinode_storage::engine::core::StorageEngine;
use coordinode_storage::engine::partition::Partition;
use coordinode_storage::engine::transaction::Transaction;

use crate::error::{StoreError, StoreResult};
use crate::index::WriteBudget;

/// The prefix of the name bindings of labels, the name after it
/// ([`encode_label_current_revision_key`]).
const LABEL_BINDING_PREFIX: &[u8] = b"schema:current_revision:label:";

/// Layer 4 schema store: typed read/write of label and edge type
/// schemas, hiding revision indirection and partition keys.
pub trait SchemaStore {
    /// Load the current revision of a label schema by name. Returns
    /// `None` if the label is not declared.
    ///
    /// Resolves the `schema:current_revision:label:<name>` pointer,
    /// then loads the revision-suffixed body. Returns `Decode` if the
    /// pointer is corrupt (not 8 bytes) or the named revision is
    /// missing.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use coordinode_modality::{LocalSchemaStore, SchemaStore};
    /// # use coordinode_storage::engine::{config::*, core::StorageEngine};
    /// # let cfg = StorageConfig::with_endpoints(vec![EndpointConfig::new(
    /// #     "ep", std::path::Path::new("/tmp/x"),
    /// #     Media::Hdd, Durability::Durable, Tier::Warm)]);
    /// # let engine = StorageEngine::open(&cfg)?;
    /// # let store = LocalSchemaStore::new(&engine);
    /// let _label = store.load_label("User")?;
    /// # Ok::<_, Box<dyn std::error::Error>>(())
    /// ```
    fn load_label(&self, name: &str) -> StoreResult<Option<LabelSchema>>;

    /// Persist a label schema as the current revision. Body and
    /// pointer are written in a single atomic batch — readers never
    /// observe a pointer naming a missing revision. The batch commits at no
    /// transaction timestamp, so it keeps no binding history: a retained
    /// system time reports the binding as uncovered rather than reading it.
    /// Writers whose history matters stage the definition in a transaction
    /// ([`Self::save_label_txn`]).
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use coordinode_modality::{LocalSchemaStore, SchemaStore};
    /// # use coordinode_core::schema::definition::LabelSchema;
    /// # use coordinode_storage::engine::{config::*, core::StorageEngine};
    /// # let cfg = StorageConfig::with_endpoints(vec![EndpointConfig::new(
    /// #     "ep", std::path::Path::new("/tmp/x"),
    /// #     Media::Hdd, Durability::Durable, Tier::Warm)]);
    /// # let engine = StorageEngine::open(&cfg)?;
    /// # let store = LocalSchemaStore::new(&engine);
    /// # let schema: LabelSchema = unimplemented!();
    /// store.save_label(&schema)?;
    /// # Ok::<_, Box<dyn std::error::Error>>(())
    /// ```
    fn save_label(&self, schema: &LabelSchema) -> StoreResult<()>;

    /// Load the current revision of an edge type schema by name.
    /// Symmetric to [`Self::load_label`]. Returns `None` for missing
    /// edge type OR for legacy zero-length idempotent existence
    /// markers (predates DDL revisioning).
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use coordinode_modality::{LocalSchemaStore, SchemaStore};
    /// # use coordinode_storage::engine::{config::*, core::StorageEngine};
    /// # let cfg = StorageConfig::with_endpoints(vec![EndpointConfig::new(
    /// #     "ep", std::path::Path::new("/tmp/x"),
    /// #     Media::Hdd, Durability::Durable, Tier::Warm)]);
    /// # let engine = StorageEngine::open(&cfg)?;
    /// # let store = LocalSchemaStore::new(&engine);
    /// let _edge_type = store.load_edge_type("KNOWS")?;
    /// # Ok::<_, Box<dyn std::error::Error>>(())
    /// ```
    fn load_edge_type(&self, name: &str) -> StoreResult<Option<EdgeTypeSchema>>;

    /// Persist an edge type schema as the current revision. Same
    /// atomicity contract as [`Self::save_label`].
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use coordinode_modality::{LocalSchemaStore, SchemaStore};
    /// # use coordinode_core::schema::definition::EdgeTypeSchema;
    /// # use coordinode_storage::engine::{config::*, core::StorageEngine};
    /// # let cfg = StorageConfig::with_endpoints(vec![EndpointConfig::new(
    /// #     "ep", std::path::Path::new("/tmp/x"),
    /// #     Media::Hdd, Durability::Durable, Tier::Warm)]);
    /// # let engine = StorageEngine::open(&cfg)?;
    /// # let store = LocalSchemaStore::new(&engine);
    /// let schema = EdgeTypeSchema::new("KNOWS");
    /// store.save_edge_type(&schema)?;
    /// # Ok::<_, Box<dyn std::error::Error>>(())
    /// ```
    fn save_edge_type(&self, schema: &EdgeTypeSchema) -> StoreResult<()>;

    /// List every declared label schema at its current revision.
    /// Returns one [`LabelSchema`] per active label, in arbitrary
    /// order (callers must sort if they need determinism). Labels
    /// whose pointer references a missing body are skipped with a
    /// `tracing::warn!` rather than aborting the whole listing.
    ///
    /// Used by background catalog work (TTL reaper, schema cache
    /// build-up, observability endpoints) that need to enumerate
    /// every label without knowing the names up front. Unlocks
    /// migration of `coordinode-query::ttl_reaper::discover_ttl_targets`
    /// off raw `schema:label:` prefix scans.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// # use coordinode_modality::{LocalSchemaStore, SchemaStore};
    /// # use coordinode_storage::engine::{config::*, core::StorageEngine};
    /// # let cfg = StorageConfig::with_endpoints(vec![EndpointConfig::new(
    /// #     "ep", std::path::Path::new("/tmp/x"),
    /// #     Media::Hdd, Durability::Durable, Tier::Warm)]);
    /// # let engine = StorageEngine::open(&cfg)?;
    /// # let store = LocalSchemaStore::new(&engine);
    /// for schema in store.list_labels()? {
    ///     println!("label {}", schema.name);
    /// }
    /// # Ok::<_, Box<dyn std::error::Error>>(())
    /// ```
    fn list_labels(&self) -> StoreResult<Vec<LabelSchema>>;

    /// List every declared edge type schema at its current revision.
    /// Symmetric to [`Self::list_labels`]. Returns one
    /// [`EdgeTypeSchema`] per active edge type, in arbitrary order.
    fn list_edge_types(&self) -> StoreResult<Vec<EdgeTypeSchema>>;

    // ── Transaction-threaded variants (query-execution path) ───────────────
    // The query layer reads/writes schema inside a statement transaction:
    // pointer + body resolve through the transaction (RYOW + OCC tracking in
    // MVCC mode). Same revision-indirection contract as the engine variants.

    /// Load the current label schema through a transaction (tracked read).
    /// `charge` pays for the definition before it is decoded, and is left with
    /// what the one returned holds; `None` for a caller held to no budget.
    ///
    /// # Errors
    ///
    /// A storage or decode failure, or [`StoreError::Budget`] with nothing
    /// decoded and the charge as it was.
    fn load_label_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<LabelSchema>>;

    /// Load the label schema as committed now, to write its next revision
    /// in `txn`: the commit is conditioned on that schema still being the
    /// current one, so a change committed in between refuses it rather than
    /// being overwritten. `StorageError::Conflict` while the commit that made
    /// the current one is still being applied: to be run again. `charge` pays
    /// for the definition as in [`Self::load_label_txn`].
    fn load_label_for_update_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<LabelSchema>>;

    /// The revision of the definition [`Self::load_label_for_update_txn`]
    /// would load, `None` without one, on the same condition: for a writer
    /// that already holds the definition it changes and asks only whether
    /// that one is still current. The definition is not read.
    fn label_revision_for_update_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
    ) -> StoreResult<Option<u64>>;

    /// Load the current edge type schema through a transaction (tracked
    /// read). `charge` pays for the definition as in
    /// [`Self::load_label_txn`].
    ///
    /// # Errors
    ///
    /// As [`Self::load_label_txn`].
    fn load_edge_type_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<EdgeTypeSchema>>;

    /// As [`Self::load_label_for_update_txn`], for an edge type.
    fn load_edge_type_for_update_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<EdgeTypeSchema>>;

    /// Persist a label schema (body + current-revision pointer) on the
    /// transaction's write buffer; applied atomically at commit.
    fn save_label_txn(&self, txn: &mut Transaction, schema: &LabelSchema) -> StoreResult<()>;

    /// Persist a revision that requires nothing of a node the current one
    /// does not (a constraint removed, or one moving from validating to
    /// active), without checking the stored nodes against it: they satisfy
    /// it because they satisfy the current one. A writer validated under the
    /// current revision is still refused at its commit, the pointer having
    /// moved; a concurrent change of the label's schema conflicts on it.
    fn save_label_admitting_txn(
        &self,
        txn: &mut Transaction,
        schema: &LabelSchema,
    ) -> StoreResult<()>;

    /// Persist a revision without checking the stored nodes against it at
    /// this commit: it carries a candidate the proof checks them against
    /// after it, or facts that refuse none. The commit does hold it to the
    /// labels it implies and to the types implying it. Writers validated
    /// under the current revision that are still on their way to the store
    /// are waited for or refused at this commit, so the proof reads every
    /// node they wrote; later ones read this revision and are held to the
    /// candidate.
    fn publish_candidate_txn(&self, txn: &mut Transaction, schema: &LabelSchema)
    -> StoreResult<()>;

    /// Drop a label (DROP TABLE / DROP label) by retiring its identity on the
    /// transaction. The body revisions are left in place but become
    /// unreachable, so the name resolves to "not declared" from the next read,
    /// and a label created under it later gets a new identity. Applied
    /// atomically at commit.
    fn drop_label_txn(&self, txn: &mut Transaction, name: &str) -> StoreResult<()>;

    /// The identity `name` is bound to, read through the transaction; when the
    /// name has no live binding there, the one the store holds now; `None`
    /// when it has neither, or when the transaction dropped the label
    /// itself. Never allocates one.
    ///
    /// The fallback is sound for any view: no record the view holds carries
    /// the name under another identity, since none was live there, and a
    /// write of this transaction that first used the label bound it outside
    /// the transaction, after its view was taken.
    fn label_id_txn(&self, txn: &Transaction, name: &str) -> StoreResult<Option<LabelId>>;

    /// Whether the transaction itself declared or dropped the label `name`:
    /// what the name is bound to is then the transaction's to say, not the
    /// store's.
    fn stages_label_binding(&self, txn: &Transaction, name: &str) -> bool;

    /// The identity `name` is bound to, allocating one in the transaction
    /// when it has none: for a catalog transaction declaring a label. Two
    /// attempts allocating for one name, or an allocation racing a label
    /// binding applied meanwhile, both write its binding, so one commits and
    /// the other runs again and finds it. A data write binds a label it uses
    /// for the first time outside its transaction instead.
    fn bind_label_txn(&self, txn: &mut Transaction, name: &str) -> StoreResult<LabelId>;

    /// The name identity `id` was allocated for; `None` when no label has
    /// that id. An identity record is written once, so the store's latest
    /// names an identity bound after the transaction's view as truly. A
    /// dropped label's identity keeps its name, so a record written before
    /// the drop still reads with it. `charge` pays for the name before it is
    /// copied out, and is left with its bytes.
    fn label_name_txn(
        &self,
        txn: &Transaction,
        id: LabelId,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<String>>;

    /// [`Self::label_id_txn`] at the latest committed state, for readers
    /// without a transaction.
    fn label_id(&self, name: &str) -> StoreResult<Option<LabelId>>;

    /// [`Self::label_name_txn`] at the latest committed state, for readers
    /// without a transaction.
    fn label_name(&self, id: LabelId) -> StoreResult<Option<String>>;

    /// Persist an edge type schema (body + pointer) on the transaction, whose
    /// commit checks the relationships already stored under the type against
    /// it: a definition that would change what identifies them, or a property
    /// rule they break, refuses the commit.
    fn save_edge_type_txn(&self, txn: &mut Transaction, schema: &EdgeTypeSchema)
    -> StoreResult<()>;

    /// Whether the relationship type `name` is known now, defined or used
    /// without a definition: what a write that stores one needs. Read at the
    /// latest committed state, since a name is registered outside the
    /// transaction that first uses it.
    fn edge_type_known(&self, name: &str) -> StoreResult<bool>;

    /// The name of every relationship type known now, defined or used without
    /// a definition, each once, in name order. Read at the latest committed
    /// state: a type is known before a relationship of it is stored, so the
    /// list names the type of every relationship a view taken before holds,
    /// and of every one a running transaction staged. `charge`, a statement's,
    /// pays for each name before it is copied.
    fn list_edge_type_names(
        &self,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Vec<String>>;

    /// The label that holds the constraint `name`, read through the
    /// transaction; `None` when no label has a constraint of that name.
    fn constraint_label_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
    ) -> StoreResult<Option<String>>;

    /// Record that `label` holds the constraint `name`, on the condition that
    /// no label holds it when the transaction commits: of two statements
    /// taking one name, one commits.
    fn claim_constraint_name_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        label: &str,
    ) -> StoreResult<()>;

    /// Release the constraint name `name`, on the condition that its record
    /// is still the one read now when the transaction commits.
    fn release_constraint_name_txn(&self, txn: &mut Transaction, name: &str) -> StoreResult<()>;
}

/// The catalog's list of `STORAGE COLUMNAR` tables, as the engine checks a
/// capture's table trees against it
/// ([`Deployment::set_catalog_inventory`](coordinode_storage::engine::core::Deployment::set_catalog_inventory)):
/// every declared label whose
/// schema is a columnar table, read from the store's current catalog.
#[derive(Debug, Default, Clone, Copy)]
pub struct CatalogTables;

impl coordinode_storage::engine::tree_set::CatalogInventory for CatalogTables {
    fn columnar_tables(
        &self,
        engine: &StorageEngine,
    ) -> coordinode_storage::error::StorageResult<Vec<String>> {
        let labels = LocalSchemaStore::new(engine)
            .list_labels()
            .map_err(|e| match e {
                crate::error::StoreError::Storage(e) => e,
                other => coordinode_storage::error::StorageError::Serialization(other.to_string()),
            })?;
        Ok(labels
            .into_iter()
            .filter(LabelSchema::is_columnar)
            .map(|schema| schema.name)
            .collect())
    }
}

/// CE single-shard implementation of [`SchemaStore`]. Operates
/// directly on a [`StorageEngine`]. Reads use point gets; writes use
/// a two-op [`WriteBatch`] for revision-body + pointer atomicity.
pub struct LocalSchemaStore<'a> {
    engine: &'a StorageEngine,
}

impl<'a> LocalSchemaStore<'a> {
    /// Wrap a storage engine for schema-store operations. Cheap: the
    /// store carries only a borrow.
    ///
    /// # Examples
    ///
    /// ```no_run
    /// use coordinode_modality::{LocalSchemaStore, SchemaStore};
    /// use coordinode_core::schema::definition::LabelSchema;
    /// # use coordinode_storage::engine::{config::*, core::StorageEngine};
    /// # let cfg = StorageConfig::with_endpoints(vec![EndpointConfig::new(
    /// #     "ep", std::path::Path::new("/tmp/store"),
    /// #     Media::Hdd, Durability::Durable, Tier::Warm,
    /// # )]);
    /// # let engine = StorageEngine::open(&cfg)?;
    /// let store = LocalSchemaStore::new(&engine);
    /// assert!(store.load_label("User")?.is_none());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn new(engine: &'a StorageEngine) -> Self {
        Self { engine }
    }

    /// Resolve a declaration in an already pinned read view. Does not choose
    /// a fresh snapshot or wait for unrelated commits. The caller retains
    /// the view and records schema dependencies if it later writes. `charge`
    /// pays for the definition as in [`SchemaStore::load_label_txn`].
    pub fn load_label_at(
        &self,
        snapshot: coordinode_storage::engine::StorageSnapshot,
        name: &str,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<LabelSchema>> {
        let pointer_key = encode_label_current_revision_key(name);
        let Some(binding) = self
            .engine
            .snapshot_get(&snapshot, Partition::Schema, &pointer_key)?
            .map(|bytes| decode_binding(name, &bytes))
            .transpose()?
        else {
            return Ok(None);
        };
        let revision = binding.declared_revision();
        if revision == 0 {
            return Ok(None);
        }
        let schema_key = encode_label_schema_key(binding.id, revision);
        self.engine
            .with_snapshot_value(&snapshot, Partition::Schema, &schema_key, |body| {
                let body = body.ok_or_else(|| missing_revision(name, revision))?;
                decode_label_charged(name, revision, body, charge).map(Some)
            })?
    }

    /// How the instances of edge type `name` are told apart, as `txn` reads the
    /// catalog, its own declarations included: `keep` takes what it needs of
    /// it, lent, and pays for that by the charge it is given. `None` for a type
    /// without a definition. The rest of the definition is neither decoded nor
    /// copied; [`SchemaStore::load_edge_type_txn`] gives it whole.
    ///
    /// # Errors
    ///
    /// A storage or decode failure; the budget of `charge` refuses the keys of
    /// the definition; what `keep` refuses.
    pub fn edge_type_identity_txn<T>(
        &self,
        txn: &mut Transaction,
        name: &str,
        charge: &mut MemoryCharge<'_>,
        keep: impl FnOnce(EdgeTypeIdentity<'_>, &mut MemoryCharge<'_>) -> StoreResult<T>,
    ) -> StoreResult<Option<T>> {
        // One key after the other, each looked up among the transaction's own
        // writes by a copy of it.
        let mut keys = charge.empty_like();
        // A revision is written after a ':' in no more than twenty digits.
        let around = EDGE_TYPE_CURRENT_REVISION_KEY_PREFIX
            .len()
            .max(EDGE_TYPE_SCHEMA_KEY_PREFIX.len() + 1 + 20);
        keys.grow(2 * (around + name.len()) as u64)?;
        Self::with_edge_type_body_txn(txn, name, |revision, body| {
            let identity = EdgeTypeSchema::identity_from_msgpack(body)
                .map_err(|e| undecodable_edge_type_body(name, revision, &e))?;
            keep(identity, charge)
        })
    }

    /// `read` of the encoded definition in force of edge type `name` and its
    /// revision, as `txn` reads the catalog; `None` for a type without one.
    fn with_edge_type_body_txn<T>(
        txn: &mut Transaction,
        name: &str,
        read: impl FnOnce(u64, &[u8]) -> StoreResult<T>,
    ) -> StoreResult<Option<T>> {
        let pointer_key = encode_edge_type_current_revision_key(name);
        let Some(revision) = Self::load_revision_pointer_txn(txn, &pointer_key, "edge type")?
        else {
            return Ok(None);
        };
        drop(pointer_key);
        let schema_key = encode_edge_type_schema_key(name, revision);
        txn.read_with(Partition::Schema, &schema_key, |body| {
            let body = body.ok_or_else(|| missing_edge_type_revision(name, revision))?;
            read(revision, body).map(Some)
        })?
    }

    /// The identity `name` is bound to as `snapshot` reads it; when it has no
    /// live binding there, the one the store holds now (see
    /// [`SchemaStore::label_id_txn`]); `None` when it has neither. For the
    /// statements of a view, which may have bound the name after it.
    pub fn label_id_at(
        &self,
        snapshot: coordinode_storage::engine::StorageSnapshot,
        name: &str,
    ) -> StoreResult<Option<LabelId>> {
        match self.label_id_bound_at(snapshot, name)? {
            Some(id) => Ok(Some(id)),
            None => self.label_id(name),
        }
    }

    /// The identity `name` is bound to as `snapshot` reads it, and `None` when
    /// it has no live binding there, whatever it is bound to now: every read
    /// of one snapshot gives the same.
    ///
    /// # Errors
    ///
    /// A storage or decode failure; the snapshot is no longer retained.
    pub fn label_id_bound_at(
        &self,
        snapshot: coordinode_storage::engine::StorageSnapshot,
        name: &str,
    ) -> StoreResult<Option<LabelId>> {
        let binding = self
            .engine
            .snapshot_get(
                &snapshot,
                Partition::Schema,
                &encode_label_current_revision_key(name),
            )?
            .map(|bytes| decode_binding(name, &bytes))
            .transpose()?;
        Ok(binding.and_then(|b| b.live_id()))
    }

    /// Label `id` as `snapshot` reads the catalog: the name it was allocated
    /// for, and the definition that name is bound to while the binding is
    /// still `id` (`None` for an implicit, retired or replaced identity).
    ///
    /// # Errors
    ///
    /// `Decode` for an id without an identity record: a stored record names
    /// only allocated labels.
    pub fn identity_at(
        &self,
        snapshot: coordinode_storage::engine::StorageSnapshot,
        id: LabelId,
    ) -> StoreResult<(String, Option<LabelSchema>)> {
        // An identity record is written once, so the latest one is the one
        // any view sees.
        let Some(name) = self.label_name(id)? else {
            return Err(StoreError::Decode {
                kind: "label identity",
                message: format!("label {id} has no identity record"),
            });
        };
        let schema = match self.label_id_at(snapshot, &name)? {
            Some(bound) if bound == id => self.load_label_at(snapshot, &name, None)?,
            _ => None,
        };
        Ok((name, schema))
    }

    /// What label `id` makes its nodes carry as `snapshot` reads the
    /// catalog: the name it was allocated for and, while that name is bound
    /// to `id` with a definition, its kind and implied labels, in force or
    /// with its candidate in force (`candidate`); as
    /// [`Self::identity_at`] would give them, without the rest of the
    /// definition. Every byte decoded is passed to `charge` before it is
    /// decoded: the name record's, and a bound of what the implications take.
    ///
    /// # Errors
    ///
    /// A storage or decode failure, an id without an identity record, or
    /// what `charge` returns.
    pub fn implication_facts_at(
        &self,
        snapshot: coordinode_storage::engine::StorageSnapshot,
        id: LabelId,
        candidate: bool,
        charge: &mut dyn FnMut(usize) -> StoreResult<()>,
    ) -> StoreResult<(
        String,
        Option<coordinode_core::schema::definition::ImplicationFacts>,
    )> {
        let name = self.label_name_charged(id, charge)?;
        let pointer_key = encode_label_current_revision_key(&name);
        let binding = self
            .engine
            .snapshot_get(&snapshot, Partition::Schema, &pointer_key)?
            .map(|bytes| decode_binding(&name, &bytes))
            .transpose()?;
        // A name not bound to `id` in the snapshot has no definition of it.
        let Some(revision) = binding.and_then(|binding| declared_revision_of(binding, id)) else {
            return Ok((name, None));
        };
        let facts = self.engine.with_snapshot_value(
            &snapshot,
            Partition::Schema,
            &encode_label_schema_key(id, revision),
            |body| decode_facts_charged(&name, revision, body, candidate, charge),
        )??;
        Ok((name, Some(facts)))
    }

    /// The name label `id` was allocated for, passed to `charge` before the
    /// one copy made of it.
    fn label_name_charged(
        &self,
        id: LabelId,
        charge: &mut dyn FnMut(usize) -> StoreResult<()>,
    ) -> StoreResult<String> {
        self.engine
            .with_latest_value(Partition::Schema, &label_id_key(id), |name| {
                let Some(name) = name else {
                    return Err(StoreError::Decode {
                        kind: "label identity",
                        message: format!("label {id} has no identity record"),
                    });
                };
                charge(name.len())?;
                decode_label_name(id, name, None)
            })?
    }

    /// [`SchemaStore::label_name`], `charge` paying for the name before it is
    /// copied out and left with its bytes.
    ///
    /// # Errors
    ///
    /// As [`SchemaStore::label_name`], and the budget's refusal.
    pub fn read_label_name(
        &self,
        id: LabelId,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<String>> {
        self.engine
            .with_latest_value(Partition::Schema, &label_id_key(id), |stored| {
                stored
                    .map(|name| decode_label_name(id, name, charge))
                    .transpose()
            })?
    }

    /// Whether `matches` holds for any declared label, given its name and how
    /// its rows are kept, by the catalog as committed now. The definitions
    /// are read at one view and where the store holds them: none is copied
    /// or decoded, so however long they are they take none of `budget`'s
    /// memory. Each label counts as one unit of its work.
    ///
    /// # Errors
    ///
    /// A storage or decode failure, or the budget's stop.
    pub fn any_label(
        &self,
        budget: &coordinode_core::budget::QueryBudget,
        matches: impl Fn(&str, RowFacts) -> bool,
    ) -> StoreResult<bool> {
        let (view, _pin) = self.pin_catalog_view();
        let mut work = coordinode_core::budget::BatchedWork::new(budget);
        for guard in
            self.engine
                .snapshot_prefix_iter(&view, Partition::Schema, LABEL_BINDING_PREFIX)?
        {
            let (key, binding) = guard.into_inner()?;
            work.add(1)?;
            let Ok(name) = std::str::from_utf8(&key[LABEL_BINDING_PREFIX.len()..]) else {
                tracing::warn!("skipping a non-UTF8 label name in the catalog");
                continue;
            };
            let binding = decode_binding(name, &binding)?;
            let revision = binding.declared_revision();
            // A name bound without a declaration has no definition.
            if revision == 0 {
                continue;
            }
            let body = encode_label_schema_key(binding.id, revision);
            let facts =
                self.engine
                    .with_snapshot_value(&view, Partition::Schema, &body, |body| {
                        let body = body.ok_or_else(|| missing_revision(name, revision))?;
                        LabelSchema::row_facts_from_msgpack(body)
                            .map_err(|e| undecodable_label_body(name, revision, &e))
                    })??;
            if matches(name, facts) {
                work.finish()?;
                return Ok(true);
            }
        }
        work.finish()?;
        Ok(false)
    }

    /// What label name `name` was bound to at system time `known_at`: the
    /// last binding its history holds from a commit at or before it; `None`
    /// when no commit had bound the name by then.
    ///
    /// One seek from `known_at` down, at the newest view: neither the bindings
    /// before the one found nor those after `known_at` are read.
    ///
    /// # Errors
    ///
    /// A storage failure, or a history record that does not decode.
    pub fn binding_known_at(
        &self,
        name: &str,
        known_at: coordinode_core::txn::timestamp::Timestamp,
    ) -> StoreResult<Option<LabelBinding>> {
        let prefix = encode_label_binding_history_prefix(name);
        let mut last = prefix.clone();
        last.extend_from_slice(&known_at.as_raw().to_be_bytes());
        let Some(guard) = self
            .engine
            .range_scan_rev(Partition::Schema, &prefix, &last)?
            .next()
        else {
            return Ok(None);
        };
        let (key, value) = guard
            .into_inner()
            .map_err(coordinode_storage::error::StorageError::from)?;
        let undecodable = || StoreError::Decode {
            kind: "label binding history",
            message: format!("a binding of '{name}' in its history does not decode"),
        };
        decode_label_binding_history_commit(name, &key).ok_or_else(undecodable)?;
        LabelBinding::decode(&value)
            .map(Some)
            .ok_or_else(undecodable)
    }

    /// The definition the commit at `commit_ts` bound label name `name` to,
    /// read from the name's history at exactly that commit, whatever the name
    /// is bound to since; `None` when that commit bound no such name or bound
    /// it to no definition, never an earlier binding in its place.
    ///
    /// # Errors
    ///
    /// A storage failure, a history record or body that does not decode, or
    /// a binding naming a revision whose body is missing.
    pub fn load_label_written_by(
        &self,
        name: &str,
        commit_ts: u64,
    ) -> StoreResult<Option<LabelSchema>> {
        let mut key = encode_label_binding_history_prefix(name);
        key.extend_from_slice(&commit_ts.to_be_bytes());
        let Some(value) = self.engine.get(Partition::Schema, &key)? else {
            return Ok(None);
        };
        let binding = LabelBinding::decode(&value).ok_or_else(|| StoreError::Decode {
            kind: "label binding history",
            message: format!("the binding of '{name}' at {commit_ts} does not decode"),
        })?;
        self.definition_bound_by(name, binding, None)
    }

    /// The commit that last changed the definition of label `name`; zero when
    /// it is not known, `None` for a name nothing binds.
    ///
    /// # Errors
    ///
    /// A storage failure.
    pub fn label_changed_at(&self, name: &str) -> StoreResult<Option<u64>> {
        Ok(self
            .engine
            .record_condition(Partition::Schema, &encode_label_current_revision_key(name))?)
    }

    /// The revision of the definition label `name` has now, zero for none.
    /// Read past every view: a commit in flight holds a view below changes
    /// already made.
    ///
    /// # Errors
    ///
    /// A storage failure, or a binding that does not decode.
    pub fn latest_label_revision(&self, name: &str) -> StoreResult<u64> {
        Ok(self
            .binding(name)?
            .map_or(0, |binding| binding.declared_revision()))
    }

    /// The commit that last changed the definition of edge type `name`, as
    /// [`Self::label_changed_at`].
    ///
    /// # Errors
    ///
    /// A storage failure.
    pub fn edge_type_changed_at(&self, name: &str) -> StoreResult<Option<u64>> {
        Ok(self.engine.record_condition(
            Partition::Schema,
            &encode_edge_type_current_revision_key(name),
        )?)
    }

    /// The definition `binding` of `name` names, whether or not it is the
    /// current one: `None` for a binding that declares nothing.
    fn definition_bound_by(
        &self,
        name: &str,
        binding: LabelBinding,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<LabelSchema>> {
        let revision = binding.declared_revision();
        if revision == 0 {
            return Ok(None);
        }
        self.revision_body(name, binding.id, revision, charge)?
            .ok_or_else(|| missing_revision(name, revision))
            .map(Some)
    }

    /// The body of one revision of label `id`, named `name`, which is written
    /// once and kept; `None` when none is stored.
    fn revision_body(
        &self,
        name: &str,
        id: LabelId,
        revision: u64,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<LabelSchema>> {
        let key = encode_label_schema_key(id, revision);
        self.engine
            .with_latest_value(Partition::Schema, &key, |body| {
                body.map(|body| decode_label_charged(name, revision, body, charge))
                    .transpose()
            })?
    }

    /// The definition `binding`, the latest of `name`, names. Read past every
    /// view, the binding may be of a commit still being applied, its body not
    /// there yet: a conflict to run again, never the definition before it.
    ///
    /// # Errors
    ///
    /// [`StorageError::Conflict`] then; [`StoreError::Decode`] when the
    /// commit is applied whole and left no such body.
    ///
    /// [`StorageError::Conflict`]: coordinode_storage::error::StorageError::Conflict
    fn latest_definition(
        &self,
        name: &str,
        binding: LabelBinding,
        mut charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<LabelSchema>> {
        let revision = binding.declared_revision();
        if revision == 0 {
            return Ok(None);
        }
        if let Some(definition) =
            self.revision_body(name, binding.id, revision, charge.as_deref_mut())?
        {
            return Ok(Some(definition));
        }
        // A view holds only commits applied whole.
        let (view, _pin) = self.pin_catalog_view();
        let viewed = self
            .engine
            .snapshot_get(
                &view,
                Partition::Schema,
                &encode_label_current_revision_key(name),
            )?
            .map(|bytes| decode_binding(name, &bytes))
            .transpose()?;
        if viewed == Some(binding) {
            // Applied since the body was looked for, or damaged.
            return self.load_label_at(view, name, charge);
        }
        Err(coordinode_storage::error::StorageError::Conflict.into())
    }

    /// Read what `name` is bound to for a change of its definition in `txn`
    /// with `read`, given the binding and whether it is `txn`'s own; the
    /// commit is conditioned on a stored one once `read` succeeded.
    fn read_for_update_txn<T>(
        &self,
        txn: &mut Transaction,
        name: &str,
        read: impl FnOnce(&mut Transaction, LabelBinding, bool) -> StoreResult<Option<T>>,
    ) -> StoreResult<Option<T>> {
        let pointer_key = encode_label_current_revision_key(name);
        // What the transaction made of the label itself is what it changes
        // next; the condition on the stored definition stands from its first
        // change.
        if txn.buffered(Partition::Schema, &pointer_key).is_some() {
            return match binding_at_key(txn, name, &pointer_key)? {
                Some(binding) => read(txn, binding, true),
                None => Ok(None),
            };
        }
        // Every change of a label's schema writes its pointer. Its value and
        // version are of one write, the latest: a view would stay below a
        // commit in flight and give the definition before one already made.
        let stored = self
            .engine
            .get_conditioned(Partition::Schema, &pointer_key)?;
        let version = stored.as_ref().map(|(_, version)| *version);
        let binding = stored
            .map(|(bytes, _)| decode_binding(name, &bytes))
            .transpose()?;
        let current = match binding {
            Some(binding) => read(txn, binding, false)?,
            None => None,
        };
        // A name bound implicitly (its first use, or the binding the caller
        // published before declaring it) carries no definition: the
        // declaration builds on that binding as read, even when it was
        // written after the transaction's snapshot. Any other binding, a
        // definition above all, is held to the snapshot as every write is.
        let implicit = binding.is_some_and(|b| b.state == BindingState::Implicit);
        match version {
            Some(version) if implicit => {
                txn.accept_condition_written_at(Partition::Schema, &pointer_key, version)?;
            }
            _ => txn.expect_condition(Partition::Schema, &pointer_key, version)?,
        }
        Ok(current)
    }

    /// [`SchemaStore::load_label_txn`] for a reader that only borrows the
    /// transaction: the definition with what a commit comes to depend on by
    /// having read it, which the reader states once it can.
    ///
    /// # Errors
    ///
    /// As [`SchemaStore::load_label_txn`].
    pub fn read_label_txn(
        &self,
        txn: &Transaction,
        name: &str,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<(Option<LabelSchema>, LabelDependence)> {
        let declared = declared_label_txn(txn, name)?;
        let mut dependence = LabelDependence {
            revision: declared.depends_on,
            candidate: None,
        };
        let Some((schema_key, revision)) = declared.body else {
            return Ok((None, dependence));
        };
        let schema = txn.read_with(Partition::Schema, &schema_key, |body| {
            let body = body.ok_or_else(|| missing_revision(name, revision))?;
            decode_label_charged(name, revision, body, charge)
        })??;
        if !declared.own_pointer && schema.candidate().is_some() {
            dependence.candidate = Some(revision);
        }
        Ok((Some(schema), dependence))
    }

    /// The definition label name `name` was bound to at system time
    /// `known_at`, read from its binding history and the revision that names:
    /// `None` when the name was bound to no definition then (an implicit or
    /// retired binding), and `Ok(None)` too when no commit had bound it.
    /// `charge` pays for the revision found, whatever the current one takes, as
    /// in [`SchemaStore::load_label_txn`].
    ///
    /// # Errors
    ///
    /// A storage failure, a history record or body that does not decode, a
    /// binding naming a revision whose body is missing, or the budget's
    /// refusal.
    pub fn load_label_known_at(
        &self,
        name: &str,
        known_at: coordinode_core::txn::timestamp::Timestamp,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<LabelSchema>> {
        match self.binding_known_at(name, known_at)? {
            Some(binding) => self.definition_bound_by(name, binding, charge),
            None => Ok(None),
        }
    }

    /// [`Self::implication_facts_at`] as the catalog stood at system time
    /// `known_at`, read from the retained binding history and the revision it
    /// names rather than from an operational snapshot: it answers however
    /// long ago `known_at` is. The facts in force only: a candidate published
    /// then was not yet the interpretation.
    ///
    /// # Errors
    ///
    /// As [`Self::implication_facts_at`]; and
    /// [`StoreError::HistoryUncovered`] when the name of `id` had no binding
    /// in its history by `known_at` although `id` was allocated for it: the
    /// interpretation then was never retained, and is not guessed.
    pub fn implication_facts_known_at(
        &self,
        known_at: coordinode_core::txn::timestamp::Timestamp,
        id: LabelId,
        charge: &mut dyn FnMut(usize) -> StoreResult<()>,
    ) -> StoreResult<(
        String,
        Option<coordinode_core::schema::definition::ImplicationFacts>,
    )> {
        let name = self.label_name_charged(id, charge)?;
        let Some(binding) = self.binding_known_at(&name, known_at)? else {
            return Err(StoreError::HistoryUncovered {
                what: format!("the binding of label '{name}' at {}", known_at.as_raw()),
            });
        };
        let Some(revision) = declared_revision_of(binding, id) else {
            return Ok((name, None));
        };
        // A revision's body is written once and kept, so the newest view
        // holds the one bound then.
        let facts = self.engine.with_latest_value(
            Partition::Schema,
            &encode_label_schema_key(id, revision),
            |body| decode_facts_charged(&name, revision, body, false, charge),
        )??;
        Ok((name, Some(facts)))
    }

    /// The identity `name` is bound to, binding an implicit one when it has
    /// none, committed at once: for an engine written without a proposal
    /// pipeline (a test, a tool, a direct-mode statement), deciding exactly as
    /// the ordered application of a label binding does.
    pub fn bind_label(&self, name: &str) -> StoreResult<LabelId> {
        if let Some(id) = self.binding(name)?.and_then(|b| b.live_id()) {
            return Ok(id);
        }
        self.register_name(GraphNameKind::Label, name)?;
        self.binding(name)?
            .and_then(|b| b.live_id())
            .ok_or_else(|| {
                StoreError::Invariant(format!(
                    "label '{name}' was not bound: the binding was refused"
                ))
            })
    }

    /// Make relationship type `name` known, committed at once, as
    /// [`Self::bind_label`] binds a label: for an engine written without a
    /// proposal pipeline.
    pub fn register_edge_type(&self, name: &str) -> StoreResult<()> {
        self.register_name(GraphNameKind::RelationshipType, name)?;
        if self.edge_type_known(name)? {
            return Ok(());
        }
        Err(StoreError::Invariant(format!(
            "relationship type '{name}' was not registered: the registration was refused"
        )))
    }

    /// Commit the registration of `name` as the ordered application decides
    /// it.
    fn register_name(&self, kind: GraphNameKind, name: &str) -> StoreResult<()> {
        // Written at the engine's latest version, never below a retirement.
        let effects = coordinode_storage::engine::metadata::name_registration_effects(
            self.engine,
            kind,
            &[name.to_owned()],
            u64::MAX,
        )?;
        let mut batch = WriteBatch::new(self.engine);
        for effect in effects {
            if let coordinode_core::txn::proposal::Mutation::Put { key, value, .. } = effect {
                batch.put(Partition::Schema, key, value);
            }
        }
        Ok(batch.commit()?)
    }

    /// Every label identity allocated so far with the name it was allocated
    /// for, in id order: what a background pass that names many records'
    /// labels reads once instead of once per label.
    pub fn label_names(&self) -> StoreResult<Vec<(LabelId, String)>> {
        let mut out = Vec::new();
        for guard in self.engine.prefix_scan(
            Partition::Schema,
            coordinode_core::schema::label_id::LABEL_ID_KEY_PREFIX,
        )? {
            let (key, value) = guard.into_inner()?;
            let Some(id) = coordinode_core::schema::label_id::decode_label_id_key(&key) else {
                return Err(StoreError::Decode {
                    kind: "label identity",
                    message: format!("{} bytes past the identity prefix", key.len()),
                });
            };
            out.push((id, decode_label_name(id, &value, None)?));
        }
        Ok(out)
    }

    /// Stage `binding` as what a dump binds label name `name` to, with the
    /// reverse implications of the definition it makes current: a reader of
    /// the catalog never finds the one without the other. `false`, and nothing
    /// staged, when the store does not hold that definition yet.
    ///
    /// `dumped` tells the identity the dump binds a name to: an implied name
    /// nothing binds here yet is bound to that one, so its own record finds
    /// the implication in place. A name the dump dropped stays bound while a
    /// type of this store implies it, as a drop of it would be refused.
    ///
    /// Where the name goes over to another identity, or loses the one it
    /// has, the commit answers for the types implying it being those read
    /// here: one declared meanwhile refuses it, and the load is run again.
    /// It answers for a definition agreeing with the labels it implies and
    /// with the types implying the name too, as they are committed then: one
    /// changed since the dump was checked refuses it. Stored nodes are not
    /// read. The records moved to another identity stay charged to `budget`, which
    /// the caller keeps as long as `txn`.
    ///
    /// # Errors
    ///
    /// A storage failure, a definition that does not decode, or the refusal of
    /// `budget`, after which `txn` commits nothing.
    pub fn restore_label_binding_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        binding: LabelBinding,
        dumped: &dyn Fn(&str) -> Option<LabelId>,
        budget: &std::sync::Arc<QueryBudget>,
    ) -> StoreResult<bool> {
        let key = encode_label_current_revision_key(name);
        let bound = binding_at_key(txn, name, &key)?;
        if bound == Some(binding) {
            return Ok(true);
        }
        let revision = binding.declared_revision();
        let mut paid = budget.empty_charge();
        let next = if revision == 0 {
            None
        } else {
            let body = encode_label_schema_key(binding.id, revision);
            let stored = txn.read_with(Partition::Schema, &body, |body| {
                body.map(|body| decode_label_charged(name, revision, body, Some(&mut paid)))
                    .transpose()
            })??;
            if stored.is_none() {
                return Ok(false);
            }
            stored
        };
        let previous = match bound {
            Some(bound) => implications_txn(txn, name, bound, &mut paid)?,
            None => None,
        };
        let previous = previous.as_ref().map(ImplicationOutcomes::declared);
        let was = bound.and_then(|b| b.live_id());
        let becomes = binding.live_id();
        if let Some(was) = was
            && becomes != Some(was)
        {
            let Some(becomes) = becomes else {
                if is_implied_txn(txn, was, budget)? {
                    return Ok(true);
                }
                claim_implying_types_complete(txn, was);
                stage_implied_by(self.engine, txn, was, previous, None)?;
                txn.put(Partition::Schema, &key, &binding.encode())?;
                txn.note_schema_change();
                return Ok(true);
            };
            // The types implying the name imply it under its new identity.
            move_implying_types(txn, was, becomes, budget)?;
            claim_implying_types_complete(txn, was);
            claim_implication_change(txn, was);
            claim_implication_change(txn, becomes);
            stage_implied_by(self.engine, txn, was, previous, None)?;
        }
        // Raw, as every record of a dump: the history of what a name was
        // bound to covers the bindings made here, not the dump's.
        txn.put(Partition::Schema, &key, &binding.encode())?;
        txn.note_schema_change();
        if let Some(becomes) = becomes {
            let previous = previous.filter(|_| was == Some(becomes));
            bind_implied_as_dumped(self, txn, next.as_ref(), dumped)?;
            let next = next.as_ref().map(LabelSchema::declared_implications);
            stage_implied_by(self.engine, txn, becomes, previous, next)?;
        }
        if next.is_some() {
            claim_publication(txn, name, revision);
        }
        Ok(true)
    }

    /// Stage `body`, a dump's label definition, at its key `key`. One that
    /// takes the place of the definition in force changes the reverse
    /// implications with it, and the commit answers for it agreeing with the
    /// labels and types linked to it; the same body changes nothing. `dumped`
    /// as in [`Self::restore_label_binding_txn`].
    ///
    /// # Errors
    ///
    /// A storage failure, or either body does not decode.
    pub fn restore_label_body_txn(
        &self,
        txn: &mut Transaction,
        key: &[u8],
        body: &[u8],
        dumped: &dyn Fn(&str) -> Option<LabelId>,
    ) -> StoreResult<()> {
        let stored = txn.get(Partition::Schema, key)?;
        if stored.as_deref() == Some(body) {
            return Ok(());
        }
        if let Some(stored) = stored {
            let decode = |bytes: &[u8]| {
                LabelSchema::from_msgpack(bytes).map_err(|e| StoreError::Decode {
                    kind: "label schema",
                    message: format!(
                        "decode {}: {e}",
                        coordinode_storage::error::printable_key(key)
                    ),
                })
            };
            let previous = decode(&stored)?;
            if let Some(binding) = binding_txn(txn, &previous.name)?
                && binding.declared_revision() != 0
                && encode_label_schema_key(binding.id, binding.revision) == key
            {
                let next = decode(body)?;
                bind_implied_as_dumped(self, txn, Some(&next), dumped)?;
                stage_implied_by(
                    self.engine,
                    txn,
                    binding.id,
                    Some(previous.declared_implications()),
                    Some(next.declared_implications()),
                )?;
                claim_publication(txn, &previous.name, binding.revision);
            }
        }
        txn.put(Partition::Schema, key, body)?;
        txn.note_schema_change();
        Ok(())
    }

    /// Why a label whose definition `txn` publishes would imply itself, with
    /// every definition staged on it in place; `None` when none would. Only
    /// the labels such a definition reaches are read, each as a dependence
    /// of the commit: none changes beside it, and where one changed past the
    /// view the commit searches again over what there is by then, refusing a
    /// cycle, or a way to a label not read here. Asked once everything is
    /// staged, for a publication not declared through DDL, which asks it of
    /// each declaration. `budget` pays for the search. The dependences outlive
    /// it with `txn`: `stated`, a charge on the same budget, pays for them,
    /// and is let go once `txn` is.
    ///
    /// # Errors
    ///
    /// A storage failure, a definition that does not decode, or what
    /// `budget` refused.
    pub fn published_implication_cycle_txn(
        &self,
        txn: &mut Transaction,
        budget: &QueryBudget,
        stated: &mut MemoryCharge<'_>,
    ) -> StoreResult<Option<LabelDeclarationError>> {
        let mut held = budget.empty_charge();
        let mut published: Vec<String> = Vec::new();
        for claim in txn.claims().claims() {
            if let ClaimScope::LabelSchema { label, .. } = &claim.scope
                && let ClaimPredicate::CandidatePublished { .. } = claim.predicate
            {
                // Four times its own size for a vector that doubles.
                held.grow((label.len() + 4 * size_of::<String>()) as u64)?;
                published.push(label.clone());
            }
        }
        // What the answer in hand holds: the one before it is let go by the
        // time the next is asked for.
        let mut read = budget.empty_charge();
        let mut dependences = PaidDependences::new(txn, stated);
        implication_cycle(published.iter().map(String::as_str), budget, move |name| {
            read.shrink(read.bytes());
            implication_outcomes_txn(txn, name, &mut read, &mut dependences)
        })
    }

    /// The binding of `name` at the latest committed state.
    fn binding(&self, name: &str) -> StoreResult<Option<LabelBinding>> {
        self.engine
            .get(Partition::Schema, &encode_label_current_revision_key(name))?
            .map(|bytes| decode_binding(name, &bytes))
            .transpose()
    }

    /// The revision the pointer at `key` names, as of `snapshot`.
    fn load_revision_pointer(
        &self,
        snapshot: &coordinode_storage::engine::StorageSnapshot,
        key: &[u8],
        kind: &'static str,
    ) -> StoreResult<Option<u64>> {
        self.engine
            .snapshot_get(snapshot, Partition::Schema, key)?
            .map(|bytes| decode_revision_pointer(kind, &bytes))
            .transpose()
    }

    /// Transaction-threaded revision pointer read (tracked).
    fn load_revision_pointer_txn(
        txn: &mut Transaction,
        key: &[u8],
        kind: &'static str,
    ) -> StoreResult<Option<u64>> {
        txn.get(Partition::Schema, key)?
            .map(|bytes| decode_revision_pointer(kind, &bytes))
            .transpose()
    }
}

/// The revision a pointer's stored bytes name.
fn decode_revision_pointer(kind: &'static str, bytes: &[u8]) -> StoreResult<u64> {
    let revision = bytes.try_into().map_err(|_| StoreError::Decode {
        kind,
        message: format!("revision pointer expected 8 bytes, got {}", bytes.len()),
    })?;
    Ok(u64::from_be_bytes(revision))
}

/// The definition of edge type `name` from its stored body at `revision`,
/// paid for as [`decode_label_charged`] pays for a label's.
fn decode_edge_type_charged(
    name: &str,
    revision: u64,
    body: &[u8],
    charge: Option<&mut MemoryCharge<'_>>,
) -> StoreResult<EdgeTypeSchema> {
    let decode = || {
        EdgeTypeSchema::from_msgpack(body)
            .map_err(|e| undecodable_edge_type_body(name, revision, &e))
    };
    let Some(charge) = charge else {
        return decode();
    };
    let bound = EdgeTypeSchema::decode_bound(body) as u64;
    charge.grow(bound)?;
    let decoded = decode();
    // What is decoded holds no more than the decoding took.
    let held = decoded.as_ref().map_or(0, EdgeTypeSchema::held_bytes);
    charge.shrink(bound - held);
    decoded
}

/// The pointer of edge type `name` naming a revision that is not stored.
fn missing_edge_type_revision(name: &str, revision: u64) -> StoreError {
    StoreError::Decode {
        kind: "edge type schema",
        message: format!("pointer for '{name}' references missing revision {revision}"),
    }
}

/// The encoded definition of an edge type cannot be read.
fn undecodable_edge_type_body(
    name: &str,
    revision: u64,
    error: &impl core::fmt::Display,
) -> StoreError {
    StoreError::Decode {
        kind: "edge type schema",
        message: format!("decode failed for '{name}' rev {revision}: {error}"),
    }
}

/// State that `txn` makes `revision` the schema of `label` (`0` removes it).
fn claim_activation(txn: &mut Transaction, label: &str, revision: u64) {
    let generation = txn.schema_generation();
    let scope = txn.label_schema_scope(label);
    txn.claim(Claim::new(
        scope,
        ClaimPredicate::SchemaActivated { revision },
        generation,
    ));
}

/// State that `txn` publishes `revision` as the schema of `label` without
/// answering for the stored nodes: its commit holds it to the labels it
/// implies and to the types implying it alone.
fn claim_publication(txn: &mut Transaction, label: &str, revision: u64) {
    let claim = Claim::new(
        txn.label_schema_scope(label),
        ClaimPredicate::CandidatePublished { revision },
        txn.schema_generation(),
    );
    txn.claim(claim);
}

/// The binding of `name` from its stored bytes.
fn decode_binding(name: &str, bytes: &[u8]) -> StoreResult<LabelBinding> {
    LabelBinding::decode(bytes).ok_or_else(|| StoreError::Decode {
        kind: "label binding",
        message: format!("binding of '{name}' is not one ({} bytes)", bytes.len()),
    })
}

/// A binding naming a definition revision that is not stored.
fn missing_revision(name: &str, revision: u64) -> StoreError {
    StoreError::Decode {
        kind: "label schema",
        message: format!("binding of '{name}' references missing revision {revision}"),
    }
}

/// The revision `binding` declares for `id`, or `None` when it is bound to
/// another identity or to one without a definition.
fn declared_revision_of(binding: LabelBinding, id: LabelId) -> Option<u64> {
    let revision = binding.declared_revision();
    (binding.live_id() == Some(id) && revision != 0).then_some(revision)
}

/// What revision `revision` of label `name` implies, from its stored `body`,
/// in force or with its candidate in force. A bound of what is decoded is
/// passed to `charge` before it is.
fn decode_facts_charged(
    name: &str,
    revision: u64,
    body: Option<&[u8]>,
    candidate: bool,
    charge: &mut dyn FnMut(usize) -> StoreResult<()>,
) -> StoreResult<coordinode_core::schema::definition::ImplicationFacts> {
    let body = body.ok_or_else(|| missing_revision(name, revision))?;
    let undecodable = |e| StoreError::Decode {
        kind: "label schema",
        message: format!("decode failed for '{name}' rev {revision}: {e}"),
    };
    charge(LabelSchema::implication_facts_bound(body).map_err(undecodable)?)?;
    LabelSchema::implication_facts_from_msgpack(body, candidate).map_err(undecodable)
}

/// A stored label definition.
fn decode_label_body(name: &str, revision: u64, bytes: &[u8]) -> StoreResult<LabelSchema> {
    LabelSchema::from_msgpack(bytes).map_err(|e| undecodable_label_body(name, revision, &e))
}

/// [`decode_label_body`] with `charge` paying for the definition before it is
/// decoded, and left with what the one returned holds. Refused, or with a body
/// that does not decode, the charge is as it was.
fn decode_label_charged(
    name: &str,
    revision: u64,
    bytes: &[u8],
    charge: Option<&mut MemoryCharge<'_>>,
) -> StoreResult<LabelSchema> {
    let Some(charge) = charge else {
        return decode_label_body(name, revision, bytes);
    };
    let bound = LabelSchema::decode_bound(bytes) as u64;
    charge.grow(bound)?;
    let decoded = decode_label_body(name, revision, bytes);
    // What is decoded holds no more than the decoding took.
    let held = decoded.as_ref().map_or(0, LabelSchema::held_bytes);
    charge.shrink(bound - held);
    decoded
}

/// A stored label definition that does not decode.
fn undecodable_label_body(name: &str, revision: u64, e: &rmp_serde::decode::Error) -> StoreError {
    StoreError::Decode {
        kind: "label schema",
        message: format!("decode failed for '{name}' rev {revision}: {e}"),
    }
}

/// What the stored definition `body` implies, `charge` paying for the names
/// before they are taken out of it.
fn decode_implications_charged(
    name: &str,
    revision: u64,
    body: &[u8],
    charge: &mut MemoryCharge<'_>,
) -> StoreResult<ImplicationOutcomes> {
    let undecodable = |e| undecodable_label_body(name, revision, &e);
    let bound = LabelSchema::implication_facts_bound(body).map_err(undecodable)?;
    charge.grow(bound as u64)?;
    LabelSchema::implication_outcomes_from_msgpack(body).map_err(undecodable)
}

/// The encoded definition `schema`, paid for by `charge` before it is made.
fn encode_label_body(schema: &LabelSchema, charge: &mut MemoryCharge<'_>) -> StoreResult<Vec<u8>> {
    let unencodable = |e| StoreError::Decode {
        kind: "label schema",
        message: format!("encode '{}': {e}", schema.name),
    };
    let len = schema.encoded_len().map_err(unencodable)?;
    charge.grow(len as u64)?;
    let mut body = Vec::with_capacity(len);
    rmp_serde::encode::write(&mut body, schema).map_err(unencodable)?;
    Ok(body)
}

/// The binding of `name` as `txn` sees it.
fn binding_txn(txn: &Transaction, name: &str) -> StoreResult<Option<LabelBinding>> {
    binding_at_key(txn, name, &encode_label_current_revision_key(name))
}

/// [`binding_txn`] for a caller that already holds the binding's key.
fn binding_at_key(txn: &Transaction, name: &str, key: &[u8]) -> StoreResult<Option<LabelBinding>> {
    // Decoded where the stored value is held: no copy of it is made.
    txn.read_with(Partition::Schema, key, |bytes| {
        bytes.map(|bytes| decode_binding(name, bytes)).transpose()
    })?
}

/// The definition of a label as a transaction sees it, before its body is
/// read.
struct DeclaredLabel {
    /// The identity the name is bound to; `None` for a name bound to none.
    id: Option<LabelId>,
    /// Where the body is stored and its revision; `None` without a
    /// definition.
    body: Option<(Vec<u8>, u64)>,
    /// Whether the attempt staged the binding naming it itself.
    own_pointer: bool,
    /// The revision the attempt read from the store, `0` for no definition,
    /// which its commit depends on; `None` for what it staged itself. The
    /// reader states it.
    depends_on: Option<u64>,
}

/// What the commit of a transaction that read a label's definition depends on,
/// for the reader to state with [`Self::note`] once it can change the
/// transaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use = "a definition read without its dependence lets a write land under a changed one"]
pub struct LabelDependence {
    /// The revision read from the store, `0` for no definition; `None` for
    /// what the transaction staged itself.
    revision: Option<u64>,
    /// The revision whose candidate a write is held to as well.
    candidate: Option<u64>,
}

impl LabelDependence {
    /// State it on `txn`, which read label `name`: for the interpretation of
    /// what it writes from then on.
    pub fn note(self, txn: &mut Transaction, name: &str) {
        if let Some(revision) = self.revision {
            txn.note_label_schema_read(name, revision);
        }
        // A write under a schema whose candidate is being proved is held to
        // the candidate as well, since the proof never sees it.
        if let Some(revision) = self.candidate {
            txn.note_label_candidate_read(name, revision);
        }
    }
}

/// Find the definition of label `name` that `txn` sees.
fn declared_label_txn(txn: &Transaction, name: &str) -> StoreResult<DeclaredLabel> {
    let pointer_key = encode_label_current_revision_key(name);
    // A schema this attempt staged itself is covered by its own
    // activation; one it read from the store is what its writes are
    // validated under, and has to still be there when they land.
    // A binding this attempt allocated itself conflicts with any other
    // writer of it, a declaration included.
    let own_pointer = txn.buffered(Partition::Schema, &pointer_key).is_some();
    let binding = binding_at_key(txn, name, &pointer_key)?;
    let id = binding.and_then(|b| b.live_id());
    let revision = binding.map_or(0, |b| b.declared_revision());
    let Some(binding) = binding.filter(|_| revision != 0) else {
        return Ok(DeclaredLabel {
            id,
            body: None,
            own_pointer,
            depends_on: (!own_pointer).then_some(0),
        });
    };
    let schema_key = encode_label_schema_key(binding.id, revision);
    let stored = !own_pointer && txn.buffered(Partition::Schema, &schema_key).is_none();
    Ok(DeclaredLabel {
        id,
        body: Some((schema_key, revision)),
        own_pointer,
        depends_on: stored.then_some(revision),
    })
}

/// The dependences on label definitions a transaction known to write takes
/// on, stated as conditions of its commit at once: kept as reads, each would
/// be copied into them there. `charge` pays for each before it is stated,
/// twice over: while the transaction commits, the table of attempts in
/// flight holds a copy of its conditions. Until then that half covers the
/// set moving as it grows.
struct PaidDependences<'c, 'b> {
    charge: &'c mut MemoryCharge<'b>,
    /// The conditions the transaction held before, not paid for here.
    before: usize,
    /// What `charge` holds for the room of the set, the names apart.
    paid_room: u64,
    /// Conditions the set has paid room for.
    room: usize,
}

impl<'c, 'b> PaidDependences<'c, 'b> {
    /// The transaction's own set and the table's copy of it.
    const COPIES: u64 = 2;
    /// The least room taken at once.
    const FEWEST: usize = 16;

    fn new(txn: &Transaction, charge: &'c mut MemoryCharge<'b>) -> Self {
        Self {
            charge,
            before: txn.claims().len(),
            paid_room: 0,
            room: 0,
        }
    }

    /// Have the commit of `txn` depend on `predicate` holding of the
    /// definition of label `name`.
    fn state(
        &mut self,
        txn: &mut Transaction,
        name: &str,
        predicate: ClaimPredicate,
    ) -> StoreResult<()> {
        if self.room == 0 {
            // Doubling, so a condition is moved a bounded number of times.
            let held = txn.claims().len();
            let more = held.max(Self::FEWEST);
            let whole = |claims| ClaimSet::new().room_for(claims) as u64;
            let room = Self::COPIES * (whole(held + more) - whole(self.before));
            self.charge.grow(room - self.paid_room)?;
            self.paid_room = room;
            txn.reserve_claims(more)?;
            self.room = more;
        }
        let named = Self::COPIES * name.len() as u64;
        self.charge.grow(named)?;
        let claim = Claim::new(
            txn.label_schema_scope(name),
            predicate,
            txn.schema_generation(),
        );
        if txn.claim(claim) {
            self.room -= 1;
        } else {
            self.charge.shrink(named);
        }
        Ok(())
    }
}

/// What label `name` implies as `txn` sees it, under each outcome of its
/// candidate. The commit depends on what a search for a cycle over these
/// answers concludes, not on each definition staying as it is; the nodes
/// `txn` writes answer to a candidate as after
/// [`SchemaStore::load_label_txn`]. Read where the stored definition is held:
/// only the implied names are taken out of it, and `charge` pays for them
/// before they are.
fn implication_outcomes_txn(
    txn: &mut Transaction,
    name: &str,
    charge: &mut MemoryCharge<'_>,
    dependences: &mut PaidDependences<'_, '_>,
) -> StoreResult<Option<ImplicationOutcomes>> {
    let declared = declared_label_txn(txn, name)?;
    if let Some(revision) = declared.depends_on {
        let id = declared.id;
        dependences.state(txn, name, ClaimPredicate::ImplicationsRead { id, revision })?;
    }
    let Some((schema_key, revision)) = declared.body else {
        return Ok(None);
    };
    let implications = txn.read_with(Partition::Schema, &schema_key, |body| {
        let body = body.ok_or_else(|| missing_revision(name, revision))?;
        decode_implications_charged(name, revision, body, charge)
    })??;
    // As for the whole definition: a write under a candidate being proved is
    // held to it as well.
    if !declared.own_pointer && implications.has_candidate() {
        dependences.state(txn, name, ClaimPredicate::CandidateAdmits { revision })?;
    }
    Ok(Some(implications))
}

/// Allocate a new identity for `name` on `txn`, a catalog transaction: the
/// identity after the newest issued, as the store holds it now, and its
/// write-once record. An attempt racing another allocation, or a label
/// binding applied meanwhile, writes the same record or the same binding,
/// so it is a write conflict its catalog commit retries, then finding the
/// identity bound.
fn allocate_label_id_txn(
    engine: &StorageEngine,
    txn: &mut Transaction,
    name: &str,
) -> StoreResult<LabelId> {
    use coordinode_storage::engine::metadata::{label_frontier, next_label_id};
    let mut id = next_label_id(label_frontier(engine)?)?;
    // Identities this transaction allocated itself are past the store's
    // newest record: skip them.
    while txn.get(Partition::Schema, &label_id_key(id))?.is_some() {
        id = id
            .next()
            .ok_or_else(|| StoreError::Invariant("the label id space is exhausted".into()))?;
    }
    txn.put(Partition::Schema, &label_id_key(id), name.as_bytes())?;
    Ok(id)
}

/// The identity of `name`, `bound` as `txn` sees it: that binding's when it is
/// live, else the one the store holds now. A name the transaction dropped
/// itself has none, though the store still shows the label being dropped.
fn live_or_stored_id(
    engine: &StorageEngine,
    txn: &Transaction,
    name: &str,
    bound: Option<LabelBinding>,
) -> StoreResult<Option<LabelId>> {
    if let Some(id) = bound.and_then(|b| b.live_id()) {
        return Ok(Some(id));
    }
    if stages_binding(txn, name) {
        return Ok(None);
    }
    LocalSchemaStore::new(engine).label_id(name)
}

/// Whether `txn` itself declared or dropped the label `name`. Every such
/// change is noted as one of the schema, so a transaction that made none
/// answers without a key to look for.
fn stages_binding(txn: &Transaction, name: &str) -> bool {
    txn.has_schema_changes()
        && txn
            .buffered(Partition::Schema, &encode_label_current_revision_key(name))
            .is_some()
}

/// Stage `schema` as the current definition of its label on `txn`: under
/// the identity its name is bound to, or a new one when the name has none
/// or was dropped.
fn stage_label_definition(
    engine: &StorageEngine,
    txn: &mut Transaction,
    schema: &LabelSchema,
) -> StoreResult<()> {
    let budget = WriteBudget::of(txn);
    let mut encoded = budget.get().empty_charge();
    let body = encode_label_body(schema, &mut encoded)?;
    // The binding is read as allocation reads the newest identity: past the
    // transaction's view when the name was bound since (a first use binds it
    // outside any transaction). Reading the two at different points could
    // give one name a second identity.
    let bound = binding_txn(txn, &schema.name)?;
    let mut paid = budget.get().empty_charge();
    let previous = match bound {
        Some(binding) => implications_txn(txn, &schema.name, binding, &mut paid)?,
        None => None,
    };
    let live = live_or_stored_id(engine, txn, &schema.name, bound)?;
    let id = match live {
        Some(id) => id,
        None => allocate_label_id_txn(engine, txn, &schema.name)?,
    };
    txn.put(
        Partition::Schema,
        &encode_label_schema_key(id, schema.schema_revision),
        &body,
    )?;
    // Staged, the transaction holds and pays for a copy of its own.
    drop(body);
    drop(encoded);
    let binding = LabelBinding {
        id,
        revision: schema.schema_revision,
        state: BindingState::Declared,
    };
    bind_name_txn(txn, &schema.name, binding)?;
    let previous = previous.as_ref().map(ImplicationOutcomes::declared);
    stage_implied_by(
        engine,
        txn,
        id,
        previous,
        Some(schema.declared_implications()),
    )
}

/// The definition `binding` of `name` names, as `txn` sees it; `None` for a
/// binding that declares nothing. `charge` pays for it as in
/// [`decode_label_charged`].
fn definition_txn(
    txn: &mut Transaction,
    name: &str,
    binding: LabelBinding,
    charge: Option<&mut MemoryCharge<'_>>,
) -> StoreResult<Option<LabelSchema>> {
    let revision = binding.declared_revision();
    if revision == 0 {
        return Ok(None);
    }
    let key = encode_label_schema_key(binding.id, revision);
    txn.read_with(Partition::Schema, &key, |body| {
        let body = body.ok_or_else(|| missing_revision(name, revision))?;
        decode_label_charged(name, revision, body, charge).map(Some)
    })?
}

/// What the definition [`definition_txn`] gives implies: the names alone are
/// taken out of it, and paid for before they are.
fn implications_txn(
    txn: &mut Transaction,
    name: &str,
    binding: LabelBinding,
    charge: &mut MemoryCharge<'_>,
) -> StoreResult<Option<ImplicationOutcomes>> {
    let revision = binding.declared_revision();
    if revision == 0 {
        return Ok(None);
    }
    let key = encode_label_schema_key(binding.id, revision);
    txn.read_with(Partition::Schema, &key, |body| {
        let body = body.ok_or_else(|| missing_revision(name, revision))?;
        decode_implications_charged(name, revision, body, charge).map(Some)
    })?
}

/// What replacing `previous` by `next` changes among a type's recorded
/// implications: each label with the state its record gets, `None` where the
/// record goes. An implication both hold in the same state is not among them.
/// `charge` pays for the comparison and the list, and is left with both.
fn changed_implications<'a>(
    previous: Option<DeclaredImplications<'a>>,
    next: Option<DeclaredImplications<'a>>,
    charge: &mut MemoryCharge<'_>,
) -> StoreResult<Vec<(&'a str, Option<ImplicationState>)>> {
    for declared in [&previous, &next].into_iter().flatten() {
        charge.grow(tree_bytes::<&str, ImplicationState>(declared.names()))?;
    }
    let mut before = previous.map(|p| p.states()).unwrap_or_default();
    let after = next.map(|n| n.states()).unwrap_or_default();
    let mut changed = Vec::new();
    for (label, state) in after {
        if before.remove(label) != Some(state) {
            push_charged(&mut changed, (label, Some(state)), charge)?;
        }
    }
    reserve_charged(&mut changed, before.len(), charge)?;
    changed.extend(before.into_keys().map(|label| (label, None)));
    Ok(changed)
}

/// Stage the reverse implication records of type `child` as its definition
/// goes from `previous` to `next` (`None` once dropped): only the changed
/// ones are written, each under the identity the implied name is bound to,
/// which a name nothing binds yet gets here.
fn stage_implied_by(
    engine: &StorageEngine,
    txn: &mut Transaction,
    child: LabelId,
    previous: Option<DeclaredImplications<'_>>,
    next: Option<DeclaredImplications<'_>>,
) -> StoreResult<()> {
    let store = LocalSchemaStore::new(engine);
    let budget = WriteBudget::of(txn);
    let mut paid = budget.get().empty_charge();
    for (label, state) in changed_implications(previous, next, &mut paid)? {
        let parent = match state {
            Some(state) => {
                let parent = store.bind_label_txn(txn, label)?;
                txn.put(
                    Partition::Schema,
                    &implied_by_key(parent, child),
                    &state.encode(),
                )?;
                parent
            }
            None => {
                // An implied label is not dropped while a type implies it, so
                // its name still holds the identity the record is under.
                let parent = binding_txn(txn, label)?.ok_or_else(|| {
                    StoreError::Invariant(format!("implied label '{label}' has no identity"))
                })?;
                txn.delete(Partition::Schema, &implied_by_key(parent.id, child))?;
                parent.id
            }
        };
        claim_implication_change(txn, parent);
    }
    Ok(())
}

/// State that `txn` changes which types imply label `parent`.
fn claim_implication_change(txn: &mut Transaction, parent: LabelId) {
    let claim = Claim::new(
        txn.implying_types_scope(parent),
        ClaimPredicate::ImplicationChanged,
        txn.schema_generation(),
    );
    txn.claim(claim);
}

/// Hold `txn` to the types implying label `parent` being those its view
/// shows, none included.
fn claim_implying_types_complete(txn: &mut Transaction, parent: LabelId) {
    let claim = Claim::new(
        txn.implying_types_scope(parent),
        ClaimPredicate::ImplyingTypesComplete,
        txn.schema_generation(),
    );
    txn.claim(claim);
}

/// Whether some type implies label `parent`, as `txn` sees it: the first
/// record answers.
fn is_implied_txn(txn: &Transaction, parent: LabelId, budget: &QueryBudget) -> StoreResult<bool> {
    let start = implied_by_prefix(parent);
    // Past every record of the label: each is its prefix and four bytes.
    let end = [start.as_slice(), &[0xFF; 5]].concat();
    let mut implied = false;
    txn.range_for_each(Partition::Schema, &start, &end, budget, |_, _| {
        implied = true;
        Ok::<_, StoreError>(std::ops::ControlFlow::Break(()))
    })?;
    Ok(implied)
}

/// Read the reverse implications of label `parent` as `txn` sees them, its
/// own staged ones included, into `into`; `held` pays for the room they take.
fn read_implying_types(
    txn: &Transaction,
    parent: LabelId,
    budget: &QueryBudget,
    into: &mut Vec<(LabelId, ImplicationState)>,
    held: &mut MemoryCharge<'_>,
) -> StoreResult<()> {
    txn.prefix_for_each(
        Partition::Schema,
        &implied_by_prefix(parent),
        budget,
        |key, value| {
            let record = decode_implied_by_key(key)
                .and_then(|(_, child)| Some((child, ImplicationState::decode(value)?)))
                .ok_or_else(|| StoreError::Decode {
                    kind: "reverse implication",
                    message: format!(
                        "a record of label {parent} has a key of {} and a value of {} bytes",
                        key.len(),
                        value.len()
                    ),
                })?;
            if into.len() == into.capacity() {
                let more = into.len().max(4);
                held.grow((more * core::mem::size_of_val(&record)) as u64)?;
                into.reserve_exact(more);
            }
            into.push(record);
            Ok::<_, StoreError>(())
        },
    )
}

/// Stage the reverse implications of label `from` under `to` instead. The
/// list read first is charged to `budget` while it is held, the staged
/// records until `budget` is let go.
fn move_implying_types(
    txn: &mut Transaction,
    from: LabelId,
    to: LabelId,
    budget: &std::sync::Arc<QueryBudget>,
) -> StoreResult<()> {
    let mut held = budget.empty_charge();
    let mut moving: Vec<(LabelId, ImplicationState)> = Vec::new();
    read_implying_types(txn, from, budget, &mut moving, &mut held)?;
    let before = txn.write_budget();
    txn.charge_writes_to(Some(std::sync::Arc::clone(budget)));
    for (child, state) in moving {
        txn.delete(Partition::Schema, &implied_by_key(from, child))?;
        txn.put(
            Partition::Schema,
            &implied_by_key(to, child),
            &state.encode(),
        )?;
    }
    txn.charge_writes_to(before);
    Ok(())
}

/// Bind each name the dumped definition `schema` implies, and nothing binds
/// here, to the identity the dump binds it to: its own record comes later or
/// never, and the identity it is recorded under must be the dump's. A name
/// the dump does not bind is left for an ordinary allocation.
fn bind_implied_as_dumped(
    store: &LocalSchemaStore<'_>,
    txn: &mut Transaction,
    schema: Option<&LabelSchema>,
    dumped: &dyn Fn(&str) -> Option<LabelId>,
) -> StoreResult<()> {
    let Some(schema) = schema else {
        return Ok(());
    };
    // One both lists name is bound the second time it comes.
    for implied in schema.declared_implications().labels() {
        if store.label_id_txn(txn, implied)?.is_some() {
            continue;
        }
        let Some(id) = dumped(implied) else {
            continue;
        };
        txn.put(Partition::Schema, &label_id_key(id), implied.as_bytes())?;
        let binding = LabelBinding {
            id,
            revision: 0,
            state: BindingState::Implicit,
        };
        txn.put(
            Partition::Schema,
            &encode_label_current_revision_key(implied),
            &binding.encode(),
        )?;
    }
    Ok(())
}

/// Stage `binding` as what label name `name` is bound to, and keep it in the
/// name's binding history under the commit: the interpretation a retained
/// system time reads is the one bound then, not the one bound now.
fn bind_name_txn(txn: &mut Transaction, name: &str, binding: LabelBinding) -> StoreResult<()> {
    let encoded = binding.encode();
    txn.put(
        Partition::Schema,
        &encode_label_current_revision_key(name),
        &encoded,
    )?;
    // A transaction writing straight to the engine commits at no system
    // time to keep the binding under: like a batch's, its binding stays out
    // of the history, which then reports it as uncovered rather than read.
    if txn.is_mvcc() {
        txn.put_stamped(
            Partition::Schema,
            &encode_label_binding_history_prefix(name),
            &encoded,
        )?;
    }
    Ok(())
}

/// The name an identity record holds, `charge` paying for it before it is
/// copied out.
fn decode_label_name(
    id: LabelId,
    bytes: &[u8],
    charge: Option<&mut MemoryCharge<'_>>,
) -> StoreResult<String> {
    let name = core::str::from_utf8(bytes).map_err(|e| StoreError::Decode {
        kind: "label identity",
        message: format!("name of label {id}: {e}"),
    })?;
    if let Some(charge) = charge {
        charge.grow(name.len() as u64)?;
    }
    Ok(name.to_owned())
}

/// Whether edge type `schema` may be stored, asked by every writer of a
/// definition. One whose identity is unresolved, or is not what its properties
/// resolve to, gives its writers no key shape to agree on. A declared type is
/// not registered before its first relationship, so its name is judged here
/// for those too.
fn check_storable(schema: &EdgeTypeSchema) -> StoreResult<()> {
    validate_graph_names(GraphNameKind::RelationshipType, &[schema.name.as_str()])?;
    schema.check_identity().map_err(StoreError::Invariant)
}

/// The stored body of edge type `schema`.
fn edge_type_body(schema: &EdgeTypeSchema) -> StoreResult<Vec<u8>> {
    check_storable(schema)?;
    schema.to_msgpack().map_err(|e| unencodable(schema, &e))
}

fn unencodable(schema: &EdgeTypeSchema, e: &rmp_serde::encode::Error) -> StoreError {
    StoreError::Decode {
        kind: "edge type schema",
        message: format!("encode '{}': {e}", schema.name),
    }
}

/// The writes that keep edge type `schema`'s cardinality profile beside its
/// definition: the profile to store (`None` to remove it), and the
/// constraints the previous profile kept counts for that this definition
/// no longer declares, whose counts and coverage go with it. A constraint
/// declared again later starts from a rebuild, never from counts that
/// stopped changing while it was gone.
struct ProfileWrites {
    profile: Option<Vec<u8>>,
    withdrawn: Vec<coordinode_core::graph::cardinality::CardinalityDescriptor>,
}

fn profile_writes(previous: Option<&[u8]>, schema: &EdgeTypeSchema) -> StoreResult<ProfileWrites> {
    use coordinode_core::graph::cardinality::CardinalityProfile;

    let previous = match previous {
        Some(bytes) => {
            Some(
                CardinalityProfile::from_msgpack(bytes).map_err(|e| StoreError::Decode {
                    kind: "edge type cardinality profile",
                    message: format!("decode '{}': {e}", schema.name),
                })?,
            )
        }
        None => None,
    };
    let profile = schema.cardinality_profile();
    // A count belongs to its descriptor's key, not to its bound: changing
    // only the bound keeps the counts.
    let kept: Vec<Vec<u8>> = profile
        .iter()
        .flat_map(|p| p.descriptors.iter().map(|d| d.counter_prefix()))
        .collect();
    let withdrawn = previous
        .map(|p| p.descriptors)
        .unwrap_or_default()
        .into_iter()
        .filter(|d| !kept.contains(&d.counter_prefix()))
        .collect();
    let profile = profile
        .map(|p| {
            p.to_msgpack().map_err(|e| StoreError::Decode {
                kind: "edge type cardinality profile",
                message: format!("encode '{}': {e}", schema.name),
            })
        })
        .transpose()?;
    Ok(ProfileWrites { profile, withdrawn })
}

/// The exclusive end of the counts under `prefix`: each is the prefix and an
/// eight-byte node, so nine 0xFF bytes past the prefix are beyond them all.
fn counts_end(prefix: &[u8]) -> Vec<u8> {
    let mut end = prefix.to_vec();
    end.extend_from_slice(&[0xFF; 9]);
    end
}

impl LocalSchemaStore<'_> {
    /// The view a read of the catalog alone takes, pinned: complete, and not
    /// below a commit in flight whose one effect is a node row, which changes
    /// no definition. Every other commit in flight holds it below. For a
    /// reader of definitions, bindings and implications that reads no node.
    pub fn pin_catalog_view(
        &self,
    ) -> (
        coordinode_storage::engine::StorageSnapshot,
        Option<coordinode_storage::engine::coordinator::SnapshotPin>,
    ) {
        let node_trees = crate::node::LocalNodeStore::row_trees(self.engine);
        self.engine
            .pin_view_for_scan(coordinode_storage::engine::pending::NodeScan {
                trees: &node_trees,
                prefix: None,
            })
    }

    /// Every type from which one of `labels` can be reached by `IMPLIES`, by
    /// the definitions in force or by candidates still being proved, as the
    /// view at `view` holds the catalog: `labels` themselves among them, each
    /// type once, in id order. Which of them imply a label under one
    /// interpretation is for the caller to judge. Reads the reverse
    /// implications of the types it reaches and no other part of the catalog.
    /// The caller holds the view.
    ///
    /// # Errors
    ///
    /// A storage failure, or a reverse implication record that is not one.
    pub fn implying_types_at(
        &self,
        view: coordinode_storage::engine::StorageSnapshot,
        labels: &[LabelId],
    ) -> StoreResult<Vec<LabelId>> {
        let mut reached: std::collections::BTreeSet<LabelId> = labels.iter().copied().collect();
        let mut pending: Vec<LabelId> = reached.iter().copied().collect();
        while let Some(parent) = pending.pop() {
            for guard in self.engine.snapshot_prefix_iter(
                &view,
                Partition::Schema,
                &implied_by_prefix(parent),
            )? {
                let (key, _) = guard.into_inner()?;
                let Some((_, child)) = decode_implied_by_key(&key) else {
                    return Err(StoreError::Decode {
                        kind: "reverse implication",
                        message: format!("a record of label {parent} has {} bytes", key.len()),
                    });
                };
                if reached.insert(child) {
                    pending.push(child);
                }
            }
        }
        Ok(reached.into_iter().collect())
    }

    /// [`Self::implying_types_at`] of the one label, as `txn` sees the
    /// catalog, and held to it: the commit is refused when a type has joined
    /// or left the set since the view, a label no type implied included. What
    /// is read is charged to `budget`, the answer until the query ends.
    ///
    /// # Errors
    ///
    /// A storage failure, a reverse implication record that is not one, or
    /// the budget's refusal.
    pub fn implying_types_txn(
        &self,
        txn: &mut Transaction,
        label: LabelId,
        budget: &QueryBudget,
    ) -> StoreResult<Vec<LabelId>> {
        // One entry of the set, with what its tree keeps beside it.
        const PER_TYPE: usize = 4 * core::mem::size_of::<LabelId>();
        let mut held = budget.empty_charge();
        let mut direct: Vec<(LabelId, ImplicationState)> = Vec::new();
        let mut reached: std::collections::BTreeSet<LabelId> = [label].into();
        let mut pending: Vec<LabelId> = vec![label];
        while let Some(parent) = pending.pop() {
            claim_implying_types_complete(txn, parent);
            direct.clear();
            read_implying_types(txn, parent, budget, &mut direct, &mut held)?;
            for &(child, _) in &direct {
                if !reached.contains(&child) {
                    budget.reserve(PER_TYPE as u64)?.keep_until_query_ends();
                    reached.insert(child);
                    pending.push(child);
                }
            }
        }
        Ok(reached.into_iter().collect())
    }

    /// [`SchemaStore::list_labels`] as the view at `view` holds the catalog.
    /// The caller holds the view.
    pub fn list_labels_at(
        &self,
        view: coordinode_storage::engine::StorageSnapshot,
    ) -> StoreResult<Vec<LabelSchema>> {
        // The pointers name one body per declared label; the bodies' own
        // prefix holds every past revision too.
        const POINTER_PREFIX: &[u8] = b"schema:current_revision:label:";
        let iter = self
            .engine
            .snapshot_prefix_iter(&view, Partition::Schema, POINTER_PREFIX)?;
        let mut out = Vec::new();
        for guard in iter {
            let (key, _) = guard.into_inner()?;
            let Some(name) = std::str::from_utf8(&key[POINTER_PREFIX.len()..]).ok() else {
                tracing::warn!(
                    "SchemaStore::list_labels: skipping non-UTF8 label name in pointer key",
                );
                continue;
            };
            // A corrupt or missing body is a real failure; a name bound
            // without a declaration (revision 0) carries no schema to list.
            out.extend(self.load_label_at(view, name, None)?);
        }
        Ok(out)
    }

    /// [`SchemaStore::list_edge_types`] as the view at `view` holds the
    /// catalog. The caller holds the view.
    pub fn list_edge_types_at(
        &self,
        view: coordinode_storage::engine::StorageSnapshot,
    ) -> StoreResult<Vec<EdgeTypeSchema>> {
        const POINTER_PREFIX: &[u8] = b"schema:current_revision:edge_type:";
        let iter = self
            .engine
            .snapshot_prefix_iter(&view, Partition::Schema, POINTER_PREFIX)?;
        let mut out = Vec::new();
        for guard in iter {
            let (key, _) = guard.into_inner()?;
            let Some(name) = std::str::from_utf8(&key[POINTER_PREFIX.len()..]).ok() else {
                tracing::warn!(
                    "SchemaStore::list_edge_types: skipping non-UTF8 edge type name in pointer key",
                );
                continue;
            };
            out.extend(self.load_edge_type_at(view, name, None)?);
        }
        Ok(out)
    }

    /// The edge type schema `name` as the view at `snapshot` holds it, its
    /// pointer and body read there. The caller holds the view. `charge` pays
    /// for the definition as in [`SchemaStore::load_edge_type_txn`].
    fn load_edge_type_at(
        &self,
        snapshot: coordinode_storage::engine::StorageSnapshot,
        name: &str,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<EdgeTypeSchema>> {
        let pointer_key = encode_edge_type_current_revision_key(name);
        let Some(revision) =
            self.load_revision_pointer(&snapshot, &pointer_key, "edge type revision pointer")?
        else {
            return Ok(None);
        };
        let schema_key = encode_edge_type_schema_key(name, revision);
        self.engine
            .with_snapshot_value(&snapshot, Partition::Schema, &schema_key, |body| {
                let body = body.ok_or_else(|| missing_edge_type_revision(name, revision))?;
                decode_edge_type_charged(name, revision, body, charge).map(Some)
            })?
    }
}

impl SchemaStore for LocalSchemaStore<'_> {
    fn load_label(&self, name: &str) -> StoreResult<Option<LabelSchema>> {
        // The pointer and the body it names are read from one complete
        // snapshot: a revision committing between two latest-state reads
        // could show its pointer and not yet its body.
        let (view, _pin) = self.pin_catalog_view();
        self.load_label_at(view, name, None)
    }

    fn save_label(&self, schema: &LabelSchema) -> StoreResult<()> {
        // Held to no budget, as every write of this path.
        let unbounded = QueryBudget::new(u64::MAX);
        let mut paid = unbounded.empty_charge();
        let body = encode_label_body(schema, &mut paid)?;
        // The implied labels are bound first: a batch binds none, and the
        // identity taken below must be past theirs.
        let bound = self.binding(&schema.name)?;
        let previous = match bound {
            Some(binding) => self.definition_bound_by(&schema.name, binding, None)?,
            None => None,
        };
        let mut implied_by = Vec::new();
        let previous = previous.as_ref().map(LabelSchema::declared_implications);
        let next = Some(schema.declared_implications());
        for (label, state) in changed_implications(previous, next, &mut paid)? {
            implied_by.push((self.bind_label(label)?, state));
        }
        let mut batch = WriteBatch::new(self.engine);
        let id = match bound.and_then(|b| b.live_id()) {
            Some(id) => id,
            None => {
                // The batch commits unconditionally: this path serves a
                // single writer (a test, a tool) and is not raced.
                use coordinode_storage::engine::metadata::{label_frontier, next_label_id};
                let id = next_label_id(label_frontier(self.engine)?)?;
                batch.put(
                    Partition::Schema,
                    label_id_key(id).to_vec(),
                    schema.name.as_bytes().to_vec(),
                );
                id
            }
        };
        batch.put(
            Partition::Schema,
            encode_label_schema_key(id, schema.schema_revision),
            body,
        );
        let binding = LabelBinding {
            id,
            revision: schema.schema_revision,
            state: BindingState::Declared,
        };
        batch.put(
            Partition::Schema,
            encode_label_current_revision_key(&schema.name),
            binding.encode().to_vec(),
        );
        for (parent, state) in implied_by {
            let key = implied_by_key(parent, id).to_vec();
            match state {
                Some(state) => batch.put(Partition::Schema, key, state.encode()),
                None => batch.delete(Partition::Schema, key),
            }
        }
        batch.commit()?;
        Ok(())
    }

    fn load_edge_type(&self, name: &str) -> StoreResult<Option<EdgeTypeSchema>> {
        // One snapshot for the pointer and the body, as in `load_label`.
        let (snapshot, _pin) = self.pin_catalog_view();
        self.load_edge_type_at(snapshot, name, None)
    }

    fn save_edge_type(&self, schema: &EdgeTypeSchema) -> StoreResult<()> {
        use coordinode_core::graph::cardinality::encode_cardinality_profile_key;

        let body = edge_type_body(schema)?;
        let profile_key = encode_cardinality_profile_key(&schema.name);
        let previous = self.engine.get(Partition::Schema, &profile_key)?;
        let profile = profile_writes(previous.as_deref(), schema)?;
        let mut batch = WriteBatch::new(self.engine);
        for withdrawn in &profile.withdrawn {
            let prefix = withdrawn.counter_prefix();
            batch.remove_range(Partition::Counter, prefix.clone(), counts_end(&prefix));
            batch.delete(Partition::Schema, withdrawn.coverage_key());
        }
        match profile.profile {
            Some(bytes) => batch.put(Partition::Schema, profile_key, bytes),
            None => batch.delete(Partition::Schema, profile_key),
        }
        batch.put(
            Partition::Schema,
            encode_edge_type_schema_key(&schema.name, schema.schema_revision),
            body,
        );
        batch.put(
            Partition::Schema,
            encode_edge_type_current_revision_key(&schema.name),
            schema.schema_revision.to_be_bytes().to_vec(),
        );
        batch.commit()?;
        Ok(())
    }

    fn list_labels(&self) -> StoreResult<Vec<LabelSchema>> {
        // The pointers and every body they name are read at one view.
        let (view, _pin) = self.pin_catalog_view();
        self.list_labels_at(view)
    }

    fn list_edge_types(&self) -> StoreResult<Vec<EdgeTypeSchema>> {
        // The pointers and every body they name are read at one view.
        let (view, _pin) = self.pin_catalog_view();
        self.list_edge_types_at(view)
    }

    fn load_label_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<LabelSchema>> {
        let (schema, dependence) = self.read_label_txn(txn, name, charge)?;
        dependence.note(txn, name);
        Ok(schema)
    }

    fn load_label_for_update_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<LabelSchema>> {
        self.read_for_update_txn(txn, name, |txn, binding, own| {
            if own {
                definition_txn(txn, name, binding, charge)
            } else {
                self.latest_definition(name, binding, charge)
            }
        })
    }

    fn label_revision_for_update_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
    ) -> StoreResult<Option<u64>> {
        self.read_for_update_txn(txn, name, |_, binding, _| {
            Ok(Some(binding.declared_revision()).filter(|revision| *revision != 0))
        })
    }

    fn load_edge_type_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<EdgeTypeSchema>> {
        Self::with_edge_type_body_txn(txn, name, |revision, body| {
            decode_edge_type_charged(name, revision, body, charge)
        })
    }

    fn load_edge_type_for_update_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        mut charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<EdgeTypeSchema>> {
        const POINTER: &str = "edge type revision pointer";
        let pointer_key = encode_edge_type_current_revision_key(name);
        // The latest pointer with its version, as for a label: a view would
        // give the definition before one already committed.
        let read = self
            .engine
            .get_conditioned(Partition::Schema, &pointer_key)?;
        let version = read.as_ref().map(|(_, version)| *version);
        txn.expect_condition(Partition::Schema, &pointer_key, version)?;
        let Some((pointer, _)) = read else {
            return Ok(None);
        };
        let revision = decode_revision_pointer(POINTER, &pointer)?;
        let schema_key = encode_edge_type_schema_key(name, revision);
        let latest = self
            .engine
            .with_latest_value(Partition::Schema, &schema_key, |body| {
                let paid = charge.as_deref_mut();
                body.map(|body| decode_edge_type_charged(name, revision, body, paid))
            })?;
        if let Some(definition) = latest {
            return definition.map(Some);
        }
        // A view holds only commits applied whole.
        let (view, _pin) = self.pin_catalog_view();
        if self.load_revision_pointer(&view, &pointer_key, POINTER)? == Some(revision) {
            // Applied since the body was looked for, or damaged.
            return self.load_edge_type_at(view, name, charge);
        }
        Err(coordinode_storage::error::StorageError::Conflict.into())
    }

    fn save_label_txn(&self, txn: &mut Transaction, schema: &LabelSchema) -> StoreResult<()> {
        stage_label_definition(self.engine, txn, schema)?;
        // A definition changed, so predicates other attempts evaluated under
        // the old one stop counting as evidence once this lands.
        txn.note_schema_change();
        // The new schema governs the nodes already stored, and the commit
        // checks them against it with no write under the old one beside it.
        claim_activation(txn, &schema.name, schema.schema_revision);
        Ok(())
    }

    fn save_label_admitting_txn(
        &self,
        txn: &mut Transaction,
        schema: &LabelSchema,
    ) -> StoreResult<()> {
        stage_label_definition(self.engine, txn, schema)?;
        txn.note_schema_change();
        Ok(())
    }

    fn publish_candidate_txn(
        &self,
        txn: &mut Transaction,
        schema: &LabelSchema,
    ) -> StoreResult<()> {
        self.save_label_admitting_txn(txn, schema)?;
        claim_publication(txn, &schema.name, schema.schema_revision);
        Ok(())
    }

    fn drop_label_txn(&self, txn: &mut Transaction, name: &str) -> StoreResult<()> {
        if let Some(binding) = binding_txn(txn, name)?.filter(|b| b.live_id().is_some()) {
            // The identity ends here: the change feed tells the label's
            // readers, rows left or not.
            if let Some(id) = binding.live_id() {
                txn.note_label_dropped(id);
            }
            // What the type implied goes with it. A type implying this label
            // refuses the drop where the commit decides.
            let budget = WriteBudget::of(txn);
            let mut paid = budget.get().empty_charge();
            let previous = implications_txn(txn, name, binding, &mut paid)?;
            let previous = previous.as_ref().map(ImplicationOutcomes::declared);
            stage_implied_by(self.engine, txn, binding.id, previous, None)?;
            let retired = LabelBinding {
                state: BindingState::Retired,
                ..binding
            };
            bind_name_txn(txn, name, retired)?;
        }
        txn.note_schema_change();
        claim_activation(txn, name, 0);
        Ok(())
    }

    fn label_id_txn(&self, txn: &Transaction, name: &str) -> StoreResult<Option<LabelId>> {
        let bound = binding_txn(txn, name)?;
        live_or_stored_id(self.engine, txn, name, bound)
    }

    fn stages_label_binding(&self, txn: &Transaction, name: &str) -> bool {
        stages_binding(txn, name)
    }

    fn bind_label_txn(&self, txn: &mut Transaction, name: &str) -> StoreResult<LabelId> {
        if let Some(id) = self.label_id_txn(txn, name)? {
            return Ok(id);
        }
        // An implicit binding declares nothing, so it does not move the
        // schema generation: it changes no predicate another attempt holds.
        let id = allocate_label_id_txn(self.engine, txn, name)?;
        let binding = LabelBinding {
            id,
            revision: 0,
            state: BindingState::Implicit,
        };
        bind_name_txn(txn, name, binding)?;
        Ok(id)
    }

    fn label_name_txn(
        &self,
        txn: &Transaction,
        id: LabelId,
        mut charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Option<String>> {
        let seen = txn.read_with(Partition::Schema, &label_id_key(id), |stored| {
            stored
                .map(|name| decode_label_name(id, name, charge.as_deref_mut()))
                .transpose()
        })??;
        match seen {
            Some(name) => Ok(Some(name)),
            // Written once, so the latest record names an identity bound
            // after the transaction's view just as truly.
            None => self.read_label_name(id, charge),
        }
    }

    fn label_id(&self, name: &str) -> StoreResult<Option<LabelId>> {
        Ok(self.binding(name)?.and_then(|b| b.live_id()))
    }

    fn label_name(&self, id: LabelId) -> StoreResult<Option<String>> {
        self.read_label_name(id, None)
    }

    fn save_edge_type_txn(
        &self,
        txn: &mut Transaction,
        schema: &EdgeTypeSchema,
    ) -> StoreResult<()> {
        use coordinode_core::graph::cardinality::encode_cardinality_profile_key;

        check_storable(schema)?;
        let profile_key = encode_cardinality_profile_key(&schema.name);
        let previous = txn.get(Partition::Schema, &profile_key)?;
        let profile = profile_writes(previous.as_deref(), schema)?;
        for withdrawn in &profile.withdrawn {
            let prefix = withdrawn.counter_prefix();
            txn.remove_range(Partition::Counter, &prefix, &counts_end(&prefix))?;
            txn.delete(Partition::Schema, &withdrawn.coverage_key())?;
        }
        match profile.profile {
            Some(bytes) => txn.put(Partition::Schema, &profile_key, &bytes)?,
            None => txn.delete(Partition::Schema, &profile_key)?,
        }
        let schema_key = encode_edge_type_schema_key(&schema.name, schema.schema_revision);
        // Encoded once, into the buffer the transaction keeps, after it is
        // paid for.
        let mut told = EncodedLen(0);
        rmp_serde::encode::write(&mut told, schema).map_err(|e| unencodable(schema, &e))?;
        txn.put_encoded(Partition::Schema, &schema_key, told.0, |len| {
            let mut body = Vec::with_capacity(len);
            rmp_serde::encode::write(&mut body, schema).map_err(|e| unencodable(schema, &e))?;
            Ok::<_, StoreError>(body)
        })?;
        let pointer_key = encode_edge_type_current_revision_key(&schema.name);
        txn.put(
            Partition::Schema,
            &pointer_key,
            &schema.schema_revision.to_be_bytes(),
        )?;
        txn.note_schema_change();
        // The definition governs the relationships already stored, and the
        // commit checks them against it with no write under the old one
        // beside it.
        let claim = Claim::new(
            txn.edge_type_schema_scope(&schema.name),
            ClaimPredicate::SchemaActivated {
                revision: schema.schema_revision,
            },
            txn.schema_generation(),
        );
        txn.claim(claim);
        Ok(())
    }

    fn edge_type_known(&self, name: &str) -> StoreResult<bool> {
        Ok(coordinode_storage::engine::metadata::edge_type_known(
            self.engine,
            name,
        )?)
    }

    fn list_edge_type_names(
        &self,
        charge: Option<&mut MemoryCharge<'_>>,
    ) -> StoreResult<Vec<String>> {
        Ok(coordinode_storage::engine::metadata::edge_type_names(
            self.engine,
            charge,
        )?)
    }

    fn constraint_label_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
    ) -> StoreResult<Option<String>> {
        let Some(bytes) = txn.get(Partition::Schema, &encode_constraint_name_key(name))? else {
            return Ok(None);
        };
        String::from_utf8(bytes)
            .map(Some)
            .map_err(|e| StoreError::Decode {
                kind: "constraint name",
                message: format!("label of constraint '{name}': {e}"),
            })
    }

    fn claim_constraint_name_txn(
        &self,
        txn: &mut Transaction,
        name: &str,
        label: &str,
    ) -> StoreResult<()> {
        validate_name_len(name.len())?;
        let key = encode_constraint_name_key(name);
        txn.expect_condition(Partition::Schema, &key, None)?;
        txn.put(Partition::Schema, &key, label.as_bytes())?;
        Ok(())
    }

    fn release_constraint_name_txn(&self, txn: &mut Transaction, name: &str) -> StoreResult<()> {
        let key = encode_constraint_name_key(name);
        let version = self.engine.record_condition(Partition::Schema, &key)?;
        txn.expect_condition(Partition::Schema, &key, version)?;
        txn.delete(Partition::Schema, &key)?;
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::unwrap_used)]
mod tests;
