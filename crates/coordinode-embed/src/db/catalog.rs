//! Schema management through typed calls: label and edge type definitions,
//! and named constraints over them.
//!
//! A definition carries the type facts of a record only; uniqueness and the
//! other constraints are separate objects. Constraint calls run as the same
//! statement `CREATE CONSTRAINT` and `DROP CONSTRAINT` run as, so both reach
//! one catalog through one admission path.

use core::time::Duration;
use std::sync::Arc;

use coordinode_core::budget::QueryBudget;
use coordinode_core::graph::types::{Value, VectorConsistencyMode};
use coordinode_core::schema::definition::{
    ConstraintKind, ConstraintState, EdgeTypeSchema, LabelSchema, NodeConstraint,
};
use coordinode_core::txn::read_consistency::ReadConsistencyMode;
use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
use coordinode_query::executor::row::Row;
use coordinode_query::executor::runner::{ExecutionError, WriteStats};
use coordinode_query::index::GenerationId;
use coordinode_query::planner::logical::{LogicalOp, LogicalPlan};

use super::package::{Declarations, Existing};
use super::schema_calls::SchemaCalls;
use super::{
    AdmittedRun, Answered, Database, DatabaseError, HandBack, QuerySession, Statement, TxnMode,
    ViewHolding,
};

/// A constraint to create, as `CREATE CONSTRAINT` declares one.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstraintDeclaration {
    /// The constraint's name; `None` lets the engine derive one from the
    /// label, properties and kind.
    pub name: Option<String>,
    /// The label whose nodes are constrained.
    pub label: String,
    /// The constrained properties, in order.
    pub properties: Vec<String>,
    /// What the constraint requires.
    pub kind: ConstraintKind,
    /// A constraint of the same name, or an equivalent one, already in place
    /// is returned instead of refused.
    pub if_not_exists: bool,
    /// How long the call waits for the build of the index a uniqueness or
    /// key constraint owns; `None` takes the engine's statement wait. A call
    /// that outwaits it returns the constraint validating, with its build
    /// still running.
    pub wait: Option<Duration>,
    /// `ON DUPLICATE RENAME property`: a uniqueness or key constraint's build
    /// may end a stored duplicate by appending a random suffix to this
    /// string property of one holder, recording each repair. `None` fails
    /// the build on the first duplicate.
    pub on_duplicate_rename: Option<String>,
    /// For a uniqueness, the nodes it holds among: only nodes the predicate
    /// admits are compared, and the index it owns holds only them. `None`
    /// constrains every node of the label.
    pub scope: Option<coordinode_query::index::definition::PartialFilter>,
}

/// A constraint as the catalog holds it.
#[derive(Debug, Clone, PartialEq)]
pub struct LabelConstraint {
    /// The label whose nodes it constrains.
    pub label: String,
    /// The constraint, with its state.
    pub constraint: NodeConstraint,
    /// The index it owns and is enforced through, for a uniqueness or key
    /// constraint whose index is published.
    pub backing_index: Option<String>,
    /// The build of that index: the operation [`Database::index_build`]
    /// inspects and [`Database::cancel_index_build`] cancels. While the
    /// constraint validates, it is the build deciding whether it becomes
    /// active.
    pub operation: Option<GenerationId>,
}

/// Whom a typed catalog change acts for. The default is the embedding host's
/// own change.
#[derive(Debug, Clone, Default)]
pub struct CatalogOptions {
    /// Whom it acts for; `None` is the embedding host's trusted access. A
    /// principal's change commits only where the log applies it with the
    /// principal's rights there, label bindings included.
    pub actor: Option<coordinode_core::txn::command::ActingContext>,
}

impl Database {
    /// Define label `schema`. A label that already has a definition is
    /// refused. Returns the published schema revision.
    ///
    /// # Errors
    ///
    /// The label already has a definition; the definition declares a
    /// constraint or a unique property (constraints are created with
    /// [`Self::create_constraint`]); stored nodes of the label break it; or
    /// the catalog could not be written.
    pub fn define_label(&self, schema: LabelSchema) -> Result<u64, DatabaseError> {
        self.define_label_with(schema, &CatalogOptions::default())
    }

    /// [`Self::define_label`] as `options` say.
    ///
    /// # Errors
    ///
    /// As [`Self::define_label`]; [`DatabaseError::AccessRefused`] for a
    /// principal lacking the right to change the schema where the log
    /// applied the change: nothing changed.
    pub fn define_label_with(
        &self,
        schema: LabelSchema,
        options: &CatalogOptions,
    ) -> Result<u64, DatabaseError> {
        SchemaCalls::on(self)
            .define_label(schema, options)
            .map(|defined| defined.schema_revision)
    }

    /// Define label `schema`, or replace the type facts of its definition.
    /// A replaced definition keeps the label's constraints, placement and
    /// temporal flag; each kept constraint must still be able to hold under
    /// the new type facts. Returns the published schema revision.
    ///
    /// # Errors
    ///
    /// The definition declares a constraint or a unique property; it changes
    /// the temporal flag or the definition of a TABLE; a kept constraint
    /// cannot hold under it; stored nodes of the label break it; or the
    /// catalog could not be written.
    pub fn create_label_schema(&self, schema: LabelSchema) -> Result<u64, DatabaseError> {
        SchemaCalls::on(self)
            .publish_label_definition(None, schema, Existing::Replace)
            .map(|defined| defined.schema_revision)
    }

    /// The definition of `name` that its proof `operation`, come to
    /// `outcome`, put in force, and the commit that did; `None` while it is
    /// still being proved.
    pub(super) fn concluded_definition(
        &self,
        name: &str,
        operation: GenerationId,
        outcome: Option<coordinode_query::index::IndexBuildOutcome>,
    ) -> Result<Option<(LabelSchema, ViewHolding)>, DatabaseError> {
        use coordinode_query::index::{BuildError, IndexBuildOutcome};
        match outcome {
            Some(IndexBuildOutcome::Published { .. }) => {
                self.sync_concluded()?;
                // The proof's conclusion, the activation and the name's
                // binding history commit together: the definition this
                // publication put in force is the one the name was bound to
                // by that commit, whatever a view or a later change shows.
                // The activation is done: a missing record of it is a broken
                // catalog, not a refusal that changed nothing.
                let broken = |what: &str| -> DatabaseError {
                    ExecutionError::from(coordinode_modality::StoreError::Invariant(format!(
                        "the definition of :{name} was put in force, but {what}"
                    )))
                    .into()
                };
                let concluded = self
                    .engine
                    .record_version(
                        coordinode_storage::engine::partition::Partition::Schema,
                        &coordinode_modality::LabelCertificationRecord::key_of(operation),
                    )?
                    .ok_or_else(|| broken("its certification has no record"))?;
                LocalSchemaStore::new(&self.engine)
                    .load_label_written_by(name, concluded)
                    .map_err(ExecutionError::from)?
                    .ok_or_else(|| broken("its certification's commit declared no revision"))
                    .map(|in_force| Some((in_force, self.view_holding(concluded))))
            }
            Some(IndexBuildOutcome::Failed(BuildError::Other(reason))) => {
                Err(ExecutionError::SchemaViolation(reason).into())
            }
            Some(IndexBuildOutcome::Failed(BuildError::Duplicate(v))) => {
                Err(ExecutionError::from(v).into())
            }
            Some(IndexBuildOutcome::Failed(BuildError::IndexEntry(entry))) => {
                Err(DatabaseError::IndexEntry(entry))
            }
            Some(IndexBuildOutcome::Failed(BuildError::Budget(stop))) => {
                Err(DatabaseError::Budget(stop))
            }
            Some(IndexBuildOutcome::Cancelled) => Err(refused(format!(
                "the certification of the definition of :{name} was cancelled"
            ))),
            // Outwaited: published as a candidate, still being proved, with
            // the facts in force before still in force.
            None => Ok(None),
        }
    }

    /// The commit at `commit_ts`, for the views the database's own settings
    /// choose.
    pub(super) fn view_holding(&self, commit_ts: u64) -> ViewHolding {
        ViewHolding::of(&self.engine, commit_ts, self.read_concern.is_durable())
    }

    /// Define edge type `schema`. An edge type that already has a
    /// definition is refused. One that is only used, without a definition,
    /// gets its first: the edges stored under it keep their identity and are
    /// checked against the definition as it commits. Returns the published
    /// schema revision.
    ///
    /// # Errors
    ///
    /// The edge type already has a definition;
    /// [`DatabaseError::CatalogRefused`] when stored edges do not fit this
    /// one, because it identifies edges otherwise or they break a property
    /// rule: neither the catalog nor the edges changed; or the catalog could
    /// not be written.
    pub fn define_edge_type(&self, schema: EdgeTypeSchema) -> Result<u64, DatabaseError> {
        self.define_edge_type_with(schema, &CatalogOptions::default())
    }

    /// [`Self::define_edge_type`] as `options` say.
    ///
    /// # Errors
    ///
    /// As [`Self::define_edge_type`]; [`DatabaseError::AccessRefused`] for a
    /// principal lacking the right to change the schema where the log
    /// applied the change: nothing changed.
    pub fn define_edge_type_with(
        &self,
        schema: EdgeTypeSchema,
        options: &CatalogOptions,
    ) -> Result<u64, DatabaseError> {
        SchemaCalls::on(self)
            .define_edge_type(schema, options)
            .map(|defined| defined.schema_revision)
    }

    /// Define edge type `schema`, or replace its definition at the next
    /// revision, keeping its placement, temporal flag and discriminator. The
    /// replacement is conditioned on the definition it read, so a concurrent
    /// change of the same edge type refuses it rather than being overwritten.
    /// Returns the published schema revision.
    ///
    /// # Errors
    ///
    /// The definition changes the temporal flag or the discriminator, its
    /// properties no longer fit the discriminator it was resolved to, stored
    /// edges do not fit it as in [`Self::define_edge_type`], or the catalog
    /// could not be written.
    pub fn create_edge_type_schema(&self, schema: EdgeTypeSchema) -> Result<u64, DatabaseError> {
        let calls = SchemaCalls::on(self);
        let published = calls.publish(
            &Declarations {
                edge_types: vec![(schema, Existing::Replace)],
                ..Declarations::default()
            },
            None,
        )?;
        calls.await_in_view(&published.in_view)?;
        Ok(only_revision(&published.report))
    }

    /// Every label with a definition, ordered by name.
    ///
    /// # Errors
    ///
    /// The catalog could not be read.
    pub fn label_schemas(&self) -> Result<Vec<LabelSchema>, DatabaseError> {
        let mut labels = LocalSchemaStore::new(&self.engine)
            .list_labels()
            .map_err(ExecutionError::from)?;
        labels.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(labels)
    }

    /// Every edge type with a definition, ordered by name.
    ///
    /// # Errors
    ///
    /// The catalog could not be read.
    pub fn edge_type_schemas(&self) -> Result<Vec<EdgeTypeSchema>, DatabaseError> {
        let mut types = LocalSchemaStore::new(&self.engine)
            .list_edge_types()
            .map_err(ExecutionError::from)?;
        types.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(types)
    }

    /// The name of every edge type the catalog knows, defined or only used,
    /// ordered by name. A name is known from its first use on, also when the
    /// transaction that used it rolled back, so it does not show that an edge
    /// is stored.
    ///
    /// # Errors
    ///
    /// The catalog could not be read.
    pub fn edge_type_names(&self) -> Result<Vec<String>, DatabaseError> {
        Ok(LocalSchemaStore::new(&self.engine)
            .list_edge_type_names()
            .map_err(ExecutionError::from)?)
    }

    /// Create a constraint, as `CREATE CONSTRAINT` does. A uniqueness or key
    /// constraint is published validating, enforced on every write, with
    /// the build of the index it owns admitted as an engine operation; the
    /// call waits up to the declaration's bound for that build. Returns the
    /// constraint as the catalog holds it: active once the build published
    /// it, validating with its operation when the wait ran out first.
    ///
    /// # Errors
    ///
    /// A constraint or index of the name, or an equivalent constraint,
    /// already exists (unless `if_not_exists`); the constraint cannot hold
    /// under the label's definition; stored nodes break it, or the build was
    /// cancelled, within the wait (nothing is left behind); or the catalog
    /// could not be written.
    pub fn create_constraint(
        &self,
        declaration: ConstraintDeclaration,
    ) -> Result<LabelConstraint, DatabaseError> {
        self.create_constraint_with(declaration, &CatalogOptions::default())
    }

    /// [`Self::create_constraint`] as `options` say: a principal's creation
    /// runs as its own statement would, read only while it holds a right on
    /// the namespace and committed only where the log applies it with the
    /// right to change the schema.
    ///
    /// # Errors
    ///
    /// As [`Self::create_constraint`]; [`DatabaseError::AccessRefused`] for a
    /// principal lacking the right it needs. After [`DatabaseError::Budget`]
    /// the constraint may stand: the time may end once it was published,
    /// before the next operation could rely on it.
    pub fn create_constraint_with(
        &self,
        declaration: ConstraintDeclaration,
        options: &CatalogOptions,
    ) -> Result<LabelConstraint, DatabaseError> {
        let (rows, _) = self.run_catalog_statement(
            options,
            create_operation(declaration.clone()),
            super::statement_budget(self.query_memory_limit, None, None),
            HandBack::Nothing,
        )?;
        created_constraint(declaration, &rows)
    }

    /// Drop constraint `name` and the index it owns in one catalog change,
    /// as `DROP CONSTRAINT` does. Returns whether a constraint was dropped.
    ///
    /// # Errors
    ///
    /// No constraint has the name (unless `if_exists`), or the catalog could
    /// not be written.
    pub fn drop_constraint(&self, name: &str, if_exists: bool) -> Result<bool, DatabaseError> {
        self.drop_constraint_with(name, if_exists, &CatalogOptions::default())
    }

    /// [`Self::drop_constraint`] as `options` say, as
    /// [`Self::create_constraint_with`] runs a creation.
    ///
    /// # Errors
    ///
    /// As [`Self::drop_constraint`]; [`DatabaseError::AccessRefused`] for a
    /// principal lacking the right it needs. After [`DatabaseError::Budget`]
    /// the constraint may be gone, as a created one may stand.
    pub fn drop_constraint_with(
        &self,
        name: &str,
        if_exists: bool,
        options: &CatalogOptions,
    ) -> Result<bool, DatabaseError> {
        self.run_catalog_statement(
            options,
            drop_operation(name, if_exists),
            super::statement_budget(self.query_memory_limit, None, None),
            HandBack::Nothing,
        )
        .map(|(rows, _)| dropped(&rows))
    }

    /// [`Self::drop_constraint_with`] for a caller that admitted the change
    /// and can admit it again, as [`Self::execute_admitted_cypher`] runs a
    /// statement. The answer is given once the next operation can rely on the
    /// constraint being gone ([`Answered::when_in_view`]).
    ///
    /// # Errors
    ///
    /// As [`Self::drop_constraint_with`].
    pub fn drop_admitted_constraint(
        &self,
        name: &str,
        if_exists: bool,
        options: &CatalogOptions,
    ) -> Result<AdmittedRun<Answered<bool>>, DatabaseError> {
        let (mut unapplied, mut in_view) = (None, None);
        let (rows, _) = self.run_catalog_statement(
            options,
            drop_operation(name, if_exists),
            super::statement_budget(self.query_memory_limit, None, None),
            HandBack::Locked {
                unapplied: &mut unapplied,
                in_view: &mut in_view,
            },
        )?;
        Ok(match unapplied {
            Some(_) => AdmittedRun::AdmitAgain(()),
            None => AdmittedRun::Done(Answered::new(dropped(&rows), in_view)),
        })
    }

    /// Every constraint, ordered by name.
    ///
    /// # Errors
    ///
    /// The catalog could not be read.
    pub fn constraints(&self) -> Result<Vec<LabelConstraint>, DatabaseError> {
        let indexes = self.index_registry.all();
        let mut out: Vec<LabelConstraint> = self
            .label_schemas()?
            .into_iter()
            .flat_map(|schema| {
                let label = schema.name.clone();
                schema
                    .constraints()
                    .iter()
                    .map(|constraint| {
                        let owned = indexes
                            .iter()
                            .find(|d| d.owner.as_deref() == Some(constraint.name.as_str()));
                        LabelConstraint {
                            label: label.clone(),
                            backing_index: owned.and_then(|d| d.name.clone()),
                            operation: owned.map(|d| d.generation),
                            constraint: constraint.clone(),
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        out.sort_by(|a, b| a.constraint.name.cmp(&b.constraint.name));
        Ok(out)
    }

    /// Run one catalog operation as an auto-commit statement, the path every
    /// statement takes, acting for whom `options` names: its catalog commit
    /// carries that principal to where the log applies it. Its waits end with
    /// `budget`.
    pub(super) fn run_catalog_statement(
        &self,
        options: &CatalogOptions,
        root: LogicalOp,
        budget: Arc<QueryBudget>,
        hand_back: HandBack<'_>,
    ) -> Result<(Vec<Row>, WriteStats), DatabaseError> {
        let actor = self.statement_principal(options.actor.as_ref())?;
        let plan = LogicalPlan {
            root,
            snapshot_ts: None,
            vector_consistency: VectorConsistencyMode::Current,
            read_consistency: ReadConsistencyMode::default(),
        };
        let canonical = plan.explain();
        let fingerprint = coordinode_query::advisor::fingerprint::fingerprint(&canonical);
        // A catalog change reads the current state: it neither uses nor
        // consumes a snapshot timestamp pinned for the next query.
        let session = QuerySession {
            read_concern: self.read_concern,
            snapshot_read_ts: None,
            causal: super::CausalBound::default(),
            write_concern: self.write_concern,
            vector_consistency: self.vector_consistency,
            vector_build_wait: self.vector_build_wait,
            after_commit_generation: 0,
            budget,
            operation: None,
            actor,
        };
        self.run_plan(
            Statement {
                plan,
                canonical: &canonical,
                fingerprint,
                build_wait: None,
                text_searches: None,
                asked_revisions: None,
                optimized: false,
                point: None,
                advised: None,
                ran_before_us: 0,
            },
            super::Advice::Record(None),
            None,
            &session,
            TxnMode::AutoCommit,
            &mut None,
            None,
            hand_back,
        )
        .map(|(rows, write_stats, _)| (rows, write_stats))
    }
}

/// The constraint a creation of `declaration` answered `rows` with, as that
/// call left it: never one a later change made of the name.
pub(super) fn created_constraint(
    declaration: ConstraintDeclaration,
    rows: &[Row],
) -> Result<LabelConstraint, DatabaseError> {
    let row = rows.first();
    let text = |column: &str| match row.and_then(|row| row.get(column)) {
        Some(Value::String(text)) => Ok(text.as_str()),
        _ => Err(DatabaseError::Other(format!(
            "CREATE CONSTRAINT returned no {column}"
        ))),
    };
    let state = match text("state")? {
        "ACTIVE" => ConstraintState::Active,
        "VALIDATING" => ConstraintState::Validating,
        other => {
            return Err(DatabaseError::Other(format!(
                "CREATE CONSTRAINT returned the unknown state {other}"
            )));
        }
    };
    // One in place already has the same requirement, under a name of its own.
    let constraint = NodeConstraint {
        name: text("constraint")?.to_string(),
        properties: declaration.properties,
        kind: declaration.kind,
        state,
        scope: declaration.scope,
    };
    // The build of the index it owns; the proof of one without an index is
    // not a build.
    let operation = match row.and_then(|row| row.get("operation")) {
        Some(Value::Int(operation)) if constraint.owns_index() => {
            u64::try_from(*operation).ok().map(GenerationId::from_raw)
        }
        _ => None,
    };
    Ok(LabelConstraint {
        label: declaration.label,
        backing_index: operation.map(|_| constraint.name.clone()),
        operation,
        constraint,
    })
}

/// The operation `CREATE CONSTRAINT` runs for `declaration`.
pub(super) fn create_operation(declaration: ConstraintDeclaration) -> LogicalOp {
    let ConstraintDeclaration {
        name,
        label,
        properties,
        kind,
        if_not_exists,
        wait,
        on_duplicate_rename,
        scope,
    } = declaration;
    LogicalOp::CreateConstraint {
        name,
        if_not_exists,
        label,
        properties,
        kind,
        wait,
        on_duplicate_rename,
        scope,
    }
}

/// The operation `DROP CONSTRAINT` runs.
fn drop_operation(name: &str, if_exists: bool) -> LogicalOp {
    LogicalOp::DropConstraint {
        name: name.to_string(),
        if_exists,
    }
}

/// Whether a `DROP CONSTRAINT` that answered `rows` dropped one.
fn dropped(rows: &[coordinode_query::executor::row::Row]) -> bool {
    rows.first().is_some_and(|row| {
        matches!(
            row.get("dropped"),
            Some(coordinode_core::graph::types::Value::Bool(true))
        )
    })
}

/// The revision of the one object a single-object call published.
pub(super) fn only_revision(published: &super::SchemaPublication) -> u64 {
    published.objects.first().map_or(0, |o| o.revision)
}

/// A catalog change refused by the catalog's current state.
pub(super) fn refused(reason: String) -> DatabaseError {
    DatabaseError::CatalogRefused(reason)
}

/// Refuse a label definition that is not a type definition alone: one
/// declaring constraints, or a property the engine reserves.
pub(super) fn check_label_declaration(schema: &LabelSchema) -> Result<(), DatabaseError> {
    if !schema.constraints().is_empty() {
        return Err(refused(format!(
            "the definition of :{} declares constraints; a type definition carries none, \
             create them with create_constraint",
            schema.name
        )));
    }
    if let Some(p) = schema.properties.values().find(|p| {
        coordinode_core::schema::definition::TEMPORAL_ENGINE_FIELDS.contains(&p.name.as_str())
    }) {
        return Err(refused(format!(
            "property `{}` of :{} is reserved: the engine writes it into every version of a \
             temporal node",
            p.name, schema.name
        )));
    }
    if let Some(wrong) = schema.properties.values().find_map(|p| p.unordered_error()) {
        return Err(refused(format!(":{}: {wrong}", schema.name)));
    }
    check_property_nesting(&schema.name, &schema.properties)
}

/// Refuse a property whose type nests arrays past [`MAX_ARRAY_NESTING`]: no
/// such type enters the catalog, so none is stored, encoded or read back.
pub(super) fn check_property_nesting(
    owner: &str,
    properties: &std::collections::BTreeMap<
        String,
        coordinode_core::schema::definition::PropertyDef,
    >,
) -> Result<(), DatabaseError> {
    use coordinode_core::schema::definition::MAX_ARRAY_NESTING;
    match properties
        .values()
        .find(|p| p.property_type.array_nesting().0 > MAX_ARRAY_NESTING)
    {
        Some(p) => Err(refused(format!(
            "property `{}` of {owner} nests arrays more than {MAX_ARRAY_NESTING} deep",
            p.name
        ))),
        None => Ok(()),
    }
}

/// Give `schema` its identity when the caller left it unresolved: a
/// temporal type naming no discriminator is identified by `valid_from`. A
/// caller declaring a discriminator resolves it with
/// [`EdgeTypeSchema::resolve_identity`] before handing the schema over; one
/// whose properties changed since, so that they resolve otherwise, is refused.
pub(super) fn resolve_edge_identity(schema: &mut EdgeTypeSchema) -> Result<(), DatabaseError> {
    use coordinode_core::schema::names::{GraphNameKind, validate_graph_names};
    validate_graph_names(GraphNameKind::RelationshipType, &[&schema.name])
        .map_err(|e| refused(e.to_string()))?;
    check_property_nesting(&schema.name, &schema.properties)?;
    if let Some(p) = schema.properties.values().find(|p| !p.unordered.is_empty()) {
        return Err(refused(format!(
            "property `{}` of edge type '{}' declares unordered members: only a property of a \
             label does",
            p.name, schema.name
        )));
    }
    if schema.discriminator().is_none() {
        schema.resolve_identity(None).map_err(refused)
    } else {
        schema.check_identity().map_err(refused)
    }
}

/// Whether replacing `current` with `schema` would publish `current` itself:
/// `schema`, completed with what a replacement keeps from `current`
/// (placement, shard keys, constraints and the revision), equals it.
pub(super) fn unchanged_label(schema: &LabelSchema, current: &LabelSchema) -> bool {
    let mut carried = schema.clone();
    carried.placement = current.placement.clone();
    carried.shard_keys = current.shard_keys.clone();
    for constraint in current.constraints() {
        carried.add_constraint(constraint.clone());
    }
    carried.schema_revision = current.schema_revision;
    carried == *current
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
