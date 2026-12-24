//! Schema management through typed calls: label and edge type definitions,
//! and named constraints over them.
//!
//! A definition carries the type facts of a record only; uniqueness and the
//! other constraints are separate objects. Constraint calls run as the same
//! statement `CREATE CONSTRAINT` and `DROP CONSTRAINT` run as, so both reach
//! one catalog through one admission path.

use core::time::Duration;

use coordinode_core::graph::types::VectorConsistencyMode;
use coordinode_core::schema::definition::{
    ConstraintKind, EdgeTypeSchema, LabelSchema, NodeConstraint,
};
use coordinode_core::txn::read_consistency::ReadConsistencyMode;
use coordinode_modality::{LocalSchemaStore, SchemaStore as _};
use coordinode_query::executor::runner::{CatalogObject, ExecutionError};
use coordinode_query::index::GenerationId;
use coordinode_query::planner::logical::{LogicalOp, LogicalPlan};

use super::package::{Declarations, Existing};
use super::{AdmittedRun, Database, DatabaseError, HandBack, QuerySession, Statement, TxnMode};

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
        let principal = self.statement_principal(options.actor.as_ref())?;
        self.publish_label_definition(principal, schema, Existing::Refuse)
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
        self.publish_label_definition(None, schema, Existing::Replace)
    }

    /// Publish one label definition through the package core, in one
    /// catalog transaction that reads the label's current definition, so a
    /// constraint created or dropped concurrently is neither lost nor
    /// brought back: that transaction's commit refuses this one instead. A
    /// definition equal to the current one changes nothing: no revision, no
    /// commit, no pass over the label's nodes.
    fn publish_label_definition(
        &self,
        principal: Option<coordinode_core::access::PrincipalId>,
        schema: LabelSchema,
        existing: Existing,
    ) -> Result<u64, DatabaseError> {
        check_label_declaration(&schema)?;
        let name = schema.name.clone();
        // One end for all the call waits for: the fold of an earlier change
        // it overlaps, then its own proof.
        let until = self.index_builds.statement_deadline()?;
        let published = self.publish_declarations(
            Declarations {
                principal,
                labels: vec![(schema, existing)],
                ..Declarations::default()
            },
            Some(until),
        )?;
        let Some(operation) = published.objects.first().and_then(|o| o.operation) else {
            return Ok(only_revision(&published));
        };
        // Facts that could refuse a stored node are put in force by their
        // proof; the call waits for it as a statement waits for a build.
        use coordinode_query::index::{BuildError, IndexBuildOutcome};
        match self.index_builds.wait_until(operation, Some(until))? {
            Some(IndexBuildOutcome::Published { .. }) => {
                if self.write_concern.journal
                    == coordinode_core::txn::write_concern::Journal::Journal
                {
                    self.engine.sync_applied()?;
                }
                // The proof's conclusion, the activation and the name's
                // binding history commit together: the revision this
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
                let revision = LocalSchemaStore::new(&self.engine)
                    .binding_written_by(&name, concluded)
                    .map_err(ExecutionError::from)?
                    .map(|binding| binding.declared_revision())
                    .filter(|&revision| revision != 0)
                    .ok_or_else(|| broken("its certification's commit declared no revision"))?;
                Ok(revision)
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
            None => Ok(only_revision(&published)),
        }
    }

    /// Define edge type `schema`. An edge type that already has a
    /// definition, or that stored edges already carry, is refused. Returns
    /// the published schema revision.
    ///
    /// # Errors
    ///
    /// The edge type already exists, or the catalog could not be written.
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
        let principal = self.statement_principal(options.actor.as_ref())?;
        let published = self.publish_declarations(
            Declarations {
                principal,
                edge_types: vec![(schema, Existing::Refuse)],
                ..Declarations::default()
            },
            None,
        )?;
        Ok(only_revision(&published))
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
    /// properties no longer fit the discriminator it was resolved to, or the
    /// catalog could not be written.
    pub fn create_edge_type_schema(&self, schema: EdgeTypeSchema) -> Result<u64, DatabaseError> {
        let published = self.publish_declarations(
            Declarations {
                edge_types: vec![(schema, Existing::Replace)],
                ..Declarations::default()
            },
            None,
        )?;
        Ok(only_revision(&published))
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

    /// The name of every edge type the catalog knows, with a definition or
    /// only carried by stored edges, ordered by name.
    ///
    /// # Errors
    ///
    /// The catalog could not be read.
    pub fn edge_type_names(&self) -> Result<Vec<String>, DatabaseError> {
        let mut names = LocalSchemaStore::new(&self.engine)
            .list_edge_type_names_engine()
            .map_err(ExecutionError::from)?;
        names.sort();
        names.dedup();
        Ok(names)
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
    /// principal lacking the right it needs.
    pub fn create_constraint_with(
        &self,
        declaration: ConstraintDeclaration,
        options: &CatalogOptions,
    ) -> Result<LabelConstraint, DatabaseError> {
        let rows =
            self.run_catalog_statement(options, create_operation(declaration), HandBack::Nothing)?;
        self.created_constraint(&rows)
    }

    /// [`Self::create_constraint_with`] for a caller that admitted the change
    /// and can admit it again, as [`Self::execute_admitted_cypher`] runs a
    /// statement.
    ///
    /// # Errors
    ///
    /// As [`Self::create_constraint_with`].
    pub fn create_admitted_constraint(
        &self,
        declaration: ConstraintDeclaration,
        options: &CatalogOptions,
    ) -> Result<AdmittedRun<LabelConstraint>, DatabaseError> {
        let mut unapplied = None;
        let rows = self.run_catalog_statement(
            options,
            create_operation(declaration),
            HandBack::UnappliedTerm(&mut unapplied),
        )?;
        Ok(match unapplied {
            Some(_) => AdmittedRun::AdmitAgain(()),
            None => AdmittedRun::Done(self.created_constraint(&rows)?),
        })
    }

    /// The constraint a creation that answered `rows` names.
    fn created_constraint(
        &self,
        rows: &[coordinode_query::executor::row::Row],
    ) -> Result<LabelConstraint, DatabaseError> {
        let created = rows
            .first()
            .and_then(|row| match row.get("constraint") {
                Some(coordinode_core::graph::types::Value::String(name)) => Some(name.clone()),
                _ => None,
            })
            .ok_or_else(|| {
                DatabaseError::Other("CREATE CONSTRAINT returned no constraint name".into())
            })?;
        self.constraints()?
            .into_iter()
            .find(|c| c.constraint.name == created)
            .ok_or_else(|| DatabaseError::CatalogObjectMissing {
                object: CatalogObject::Constraint,
                name: created,
            })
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
    /// principal lacking the right it needs.
    pub fn drop_constraint_with(
        &self,
        name: &str,
        if_exists: bool,
        options: &CatalogOptions,
    ) -> Result<bool, DatabaseError> {
        self.run_catalog_statement(options, drop_operation(name, if_exists), HandBack::Nothing)
            .map(|rows| dropped(&rows))
    }

    /// [`Self::drop_constraint_with`] for a caller that admitted the change
    /// and can admit it again, as [`Self::create_admitted_constraint`].
    ///
    /// # Errors
    ///
    /// As [`Self::drop_constraint_with`].
    pub fn drop_admitted_constraint(
        &self,
        name: &str,
        if_exists: bool,
        options: &CatalogOptions,
    ) -> Result<AdmittedRun<bool>, DatabaseError> {
        let mut unapplied = None;
        let rows = self.run_catalog_statement(
            options,
            drop_operation(name, if_exists),
            HandBack::UnappliedTerm(&mut unapplied),
        )?;
        Ok(match unapplied {
            Some(_) => AdmittedRun::AdmitAgain(()),
            None => AdmittedRun::Done(dropped(&rows)),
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
    /// carries that principal to where the log applies it.
    fn run_catalog_statement(
        &self,
        options: &CatalogOptions,
        root: LogicalOp,
        hand_back: HandBack<'_>,
    ) -> Result<Vec<coordinode_query::executor::row::Row>, DatabaseError> {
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
            budget: super::statement_budget(self.query_memory_limit, None, None),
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
                optimized: false,
                point: None,
            },
            super::Advice::Record(None),
            None,
            &session,
            TxnMode::AutoCommit,
            &mut None,
            None,
            hand_back,
        )
        .map(|(rows, _, _)| rows)
    }
}

/// The operation `CREATE CONSTRAINT` runs for `declaration`.
fn create_operation(declaration: ConstraintDeclaration) -> LogicalOp {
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
fn only_revision(published: &super::SchemaPublication) -> u64 {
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
