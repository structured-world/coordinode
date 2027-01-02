//! Schema packages: label definitions, edge type definitions and separate
//! constraints published together, in one catalog commit.
//!
//! Every declaration is checked against one consistent catalog read plus
//! the package itself, so a constraint may name a label the same package
//! defines, in any order. An absent object is created, an equal one is kept
//! as it is, and a different one is a conflict unless the declaration asks
//! for the change at the revision it was read at; an object the package does
//! not mention is left alone. A package that changes nothing commits
//! nothing. Building the indexes the new constraints own runs after the
//! commit and is awaited separately ([`Database::await_schema`]).

use core::time::Duration;
use std::borrow::Cow;
use std::collections::BTreeMap;

use coordinode_core::access::PrincipalId;
use coordinode_core::budget::{BudgetStop, MemoryCharge, QueryBudget, tree_bytes};
use coordinode_core::schema::definition::{
    ConstraintKind, ConstraintState, EdgeTypeSchema, LabelCandidate, LabelSchema, PropertyDef,
    SchemaMode,
};
use coordinode_core::schema::labels::LabelReading;
use coordinode_core::schema::names::{quoted, quoted_parts};
use coordinode_core::txn::command::ActingContext;
use coordinode_core::txn::operation::IntentDigest;
use coordinode_modality::LabelCertificationRecord;
use coordinode_modality::{LocalSchemaStore, SchemaStore as _, StoreError};
use coordinode_query::executor::constraint_plan::{
    ConstraintRequest, OwnedIndex, constraint_name_parts, plan_constraint, stage_owned_index,
};
use coordinode_query::executor::runner::{CatalogObject, ExecutionError};
use coordinode_query::index::GenerationId;
use coordinode_query::index::definition::PartialFilter;
use coordinode_storage::engine::transaction::Transaction;

use super::catalog::{check_label_declaration, refused, resolve_edge_identity};
use super::schema_calls::SchemaCalls;
use super::{Database, DatabaseError, ViewHolding};

/// The most declarations one package may carry. A larger one is refused
/// before any work, never split into several commits.
pub const MAX_SCHEMA_PACKAGE_DECLARATIONS: usize = 4096;

/// What a declaration asks of an object that already exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum Intent {
    /// Create it when absent, keep it when equal, refuse it when it differs.
    Ensure,
    /// Change it to this declaration, provided it is still at
    /// `expected_revision`, the revision the caller read it at. An absent
    /// object is refused: a change names something that exists.
    Change {
        /// The revision the object must be at.
        expected_revision: u64,
    },
}

/// A label definition in a package.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct LabelDeclaration {
    /// The type facts of the label. It declares no constraints: those are
    /// separate declarations.
    pub schema: LabelSchema,
    /// What to do when the label has a definition.
    pub intent: Intent,
}

/// An edge type definition in a package.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct EdgeTypeDeclaration {
    /// The type facts of the edge type.
    pub schema: EdgeTypeSchema,
    /// What to do when the edge type has a definition.
    pub intent: Intent,
}

/// A constraint in a package. A constraint is created or kept: changing one
/// is dropping it and declaring another.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct PackageConstraint {
    /// Its name; `None` derives one from the label, properties and kind.
    pub name: Option<String>,
    /// The label whose nodes it constrains, defined in the catalog, in the
    /// same package, or by neither (then the constraint gives it a FLEXIBLE
    /// definition).
    pub label: String,
    /// The constrained properties, in order.
    pub properties: Vec<String>,
    /// What it requires.
    pub kind: ConstraintKind,
    /// For a uniqueness, the nodes it holds among; `None` is every node of
    /// the label.
    pub scope: Option<PartialFilter>,
    /// The string property a uniqueness build may rewrite to end a stored
    /// duplicate; `None` fails the build on the first one.
    pub on_duplicate_rename: Option<String>,
}

/// Declarations published together. Each name appears at most once per
/// kind of object.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize)]
pub struct SchemaPackage {
    /// Label definitions.
    pub labels: Vec<LabelDeclaration>,
    /// Edge type definitions.
    pub edge_types: Vec<EdgeTypeDeclaration>,
    /// Constraints.
    pub constraints: Vec<PackageConstraint>,
}

impl SchemaPackage {
    /// How many declarations the package carries.
    pub fn len(&self) -> usize {
        self.labels.len() + self.edge_types.len() + self.constraints.len()
    }

    /// Whether the package declares nothing.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// What publication did with one declared object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Disposition {
    /// It was absent and is created.
    Created,
    /// It was there, equal to the declaration, and is kept unchanged.
    Retained,
    /// It was changed as the declaration asked.
    Changed,
}

/// One declared object after publication.
#[derive(Debug, Clone, PartialEq)]
pub struct PublishedObject {
    /// What kind of object it is.
    pub object: CatalogObject,
    /// Its name.
    pub name: String,
    /// For a constraint, the label it constrains; `None` for a definition.
    pub label: Option<String>,
    /// What publication did with it.
    pub disposition: Disposition,
    /// Its revision: a definition's own, or for a constraint the revision of
    /// its label's definition that holds it.
    pub revision: u64,
    /// For a constraint, where it is in its life. A validating one is
    /// enforced on every write while the build of its index checks the
    /// stored nodes.
    pub state: Option<ConstraintState>,
    /// The background work putting it in force: for a label, the proof of
    /// its candidate definition; for a constraint owning an index, that
    /// index's build. [`Database::await_schema`] waits for it,
    /// [`Database::index_build`] inspects a build and
    /// [`Database::cancel_index_build`] cancels either. `None` when it is in
    /// force already.
    pub operation: Option<GenerationId>,
}

impl PublishedObject {
    /// The work that has yet to end for the object to be in force; `None`
    /// for one the publication found or put in force. A constraint already
    /// active names the build that made it so in `operation`, not here.
    pub fn awaited_operation(&self) -> Option<GenerationId> {
        match self.state {
            Some(ConstraintState::Active) => None,
            _ => self.operation,
        }
    }
}

/// The outcome of publishing a package.
#[derive(Debug, Clone, PartialEq)]
pub struct SchemaPublication {
    /// Whether a catalog commit published anything. `false` when every
    /// declaration was already in place: nothing was written, scanned or
    /// started.
    pub committed: bool,
    /// Every declared object, labels first, then edge types, then
    /// constraints, each in declaration order.
    pub objects: Vec<PublishedObject>,
    /// The commit every object stands as reported from: the publication's
    /// own, or the last that changed one of them when it changed nothing.
    in_force_ts: Option<u64>,
}

/// Where a published definition or constraint is after a wait.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Readiness {
    /// It is in force over the stored data, and the next operation here can
    /// use it.
    Ready,
    /// The next operation cannot count on it yet: the proof of the
    /// definition, or the build of the constraint's index, is still running
    /// and the rules in force before still are; or it is in force, and an
    /// earlier commit still landing keeps new reads below it.
    /// [`Database::await_schema`] waits for either.
    Pending,
    /// The proof or build ended without putting it in force: a candidate
    /// definition is withdrawn with the rules in force before kept, a
    /// constraint withdrawn with its index. Nothing else the package
    /// published is undone.
    Failed(String),
}

/// The readiness of a publication's objects after a wait.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaReadiness {
    /// Each object of the publication, in its order.
    pub objects: Vec<(CatalogObject, String, Readiness)>,
}

impl SchemaReadiness {
    /// Whether every one is in force and can be used.
    pub fn all_ready(&self) -> bool {
        self.objects
            .iter()
            .all(|(_, _, readiness)| *readiness == Readiness::Ready)
    }

    /// The readiness of the object of `kind` named `name`.
    pub fn of(&self, kind: CatalogObject, name: &str) -> Option<&Readiness> {
        self.objects
            .iter()
            .find(|(k, n, _)| *k == kind && n == name)
            .map(|(_, _, r)| r)
    }
}

/// What staging does with a declared definition that already exists: the
/// two package intents, and the two contracts of the single-object calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Existing {
    /// Keep it when equal, refuse it when it differs.
    Ensure,
    /// Change it, provided it is at this revision.
    Change(u64),
    /// Refuse it, equal or not.
    Refuse,
    /// Change it at whatever revision this staging reads.
    Replace,
}

impl From<Intent> for Existing {
    fn from(intent: Intent) -> Self {
        match intent {
            Intent::Ensure => Self::Ensure,
            Intent::Change { expected_revision } => Self::Change(expected_revision),
        }
    }
}

/// What one publication declares, for whom and under which client operation:
/// all an attempt of it is staged from.
#[derive(Default)]
pub(super) struct Declarations {
    /// Whom it acts for; `None` is the embedding host's trusted access.
    pub(super) actor: Option<ActingContext>,
    /// The client operation its commit records, and what that means.
    pub(super) operation: Option<(crate::operation::OperationDescriptor, IntentDigest)>,
    /// The label definitions.
    pub(super) labels: Vec<(LabelSchema, Existing)>,
    /// The edge type definitions.
    pub(super) edge_types: Vec<(EdgeTypeSchema, Existing)>,
    /// The constraints.
    pub(super) constraints: Vec<PackageConstraint>,
}

impl Declarations {
    /// What publishing `package` as `options` say declares.
    ///
    /// # Errors
    ///
    /// The package is malformed on its own, whatever the catalog holds.
    pub(super) fn of_package(
        package: SchemaPackage,
        options: &PublishOptions,
    ) -> Result<Self, DatabaseError> {
        check_package(&package)?;
        let operation = match options.operation {
            Some(descriptor) => {
                let intent = crate::operation::package_intent(&package)
                    .map_err(|e| DatabaseError::Other(format!("encode the schema package: {e}")))?;
                Some((descriptor, intent))
            }
            None => None,
        };
        let SchemaPackage {
            labels,
            edge_types,
            constraints,
        } = package;
        Ok(Self {
            actor: options.actor.clone(),
            operation,
            labels: labels
                .into_iter()
                .map(|d| (d.schema, Existing::from(d.intent)))
                .collect(),
            edge_types: edge_types
                .into_iter()
                .map(|d| (d.schema, Existing::from(d.intent)))
                .collect(),
            constraints,
        })
    }
}

/// A publication that committed or found every declaration in place.
#[derive(Debug)]
pub(super) struct Published {
    /// What its caller is told.
    pub(super) report: SchemaPublication,
    /// The label definitions as its own commit published them, or, when it
    /// changed nothing, as it found them: whatever changes them next.
    pub(super) labels: Vec<LabelSchema>,
    /// The edge type definitions its own commit published.
    pub(super) edge_types: Vec<EdgeTypeSchema>,
    /// The commit all of it stands from, for the views chosen next.
    pub(super) in_view: Option<ViewHolding>,
}

/// What one attempt of a publication came to.
pub(super) enum Attempt {
    /// It committed, or found every declaration in place.
    Published(Published),
    /// It staged nothing: the declarations move carriers an earlier change
    /// still keeps apart, as this refusal says. It can be made again once
    /// those are folded back.
    Overlaps(StoreError),
}

/// Why [`Database::stage_declarations`] staged nothing.
#[derive(Debug)]
pub(super) enum StagingRefusal {
    /// The declarations move carriers an earlier, concluded change still
    /// keeps apart ([`StoreError::PartsNotFolded`]): they can be staged
    /// again once those are folded back.
    Overlap(StoreError),
    /// Any other refusal.
    Refused(DatabaseError),
}

impl From<DatabaseError> for StagingRefusal {
    fn from(refused: DatabaseError) -> Self {
        Self::Refused(refused)
    }
}

impl From<BudgetStop> for StagingRefusal {
    fn from(stop: BudgetStop) -> Self {
        Self::Refused(stop.into())
    }
}

impl From<StoreError> for StagingRefusal {
    fn from(refused: StoreError) -> Self {
        match refused {
            StoreError::PartsNotFolded { .. } => Self::Overlap(refused),
            other => Self::Refused(other.into()),
        }
    }
}

/// What [`Database::stage_declarations`] staged, for
/// [`Database::finish_publication`] to commit.
pub(super) struct StagedPackage {
    /// Every declared object, with its revision and operation as published.
    pub(super) objects: Vec<PublishedObject>,
    /// Whether anything is staged for a commit.
    changes: bool,
    /// The label definitions the commit publishes, or, with nothing to
    /// commit, those found in place.
    labels: Vec<LabelSchema>,
    /// The edge type definitions the commit publishes.
    edge_types: Vec<EdgeTypeSchema>,
    /// The indexes the commit publishes building.
    published: Vec<coordinode_query::index::IndexDefinition>,
    /// The certifications the commit admits.
    certifications: Vec<GenerationId>,
}

/// A label as the package stages it.
struct StagedLabel {
    /// Its definition as the commit publishes it; the facts the package
    /// declares are in it as if in force.
    schema: LabelSchema,
    /// Its revision in the catalog before the package, `None` when absent.
    read_revision: Option<u64>,
    /// Whether the package writes a new revision of it.
    dirty: bool,
    /// The facts that stay in force while the declared ones, or a constraint,
    /// are proved over the stored nodes; `None` when nothing is.
    proved_over: Option<ProvedOver>,
    /// Whether the commit itself must check every stored node against the
    /// definition, as for a new node key, whose index build activates it
    /// and so cannot wait for a proof of its presence part.
    checked_at_commit: bool,
    /// What the package makes an existing type imply, when it changes it:
    /// published as the candidate's implication while `schema` keeps the
    /// one in force, the carriers it moves reconciled before it is.
    implies_change: Option<Vec<String>>,
    /// The facts in force before the package (those of no definition for a
    /// new type), when the package declares others. `None` when it declares
    /// no facts, and for a new auxiliary label, whose kind takes effect with
    /// the commit or not at all.
    before: Option<(BTreeMap<String, PropertyDef>, SchemaMode)>,
    /// Whether it was found to disagree with a label it implies, or a type
    /// implying it, as they would be in force after the commit.
    disagrees: core::cell::Cell<bool>,
}

/// Which facts of a staged label stay in force while its candidate is proved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProvedOver {
    /// Those from before the package, [`StagedLabel::before`]: the declared
    /// ones could refuse a stored node, or wait for another label's.
    Before,
    /// The declared ones: the package adds a presence or type constraint,
    /// which the proof covers.
    Declared,
}

impl StagedLabel {
    /// The label as it is in force right after the package's commit: as
    /// declared, but for what waits for its proof.
    fn in_force(&self) -> LabelReading<'_> {
        match (self.proved_over, &self.before) {
            (Some(ProvedOver::Before), Some((properties, _))) => {
                LabelReading::declaring(&self.schema, properties)
            }
            _ => LabelReading::in_force(&self.schema),
        }
    }

    /// Leave the facts from before the package in force until the package's
    /// certification ends, though the declared ones could take effect with
    /// the commit. `false` when nothing of the declaration takes effect
    /// earlier already, or it cannot wait.
    fn hold_back(&mut self) -> bool {
        let Some((properties, mode)) = &self.before else {
            return false;
        };
        let new = self.read_revision.is_none();
        let early_implies = new && !self.schema.implies().is_empty();
        let early_facts = self.proved_over != Some(ProvedOver::Before)
            && (&self.schema.properties, self.schema.mode) != (properties, *mode);
        if !early_implies && !early_facts {
            return false;
        }
        if early_implies {
            self.implies_change = Some(self.schema.replace_implies(Vec::new()));
        }
        self.proved_over = Some(ProvedOver::Before);
        true
    }

    /// Exchange what the type implies in force with what the package makes it
    /// imply, when it changes that: `schema` then states the declaration in
    /// full, and is back as it was once they are exchanged again.
    fn exchange_implies(&mut self) {
        if let Some(implies) = self.implies_change.take() {
            self.implies_change = Some(self.schema.replace_implies(implies));
        }
    }
}

/// How many copies of a declared label's or edge type's name staging makes:
/// what each object is reported, kept and certified under.
const NAME_COPIES: u64 = 8;

/// How many copies of a declared constraint staging makes, its names counted
/// as often as the rest: the declaration, the request, the requirement
/// compared and the one planned, the owned index, the object reported and the
/// label it is certified under.
const CONSTRAINT_COPIES: u64 = 12;

/// What a name derived for an unnamed constraint adds to the names it is made
/// of.
const DERIVED_NAME: u64 = 64;

impl PackageConstraint {
    /// The name it is published under, piece by piece.
    fn name_parts(&self) -> impl Iterator<Item = &str> + Clone {
        constraint_name_parts(
            self.name.as_deref(),
            &self.label,
            &self.properties,
            &self.kind,
        )
    }

    /// What this allocated beside its own place.
    fn allocated_bytes(&self) -> u64 {
        let Self {
            name,
            label,
            properties,
            kind,
            scope,
            on_duplicate_rename,
        } = self;
        let texts = properties
            .iter()
            .chain(name)
            .chain(on_duplicate_rename)
            .chain([label]);
        (properties.capacity() * size_of::<String>()) as u64
            + texts.map(|text| text.capacity() as u64).sum::<u64>()
            + kind.allocated_bytes()
            + scope.as_ref().map_or(0, PartialFilter::allocated_bytes)
    }
}

impl Declarations {
    /// The places staging them takes in the lists and maps it keeps, whatever
    /// the declarations hold.
    fn staged_places(&self) -> u64 {
        type Declared = (
            (PublishedObject, Option<String>),
            (usize, OwnedIndex),
            coordinode_query::index::IndexDefinition,
            (String, GenerationId),
            String,
        );
        let labels = self.labels.len() + self.constraints.len();
        let declared = labels + self.edge_types.len();
        (declared * size_of::<Declared>()) as u64
            + (labels * size_of::<LabelSchema>()) as u64
            + (self.edge_types.len() * size_of::<EdgeTypeSchema>()) as u64
            + tree_bytes::<String, StagedLabel>(labels)
    }

    /// The names a publication binds before it stages anything, as the list
    /// of them grows.
    fn bound_names_bytes(&self) -> u64 {
        let implied: usize = self.labels.iter().map(|(s, _)| s.implies().len()).sum();
        let names = self.labels.len() + implied + self.constraints.len();
        // The list doubles as it fills, beside the one it leaves.
        (names * 3 * size_of::<&str>()) as u64
    }
}

impl StagedPackage {
    /// What the definitions and names this keeps allocated.
    fn held_bytes(&self) -> u64 {
        let named = |object: &PublishedObject| {
            let label = object.label.as_ref().map_or(0, String::capacity);
            (object.name.capacity() + label) as u64
        };
        let indexes = self.published.iter().map(|def| def.held_bytes());
        self.objects.iter().map(named).sum::<u64>()
            + self.labels.iter().map(LabelSchema::held_bytes).sum::<u64>()
            + self
                .edge_types
                .iter()
                .map(EdgeTypeSchema::held_bytes)
                .sum::<u64>()
            + indexes.sum::<u64>()
    }
}

/// How a schema package is published: the client operation it carries out
/// and whom it acts for. The default is the embedding host's own
/// publication, under no operation.
#[derive(Debug, Clone, Default)]
pub struct PublishOptions {
    /// The client operation the publication carries out: it takes effect at
    /// most once however the call is retried.
    pub operation: Option<crate::operation::OperationDescriptor>,
    /// Whom it acts for; `None` is the embedding host's trusted access.
    pub actor: Option<coordinode_core::txn::command::ActingContext>,
}

impl Database {
    /// Publish `package` in one catalog commit, or in none when every
    /// declaration is already in place. Returns each declared object with
    /// what publication did with it. Constraints that own an index are
    /// published validating with their builds started; [`Self::await_schema`]
    /// waits for them.
    ///
    /// # Errors
    ///
    /// Nothing is published when any declaration is refused: the package is
    /// larger than [`MAX_SCHEMA_PACKAGE_DECLARATIONS`] or names an object
    /// twice; a declaration differs from the object in place without asking
    /// for the change, or asks for one at a revision the object is no longer
    /// at; a definition or constraint is invalid or cannot hold; or the
    /// catalog could not be read or written, a concurrent change of the
    /// same objects included; or the package changes what a type implies
    /// while an earlier change of the same labels is still being proved, or
    /// was not folded back in the indexes within a statement's wait, which
    /// this call then spends waiting.
    pub fn publish_schema(
        &self,
        package: SchemaPackage,
    ) -> Result<SchemaPublication, DatabaseError> {
        self.publish_schema_with(package, &PublishOptions::default())
    }

    /// [`Self::publish_schema`] as `options` say: under a client operation,
    /// and acting for a principal. A principal's publication reads the
    /// catalog only while it holds a right on the namespace, and its commit
    /// is checked where the log applies it: a principal lacking the right to
    /// change the schema there commits a refusal that changes nothing.
    ///
    /// # Errors
    ///
    /// As [`Self::publish_schema`] and [`Self::publish_schema_as`];
    /// [`DatabaseError::AccessRefused`] for a principal holding no right on
    /// the namespace, or not owning the operation's issuer;
    /// [`DatabaseError::NamespaceMismatch`] for a principal bound to another
    /// namespace.
    pub fn publish_schema_with(
        &self,
        package: SchemaPackage,
        options: &PublishOptions,
    ) -> Result<SchemaPublication, DatabaseError> {
        SchemaCalls::on(self).publish_schema(package, options)
    }

    /// [`Self::publish_schema`] as the client operation `operation`: the
    /// catalog commit takes effect at most once however the call is
    /// retried. A retry after a lost reply of a publication that committed
    /// is refused with [`DatabaseError::OperationSettled`], and
    /// [`Self::resolve_operation`] tells how it stands without publishing
    /// again. A package that changes nothing commits nothing and records
    /// nothing under the operation.
    ///
    /// # Errors
    ///
    /// As [`Self::publish_schema`], and the operation already settled or
    /// not admissible.
    pub fn publish_schema_as(
        &self,
        package: SchemaPackage,
        operation: &crate::operation::OperationDescriptor,
    ) -> Result<SchemaPublication, DatabaseError> {
        self.publish_schema_with(
            package,
            &PublishOptions {
                operation: Some(*operation),
                actor: None,
            },
        )
    }

    /// One attempt to publish `declared`: one catalog read, one commit or
    /// none, acting for the principal when one is named, its label bindings
    /// and its commit both checked where the log applies them. Whom it acts
    /// for is admitted anew each time, before anything is read: a principal
    /// reads the catalog only while it holds a right on the namespace, and a
    /// retry of an operation that committed is answered by its outcome, not
    /// by the conflict its own commit now makes for it.
    ///
    /// `may_commit` is asked last, with everything staged: a refusal there
    /// publishes nothing. `budget` pays for what the attempt stages and for
    /// what its commit reads of the stored data, and ends both.
    ///
    /// # Errors
    ///
    /// As [`Self::publish_schema_with`], but for an overlap with an earlier
    /// change not folded back yet, which is an [`Attempt::Overlaps`].
    pub(super) fn attempt_publication(
        &self,
        declared: &Declarations,
        budget: std::sync::Arc<coordinode_core::budget::QueryBudget>,
        may_commit: impl FnOnce() -> Result<(), DatabaseError>,
    ) -> Result<Attempt, DatabaseError> {
        let principal = self.statement_principal(declared.actor.as_ref())?;
        #[cfg(feature = "tenancy")]
        if let Some(principal) = &principal {
            coordinode_storage::engine::access::may_read(
                self.engine.deployment(),
                principal,
                self.engine.namespace(),
            )?
            .map_err(DatabaseError::AccessRefused)?;
        }
        if let Some((descriptor, intent)) = &declared.operation {
            self.admit_operation(principal.as_ref(), descriptor, intent)?;
        }
        let names = budget.reserve(declared.bound_names_bytes())?;
        self.bind_declared_labels(
            principal.as_ref(),
            declared.labels.iter().map(|(schema, _)| schema),
            declared.constraints.iter().map(|c| c.label.as_str()),
        )?;
        drop(names);
        // The fold of an earlier change rewrites the definitions this one may
        // add its parts to; an overlap with it is waited out by the caller.
        let _folds = self.index_builds.hold_folds();
        let mut txn = self.begin_catalog_txn();
        txn.charge_writes_to(Some(budget));
        // The commit acts for the principal, checked where the log applies
        // it.
        if let Some(principal) = principal {
            txn.act_as(principal);
        }
        let staged = match self.stage_declarations(&mut txn, declared) {
            Ok(staged) => staged,
            Err(StagingRefusal::Refused(refused)) => return Err(refused),
            Err(StagingRefusal::Overlap(overlap)) => return Ok(Attempt::Overlaps(overlap)),
        };
        may_commit()?;
        // The commit records the operation; a concurrent attempt of the same
        // one that committed first refuses this commit there.
        if let Some((descriptor, intent)) = declared.operation
            && staged.changes
        {
            txn.bind_operation(descriptor.op, intent);
        }
        self.finish_publication(txn, staged).map(Attempt::Published)
    }

    /// Bind every label a publication declares, implies or constrains,
    /// before its catalog transaction begins: identities come from the one
    /// ordered allocator, so a first use racing the publication converges on
    /// the same identity, and the transaction's view holds the binding it
    /// declares. A label not bound yet is bound acting for `principal`: the
    /// member applying the binding checks it against the principal's right
    /// to write the namespace, and binds nothing for one without it.
    fn bind_declared_labels<'s>(
        &self,
        principal: Option<&PrincipalId>,
        labels: impl Iterator<Item = &'s LabelSchema>,
        constrained: impl Iterator<Item = &'s str>,
    ) -> Result<(), DatabaseError> {
        let mut names: Vec<&str> = Vec::new();
        for schema in labels {
            names.push(&schema.name);
            names.extend(schema.implies().iter().map(String::as_str));
        }
        names.extend(constrained);
        names.sort_unstable();
        names.dedup();
        for batch in names.chunks(coordinode_core::graph::intern::MAX_REGISTRATION_BATCH) {
            // An access refusal stays one: the conversion carries it as the
            // statement's commit would.
            self.fields
                .bind_labels_acting(principal, batch, None, Some(self.fields.asked_in()))
                .map_err(|e| DatabaseError::from(ExecutionError::from(e)))?;
        }
        Ok(())
    }

    /// Give the namespace its label lookup before a publication draws from
    /// the index allocator, when it has none in force. The lookup takes its
    /// identities from that allocator too; provisioned by the member's
    /// background work instead, between the publication's allocation and its
    /// commit, it would refuse a lone writer's change as concurrent.
    /// Provisioned here, that work finds the lookup in the catalog and writes
    /// nothing, and the allocation, read as the allocator stands now, comes
    /// after it. The lookup's definition is in the catalog before the
    /// publication reads the definitions its candidate's parts bind to.
    ///
    /// A provisioning another writer had already admitted is waited out, and
    /// the publication goes on with the lookup it published. A provisioning
    /// refused with no lookup in force fails the publication for that
    /// refusal's own cause: this member does not lead, a catalog change met
    /// it, the wait ran out.
    fn provision_label_lookup_before_allocation(&self) -> Result<(), DatabaseError> {
        use coordinode_query::index::LookupProvisioningError;
        if self.index_registry.label_lookup_in_force() {
            return Ok(());
        }
        match self.index_builds.provision_label_lookup_for_change() {
            Ok(_) => Ok(()),
            Err(LookupProvisioningError::Refused(refused)) => Err(DatabaseError::from(
                coordinode_query::executor::runner::catalog_commit_error(refused),
            )),
            Err(LookupProvisioningError::Failed(reason)) => Err(DatabaseError::Other(reason)),
        }
    }

    /// Stage every declaration in `txn` against the catalog it reads, plus
    /// the declarations staged before it: the definitions, name claims and
    /// build admissions a commit of `txn` publishes. None of the package's
    /// declarations commits here; the namespace's built-in label lookup may,
    /// before the package first draws from the index allocator
    /// ([`Self::provision_label_lookup_before_allocation`]).
    ///
    /// The transaction's budget pays for everything staging holds before it
    /// is taken, and for what it returns until the publication ends.
    pub(super) fn stage_declarations(
        &self,
        txn: &mut Transaction<'_>,
        declared: &Declarations,
    ) -> Result<StagedPackage, StagingRefusal> {
        let budget = coordinode_modality::index::WriteBudget::of(txn);
        let mut paid = budget.get().empty_charge();
        let places = declared.staged_places();
        paid.grow(places)?;
        let staged = self.stage_within(txn, declared, &mut paid)?;
        // The definitions replaced and the copies staged from are gone.
        let held = places + staged.held_bytes();
        match paid.bytes().checked_sub(held) {
            Some(gone) => paid.shrink(gone),
            None => paid.grow(held - paid.bytes())?,
        }
        paid.keep_until_query_ends();
        Ok(staged)
    }

    /// [`Self::stage_declarations`], `paid` covering the places of
    /// [`Declarations::staged_places`] already.
    fn stage_within(
        &self,
        txn: &mut Transaction<'_>,
        declared: &Declarations,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<StagedPackage, StagingRefusal> {
        let Declarations {
            labels,
            edge_types,
            constraints,
            ..
        } = declared;
        let store = LocalSchemaStore::new(&self.engine);
        let budget = paid.budget();
        let declared = labels.len() + edge_types.len() + constraints.len();
        let mut objects = Vec::with_capacity(declared);
        // The label whose new revision each created or changed label or
        // constraint is published at, known once every label is staged.
        let mut revision_of: Vec<Option<String>> = Vec::with_capacity(declared);

        // The declarations are copied: staging turns them into what the
        // commit writes, and a refused attempt is staged again from them.
        let mut staged: BTreeMap<String, StagedLabel> = BTreeMap::new();
        for (schema, existing) in labels {
            paid.grow(schema.held_bytes() + NAME_COPIES * schema.name.len() as u64)?;
            let (label, object) = stage_label(&store, txn, schema.clone(), *existing, paid)?;
            // A kept definition still moves to a new revision when the
            // package changes the label's constraints.
            revision_of.push(Some(object.name.clone()));
            objects.push(object);
            staged.insert(label.schema.name.clone(), label);
        }

        let mut edge_writes = Vec::with_capacity(edge_types.len());
        for (schema, existing) in edge_types {
            paid.grow(schema.held_bytes() + NAME_COPIES * schema.name.len() as u64)?;
            let (write, object) = stage_edge_type(&store, txn, schema.clone(), *existing, budget)?;
            revision_of.push(None);
            objects.push(object);
            edge_writes.extend(write);
        }

        let mut owned_indexes: Vec<(usize, OwnedIndex)> = Vec::with_capacity(constraints.len());
        for declaration in constraints {
            paid.grow(CONSTRAINT_COPIES * (declaration.allocated_bytes() + DERIVED_NAME))?;
            let label = label_for_constraint(&store, txn, &mut staged, &declaration.label, paid)?;
            let holder = label.schema.name.clone();
            let (object, owned) =
                self.stage_constraint(&store, txn, label, declaration.clone(), paid)?;
            if let Some(owned) = owned {
                owned_indexes.push((objects.len(), owned));
            }
            revision_of.push((object.disposition == Disposition::Created).then_some(holder));
            objects.push(object);
        }

        self.admit_label_kinds(txn, &mut staged)?;
        hold_back_mismatched(&mut staged, budget)?;
        // The labels whose carriers the package's implication changes move,
        // judged with every one of them in place at once: they are put in
        // force together, so their moves are one change.
        let mut moves = budget.empty_charge();
        let affected = moved_labels(&store, txn, &staged, &mut moves)?;
        let scope = self.admit_implications(txn, &staged)?;

        let changes = staged.values().any(|l| l.dirty) || !edge_writes.is_empty();
        if !changes {
            return Ok(StagedPackage {
                objects,
                changes,
                labels: staged.into_values().map(|l| l.schema).collect(),
                edge_types: Vec::new(),
                published: Vec::new(),
                certifications: Vec::new(),
            });
        }

        // One certification proves every label the package publishes a
        // candidate for, in one pass over the stored nodes.
        let certifies = staged
            .values()
            .any(|l| l.dirty && (l.proved_over.is_some() || l.implies_change.is_some()));
        // The certification and the owned indexes take identities from the
        // index allocator, which the namespace's label lookup takes from too.
        if certifies || !owned_indexes.is_empty() {
            self.provision_label_lookup_before_allocation()?;
        }

        // Each label the package changes gets one new revision, however many
        // of its declarations changed it.
        let indexes = coordinode_modality::LocalIndexStore::new(&self.engine);
        let operation = if certifies {
            use coordinode_modality::IndexStore as _;
            Some(indexes.allocate_generation_txn(txn)?)
        } else {
            None
        };
        if let Some(operation) = operation {
            coordinode_query::index::reconcile::propose_parts_txn(
                &self.engine,
                txn,
                operation,
                &affected,
                &scope,
            )?;
        }
        let mut certifications = Vec::with_capacity(staged.len());
        for label in staged.values_mut().filter(|l| l.dirty) {
            if let Some(certified) = save_staged_label(&store, txn, label, operation, paid)? {
                certifications.push(certified);
            }
        }
        if let Some(operation) = operation {
            use coordinode_modality::IndexStore as _;
            indexes.put_certification_txn(
                txn,
                &LabelCertificationRecord::accepted(
                    operation,
                    certifications.iter().map(|(l, _)| l.clone()).collect(),
                ),
                None,
            )?;
        }
        assign_operations_and_revisions(&mut objects, &revision_of, &certifications, &staged);
        for schema in &edge_writes {
            store.save_edge_type_txn(txn, schema)?;
        }
        let published = self.publish_owned_indexes(txn, owned_indexes, &mut objects)?;
        Ok(StagedPackage {
            objects,
            changes,
            labels: staged
                .into_values()
                .filter(|l| l.dirty)
                .map(|l| l.schema)
                .collect(),
            edge_types: edge_writes,
            published,
            certifications: operation.into_iter().collect(),
        })
    }

    /// What each created or changed label is to its nodes, judged with every
    /// label the package declares in place.
    fn admit_label_kinds(
        &self,
        txn: &mut Transaction<'_>,
        staged: &mut BTreeMap<String, StagedLabel>,
    ) -> Result<(), DatabaseError> {
        staged.values_mut().for_each(StagedLabel::exchange_implies);
        for label in staged.values().filter(|l| l.dirty) {
            let declared = |name: &str| staged.get(name).map(|l| Cow::Borrowed(&l.schema));
            coordinode_query::executor::label_kinds::admit_label_kind(
                &self.engine,
                txn,
                &label.schema,
                label.read_revision.is_none(),
                &declared,
            )?;
        }
        staged.values_mut().for_each(StagedLabel::exchange_implies);
        Ok(())
    }

    /// Hold what the package makes its types imply, judged as one change,
    /// against the changes of other publications not concluded yet, and what
    /// its new types imply from its commit on against the stored nodes of the
    /// types that implied their names before. The answer is what the parts of
    /// concluded changes are held to.
    fn admit_implications(
        &self,
        txn: &mut Transaction<'_>,
        staged: &BTreeMap<String, StagedLabel>,
    ) -> Result<coordinode_query::index::overlap::ChangeScope, StagingRefusal> {
        use coordinode_query::index::overlap::ImpliesChange;
        // A label the package keeps as it is is read in the transaction, as
        // one it does not name.
        let own = |name: &str| staged.get(name).filter(|l| l.dirty).map(|l| &l.schema);
        let defined = |name: &str| {
            staged.get(name).filter(|l| l.dirty).map(|l| {
                coordinode_query::executor::label_kinds::Defined {
                    implies: l.schema.implies(),
                    first: l.read_revision.is_none(),
                }
            })
        };
        let mut changes = Vec::new();
        for (name, label) in staged.iter().filter(|(_, l)| l.dirty) {
            let in_force = label.schema.implies();
            let new = label.read_revision.is_none();
            if new {
                coordinode_query::executor::label_kinds::admit_first_implication(
                    &self.engine,
                    txn,
                    &label.schema,
                    &defined,
                )
                .map_err(DatabaseError::from)?;
            }
            let (before, after): (&[String], &[String]) = match &label.implies_change {
                Some(after) => (in_force, after),
                None if new => (&[], in_force),
                None => continue,
            };
            changes.push(ImpliesChange {
                label: name,
                before,
                after,
                at_commit: label.implies_change.is_none(),
            });
        }
        Ok(coordinode_query::index::overlap::admit_changes_txn(
            &self.engine,
            txn,
            &changes,
            &own,
        )?)
    }

    /// Stage the indexes the package's constraints own, each object taking
    /// its index's generation as its operation; a name another index holds
    /// is refused as taken.
    fn publish_owned_indexes(
        &self,
        txn: &mut Transaction<'_>,
        owned_indexes: Vec<(usize, OwnedIndex)>,
        objects: &mut [PublishedObject],
    ) -> Result<Vec<coordinode_query::index::IndexDefinition>, DatabaseError> {
        let mut published = Vec::with_capacity(owned_indexes.len());
        for (at, owned) in owned_indexes {
            let def = stage_owned_index(&self.engine, txn, owned).map_err(|e| match e {
                coordinode_modality::StoreError::IndexNameTaken(name) => {
                    DatabaseError::from(ExecutionError::CatalogObjectExists {
                        object: CatalogObject::Index,
                        name,
                    })
                }
                other => DatabaseError::from(ExecutionError::from(other)),
            })?;
            objects[at].operation = Some(def.generation);
            published.push(def);
        }
        Ok(published)
    }

    /// Commit what [`Self::stage_declarations`] staged in `txn`, then
    /// register the indexes it published and start their builds. A package
    /// that changed nothing commits nothing.
    pub(super) fn finish_publication(
        &self,
        txn: Transaction<'_>,
        staged: StagedPackage,
    ) -> Result<Published, DatabaseError> {
        let StagedPackage {
            objects,
            changes,
            labels,
            edge_types,
            published,
            certifications,
        } = staged;
        if !changes {
            // Every object was in place: nothing to commit, scan or start.
            // The answer reads as "published", so what it reports is made
            // as durable as a publishing call's answer would be.
            drop(txn);
            if self.write_concern.journal == coordinode_core::txn::write_concern::Journal::Journal {
                self.engine.sync_applied()?;
            }
            let in_force_ts = self.last_changed_at(&objects)?;
            return Ok(Published {
                report: SchemaPublication {
                    committed: false,
                    objects,
                    in_force_ts,
                },
                labels,
                edge_types,
                in_view: in_force_ts.map(|at| self.view_holding(at)),
            });
        }
        let budget = txn.write_budget();
        let in_force_ts = match self.commit_catalog_txn(txn) {
            Ok(committed) => committed.map(|ts| ts.as_raw()),
            Err(refused) => {
                return Err(self.name_refusing_node(refused, &labels, budget.as_deref()));
            }
        };
        for def in published {
            self.index_registry
                .register_published(&self.engine, def.id)
                .map_err(ExecutionError::from)?;
            self.index_builds
                .submit(def.generation)
                .map_err(DatabaseError::Other)?;
        }
        let page_bytes = self.index_builds.config().maintenance_page_bytes;
        for operation in certifications {
            // This member's writers keep the parts the publication proposed
            // from the next write on.
            coordinode_query::index::reconcile::register_parts_of(
                &self.engine,
                &self.index_registry,
                operation,
                &coordinode_core::budget::QueryBudget::new(page_bytes),
            )
            .map_err(ExecutionError::from)?;
            self.index_builds
                .submit_certification(operation)
                .map_err(DatabaseError::Other)?;
        }
        Ok(Published {
            report: SchemaPublication {
                committed: true,
                objects,
                in_force_ts,
            },
            labels,
            edge_types,
            in_view: in_force_ts.map(|at| self.view_holding(at)),
        })
    }

    /// The last commit that changed the definition of one of `objects`, a
    /// constraint being part of its label's.
    fn last_changed_at(&self, objects: &[PublishedObject]) -> Result<Option<u64>, DatabaseError> {
        let store = LocalSchemaStore::new(&self.engine);
        let mut last = None;
        for object in objects {
            let changed = if object.object == CatalogObject::EdgeType {
                store.edge_type_changed_at(&object.name)
            } else {
                store.label_changed_at(object.label.as_deref().unwrap_or(&object.name))
            };
            last = last.max(changed.map_err(ExecutionError::from)?);
        }
        Ok(last)
    }

    /// The commit `publication` stands from, for the views chosen next.
    pub(super) fn publication_in_view(
        &self,
        publication: &SchemaPublication,
    ) -> Option<ViewHolding> {
        publication.in_force_ts.map(|at| self.view_holding(at))
    }

    /// The commit in which the certification or index build `operation` put
    /// what it proved in force, for the views chosen next; `None` for one
    /// that put nothing in force, or has no record any more.
    pub(super) fn put_in_force_by(
        &self,
        operation: GenerationId,
    ) -> Result<Option<ViewHolding>, DatabaseError> {
        use coordinode_modality::{BuildState, IndexStore as _};
        let indexes = coordinode_modality::LocalIndexStore::new(&self.engine);
        let certified = indexes
            .load_certification(operation)
            .map_err(ExecutionError::from)?
            .map(|(record, at)| (record.state, at));
        let ended = match certified {
            Some(ended) => Some(ended),
            None => indexes
                .load_build(operation)
                .map_err(ExecutionError::from)?
                .map(|(record, at)| (record.state, at)),
        };
        Ok(ended
            .filter(|(state, _)| *state == BuildState::Published)
            .map(|(_, at)| self.view_holding(at)))
    }

    /// Wait up to `wait` for every definition and constraint `publication`
    /// reports to be in force and usable by the next operation: a candidate
    /// definition proved over the stored nodes, a constraint's index built,
    /// and no earlier commit still in flight that keeps new reads below them.
    /// Waiting cancels nothing: work outwaited goes on, and a failed one
    /// leaves every other published object in place.
    ///
    /// # Errors
    ///
    /// As [`Self::await_operations`].
    pub fn await_schema(
        &self,
        publication: &SchemaPublication,
        wait: Duration,
    ) -> Result<SchemaReadiness, DatabaseError> {
        SchemaCalls::on(self).await_schema(publication, wait)
    }

    /// Where every definition and constraint `publication` reports stands,
    /// its operations having come to `outcomes` and its own commit being
    /// `in_view` or not yet.
    pub(super) fn readiness_after(
        &self,
        publication: &SchemaPublication,
        outcomes: Vec<(GenerationId, Readiness)>,
        in_view: bool,
    ) -> Result<SchemaReadiness, DatabaseError> {
        let outcomes: rustc_hash::FxHashMap<GenerationId, Readiness> =
            outcomes.into_iter().collect();
        use coordinode_modality::IndexStore as _;
        let indexes = coordinode_modality::LocalIndexStore::new(&self.engine);
        let mut objects = Vec::with_capacity(publication.objects.len());
        for o in &publication.objects {
            let readiness = match o.awaited_operation() {
                None if in_view => Readiness::Ready,
                None => Readiness::Pending,
                Some(operation) => match outcomes.get(&operation) {
                    None | Some(Readiness::Pending) => Readiness::Pending,
                    Some(Readiness::Ready) => Readiness::Ready,
                    // A certification proves several labels and refuses
                    // each on its own: its record tells which it refused.
                    Some(Readiness::Failed(why)) => {
                        let label = o.label.as_deref().unwrap_or(o.name.as_str());
                        match indexes
                            .load_certification(operation)
                            .map_err(ExecutionError::from)?
                        {
                            Some((record, at)) => match record.refusal_of(label) {
                                Some(refusal) => Readiness::Failed(refusal.to_string()),
                                None if record.labels.iter().any(|l| l == label) => {
                                    if self.view_holding(at).is_met() {
                                        Readiness::Ready
                                    } else {
                                        Readiness::Pending
                                    }
                                }
                                None => Readiness::Failed(why.clone()),
                            },
                            None => Readiness::Failed(why.clone()),
                        }
                    }
                },
            };
            objects.push((o.object, o.name.clone(), readiness));
        }
        Ok(SchemaReadiness { objects })
    }

    /// Wait up to `wait`, for all of them together, for the background
    /// schema operations `operations` (label certifications and index
    /// builds) to end, and report each: `Ready` once its object is in force
    /// and the next operation can use it.
    /// An operation nothing records is reported failed. Waiting cancels
    /// nothing.
    ///
    /// # Errors
    ///
    /// [`DatabaseError::SettingsRefused`] for a wait whose end the clock
    /// cannot represent, before any wait (the operations go on); a record
    /// could not be read, or the answer could not be made durable.
    pub fn await_operations(
        &self,
        operations: &[GenerationId],
        wait: Duration,
    ) -> Result<Vec<(GenerationId, Readiness)>, DatabaseError> {
        SchemaCalls::on(self).await_operations(operations, wait)
    }

    /// Make what background work committed durable before an answer names it
    /// in force, where commits are acknowledged durable: that work commits
    /// unsynced.
    pub(super) fn sync_concluded(&self) -> Result<(), DatabaseError> {
        if self.write_concern.journal == coordinode_core::txn::write_concern::Journal::Journal {
            self.engine.sync_applied()?;
        }
        Ok(())
    }

    /// The error a refused publication reports: when the commit refused it
    /// because stored nodes break a definition it publishes, which node and
    /// why; any other refusal as it is. Only a refused publication looks
    /// for the node, so an accepted one pays no second pass over the data;
    /// `budget`, the publication's, pays for looking and ends it.
    fn name_refusing_node(
        &self,
        refused: DatabaseError,
        labels: &[LabelSchema],
        budget: Option<&coordinode_core::budget::QueryBudget>,
    ) -> DatabaseError {
        if !matches!(
            refused,
            DatabaseError::InvariantRefused {
                transaction: None,
                ..
            }
        ) {
            return refused;
        }
        let none = coordinode_storage::engine::transaction::WriteBuffer::new();
        for schema in labels {
            match coordinode_storage::engine::claims::evaluate::first_label_schema_violation(
                &self.engine,
                schema,
                &none,
                budget,
            ) {
                Ok(Some(violation)) => {
                    return ExecutionError::SchemaViolation(format!(
                        "the definition of :{} is not published: node {} breaks it ({})",
                        schema.name,
                        violation.node.to_element_id(),
                        violation.reason
                    ))
                    .into();
                }
                Ok(None) => {}
                // The refusal stands; failing to explain it does not replace
                // it.
                Err(_) => return refused,
            }
        }
        refused
    }

    /// Stage constraint `declaration` on `label`, as the package has it so
    /// far. Returns the object and, for a new constraint owning an index,
    /// that index to publish building.
    fn stage_constraint(
        &self,
        store: &LocalSchemaStore<'_>,
        txn: &mut Transaction<'_>,
        label: &mut StagedLabel,
        declaration: PackageConstraint,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(PublishedObject, Option<OwnedIndex>), DatabaseError> {
        let request = ConstraintRequest {
            name: declaration.name,
            label: declaration.label,
            properties: declaration.properties,
            kind: declaration.kind,
            scope: declaration.scope,
            on_duplicate_rename: declaration.on_duplicate_rename,
            sparse: None,
            maintenance: None,
        };
        let name = request.resolved_name();
        let requirement = request.requirement();
        let retained = |existing: &coordinode_core::schema::definition::NodeConstraint,
                        label: &StagedLabel| PublishedObject {
            object: CatalogObject::Constraint,
            name: existing.name.clone(),
            label: Some(label.schema.name.clone()),
            disposition: Disposition::Retained,
            revision: label.read_revision.unwrap_or(label.schema.schema_revision),
            state: Some(existing.state),
            operation: match existing.owns_index() {
                true => self
                    .index_registry
                    .get(&existing.name)
                    .filter(|d| d.owner.as_deref() == Some(existing.name.as_str()))
                    .map(|d| d.generation),
                // A presence or type constraint still validating is proved
                // with its label's candidate.
                false => (existing.state == ConstraintState::Validating)
                    .then(|| label.schema.candidate().map(|c| c.operation))
                    .flatten(),
            },
        };
        if let Some(holder) = store.constraint_label_txn(txn, &name)? {
            let existing = (holder == request.label)
                .then(|| label.schema.constraint(&name))
                .flatten()
                .filter(|existing| existing.same_requirement(&requirement));
            return match existing {
                Some(existing) => Ok((retained(existing, label), None)),
                None => Err(ExecutionError::CatalogObjectDiffers {
                    object: CatalogObject::Constraint,
                    name,
                    revision: label.read_revision.unwrap_or(0),
                }
                .into()),
            };
        }
        // An unnamed declaration is answered by an equal constraint under
        // another name; a named one asks for that name.
        if let Some(existing) = label
            .schema
            .constraints()
            .iter()
            .find(|c| c.same_requirement(&requirement))
        {
            if request.name.is_none() || existing.name == name {
                return Ok((retained(existing, label), None));
            }
            return Err(ExecutionError::CatalogObjectExists {
                object: CatalogObject::Constraint,
                name: existing.name.clone(),
            }
            .into());
        }
        // Whether an index already holds the name is the catalog's to say,
        // through the publication of the owned index below: an in-memory
        // registry read here could see an index committed after this
        // transaction's view and answer "exists" where the commit would
        // only meet a conflict to retry.
        let mut planned = plan_constraint(&request, Some(&label.schema))?;
        if planned.constraint.checks_each_node() {
            if planned.owned_index.is_some() {
                // A node key's index build activates it, so its presence
                // part is checked at the commit, as before.
                label.checked_at_commit = true;
            } else {
                if label.read_revision.is_some() && label.schema.candidate().is_some() {
                    return Err(refused(format!(
                        "the definition of :{} is still being certified; wait for it or cancel \
                         it before adding constraint '{name}'",
                        label.schema.name
                    )));
                }
                // Proved over the stored nodes with the label, enforced on
                // every write meanwhile.
                planned.constraint.state = ConstraintState::Validating;
                label.proved_over.get_or_insert(ProvedOver::Declared);
            }
        }
        store.claim_constraint_name_txn(txn, &name, &request.label)?;
        let state = planned.constraint.state;
        label
            .schema
            .add_constraint_within(planned.constraint, paid)?;
        label.dirty = true;
        Ok((
            PublishedObject {
                object: CatalogObject::Constraint,
                name,
                label: Some(request.label),
                disposition: Disposition::Created,
                revision: 0,
                state: Some(state),
                operation: None,
            },
            planned.owned_index,
        ))
    }
}

/// Refuse a package too large to publish, or naming one object twice,
/// before reading the catalog. No budget is open yet: names are compared in
/// place, through at most [`MAX_SCHEMA_PACKAGE_DECLARATIONS`] references, and
/// a refusal quotes them within bounds.
fn check_package(package: &SchemaPackage) -> Result<(), DatabaseError> {
    if package.len() > MAX_SCHEMA_PACKAGE_DECLARATIONS {
        return Err(refused(format!(
            "a schema package carries at most {MAX_SCHEMA_PACKAGE_DECLARATIONS} declarations, \
             this one {}",
            package.len()
        )));
    }
    let twice = |kind: &str, name: &dyn core::fmt::Display| {
        refused(format!("the package declares {kind} '{name}' twice"))
    };
    let named = |d: &LabelDeclaration, e: &LabelDeclaration| d.schema.name.cmp(&e.schema.name);
    if let Some(declaration) = declared_twice(&package.labels, named) {
        return Err(twice("label", &quoted(&declaration.schema.name)));
    }
    for declaration in &package.labels {
        check_label_declaration(&declaration.schema)?;
    }
    let named =
        |d: &EdgeTypeDeclaration, e: &EdgeTypeDeclaration| d.schema.name.cmp(&e.schema.name);
    if let Some(declaration) = declared_twice(&package.edge_types, named) {
        return Err(twice("edge type", &quoted(&declaration.schema.name)));
    }
    let named = |d: &PackageConstraint, e: &PackageConstraint| {
        let bytes = |c| PackageConstraint::name_parts(c).flat_map(str::bytes);
        bytes(d).cmp(bytes(e))
    };
    if let Some(declaration) = declared_twice(&package.constraints, named) {
        return Err(twice("constraint", &quoted_parts(declaration.name_parts())));
    }
    Ok(())
}

/// A declaration another of `declared` has the same name as, told by `order`.
fn declared_twice<D>(declared: &[D], order: impl Fn(&D, &D) -> core::cmp::Ordering) -> Option<&D> {
    let mut sorted: Vec<&D> = declared.iter().collect();
    sorted.sort_unstable_by(|a, b| order(a, b));
    let twice = sorted.windows(2).find(|w| order(w[0], w[1]).is_eq())?;
    Some(twice[0])
}

/// Refuse a definition at revision `read` that `existing` does not let be
/// kept or changed: a call that creates only, or a change expecting
/// another revision.
fn check_existing(
    object: CatalogObject,
    name: &str,
    existing: Existing,
    read: u64,
) -> Result<(), DatabaseError> {
    match existing {
        Existing::Refuse => Err(ExecutionError::CatalogObjectExists {
            object,
            name: name.to_string(),
        }
        .into()),
        Existing::Change(expected) if expected != read => {
            Err(ExecutionError::CatalogRevisionMismatch {
                object,
                name: name.to_string(),
                expected,
                current: Some(read),
            }
            .into())
        }
        _ => Ok(()),
    }
}

/// Stage label `schema` against the catalog `txn` reads, conditioning
/// the commit on the label's definition still being the one read, which
/// `paid` covers.
fn stage_label(
    store: &LocalSchemaStore<'_>,
    txn: &mut Transaction<'_>,
    mut schema: LabelSchema,
    existing: Existing,
    paid: &mut MemoryCharge<'_>,
) -> Result<(StagedLabel, PublishedObject), DatabaseError> {
    let name = schema.name.clone();
    let current = store.load_label_for_update_txn(txn, &name, Some(paid))?;
    let object = |disposition, revision| PublishedObject {
        object: CatalogObject::Label,
        name: name.clone(),
        label: None,
        disposition,
        revision,
        state: None,
        operation: None,
    };
    let Some(mut current) = current else {
        if let Existing::Change(expected) = existing {
            return Err(ExecutionError::CatalogRevisionMismatch {
                object: CatalogObject::Label,
                name,
                expected,
                current: None,
            }
            .into());
        }
        let revision = schema.schema_revision;
        // A kind or implication that nodes already stored under the name
        // cannot have is checked against them at the commit, with writers
        // under the binding they used held out: a scan before it would miss
        // a node stored meanwhile.
        let checked_at_commit = schema.is_auxiliary() || !schema.implies().is_empty();
        // Until proved, the label is held to nothing more than it was
        // without a definition.
        let undeclared = || (BTreeMap::new(), SchemaMode::Flexible);
        let to_prove = !checked_at_commit && schema.facts_can_refuse_nodes();
        return Ok((
            StagedLabel {
                before: (!schema.is_auxiliary()).then(undeclared),
                schema,
                read_revision: None,
                dirty: true,
                proved_over: to_prove.then_some(ProvedOver::Before),
                checked_at_commit,
                implies_change: None,
                disagrees: Default::default(),
            },
            object(Disposition::Created, revision),
        ));
    };
    let read = current.schema_revision;
    check_existing(CatalogObject::Label, &name, existing, read)?;
    // A candidate being proved is what the label is declared as.
    if !current.is_table() && current.is_declared_by(&schema) {
        let operation = current.candidate().map(|c| c.operation);
        let mut retained = object(Disposition::Retained, read);
        retained.operation = operation;
        return Ok((
            StagedLabel {
                schema: current,
                read_revision: Some(read),
                dirty: false,
                proved_over: None,
                checked_at_commit: false,
                implies_change: None,
                before: None,
                disagrees: Default::default(),
            },
            retained,
        ));
    }
    if existing == Existing::Ensure {
        return Err(ExecutionError::CatalogObjectDiffers {
            object: CatalogObject::Label,
            name,
            revision: read,
        }
        .into());
    }
    if current.is_table() {
        return Err(refused(format!(
            ":{name} is a TABLE; its definition changes through table DDL"
        )));
    }
    if current.temporal != schema.temporal {
        return Err(refused(format!(
            "whether :{name} is temporal is fixed when it is created"
        )));
    }
    // Stored nodes carry what the label was when they were written: its kind
    // stays as created. What a type implies may change: the carriers it
    // moves are reconciled before the change is put in force, so the
    // implication in force stays until then.
    if current.kind() != schema.kind() {
        return Err(refused(format!(
            "whether :{name} is a type or an auxiliary label is fixed when it is created"
        )));
    }
    let implies_change = (current.implies() != schema.implies()).then(|| {
        let in_force = current.replace_implies(Vec::new());
        schema.replace_implies(in_force)
    });
    if let Some(candidate) = current.candidate() {
        return Err(refused(format!(
            "the definition of :{name} declared by operation {} is still being certified; \
             wait for it or cancel it before changing the label",
            candidate.operation.as_raw()
        )));
    }
    for constraint in current.constraints() {
        if let Some(conflict) = schema.constraint_conflict(constraint) {
            return Err(refused(format!(
                "constraint '{}' cannot hold under the new definition: {conflict}",
                constraint.name
            )));
        }
    }
    debug_assert!(
        schema.constraints().is_empty(),
        "checked when it was declared"
    );
    schema.succeed(&mut current);
    let to_prove = schema.facts_can_refuse_nodes();
    Ok((
        StagedLabel {
            before: Some((current.properties, current.mode)),
            schema,
            read_revision: Some(read),
            dirty: true,
            proved_over: to_prove.then_some(ProvedOver::Before),
            checked_at_commit: false,
            implies_change,
            disagrees: Default::default(),
        },
        object(Disposition::Changed, read),
    ))
}

/// The labels whose carriers the package's implication changes move, with
/// their names, in identity order: for each type it makes imply other
/// labels, what the type carries through its implication before and after,
/// each implied label bringing its own closure, every label the package
/// declares judged as it declares it.
fn moved_labels(
    store: &LocalSchemaStore<'_>,
    txn: &mut Transaction<'_>,
    staged: &BTreeMap<String, StagedLabel>,
    paid: &mut MemoryCharge<'_>,
) -> Result<Vec<(coordinode_core::schema::label_id::LabelId, String)>, DatabaseError> {
    use coordinode_query::executor::label_kinds::{ImpliesAround, moved_by_implications};
    let changing = staged.iter().filter(|(_, l)| l.implies_change.is_some());
    let around = |name: &str| {
        let label = staged.get(name)?;
        let before = label.schema.implies();
        let after = label.implies_change.as_deref().unwrap_or(before);
        Some(ImpliesAround { before, after })
    };
    let changing = changing.map(|(name, _)| name.as_str());
    Ok(moved_by_implications(store, txn, changing, &around, paid)?)
}

/// Stage edge type `declaration` against the catalog `txn` reads,
/// conditioning the commit on its definition still being the one read.
/// Returns the definition to write, if any. `budget` pays for the one read
/// while the two are compared.
fn stage_edge_type(
    store: &LocalSchemaStore<'_>,
    txn: &mut Transaction<'_>,
    mut schema: EdgeTypeSchema,
    existing: Existing,
    budget: &QueryBudget,
) -> Result<(Option<EdgeTypeSchema>, PublishedObject), DatabaseError> {
    resolve_edge_identity(&mut schema)?;
    let name = schema.name.clone();
    let mut paid = budget.empty_charge();
    let current = store.load_edge_type_for_update_txn(txn, &name, Some(&mut paid))?;
    let object = |disposition, revision| PublishedObject {
        object: CatalogObject::EdgeType,
        name: name.clone(),
        label: None,
        disposition,
        revision,
        state: None,
        operation: None,
    };
    // The first definition, whether or not edges are stored under the name:
    // the commit checks those against it.
    let Some(current) = current else {
        if let Existing::Change(expected) = existing {
            return Err(ExecutionError::CatalogRevisionMismatch {
                object: CatalogObject::EdgeType,
                name,
                expected,
                current: None,
            }
            .into());
        }
        let revision = schema.schema_revision;
        return Ok((Some(schema), object(Disposition::Created, revision)));
    };
    let read = current.schema_revision;
    check_existing(CatalogObject::EdgeType, &name, existing, read)?;
    schema.placement = current.placement;
    schema.schema_revision = read;
    if schema == current {
        return Ok((None, object(Disposition::Retained, read)));
    }
    if existing == Existing::Ensure {
        return Err(ExecutionError::CatalogObjectDiffers {
            object: CatalogObject::EdgeType,
            name,
            revision: read,
        }
        .into());
    }
    if current.temporal != schema.temporal {
        return Err(refused(format!(
            "whether edge type '{name}' is temporal is fixed when it is created"
        )));
    }
    if current.discriminator() != schema.discriminator() {
        return Err(refused(format!(
            "what identifies an edge of type '{name}' is fixed when it is created"
        )));
    }
    schema.schema_revision = read
        .checked_add(1)
        .ok_or_else(|| refused(format!("edge type '{name}' has no schema revision left")))?;
    let revision = schema.schema_revision;
    Ok((Some(schema), object(Disposition::Changed, revision)))
}

/// The staged label a constraint declares on: one the package already
/// staged, or the stored definition read for update, or, for a label
/// without one, a FLEXIBLE definition staged as new. `paid` covers the
/// stored one.
fn label_for_constraint<'s>(
    store: &LocalSchemaStore<'_>,
    txn: &mut Transaction<'_>,
    staged: &'s mut BTreeMap<String, StagedLabel>,
    name: &str,
    paid: &mut MemoryCharge<'_>,
) -> Result<&'s mut StagedLabel, DatabaseError> {
    use std::collections::btree_map::Entry;
    Ok(match staged.entry(name.to_owned()) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => {
            let current = store.load_label_for_update_txn(txn, name, Some(paid))?;
            let read_revision = current.as_ref().map(|s| s.schema_revision);
            let schema = match current {
                Some(current) => current,
                None => {
                    // A label without a definition is enforced as FLEXIBLE;
                    // the definition the constraint gives it keeps that. The
                    // declaration paid for its name.
                    let mut s = LabelSchema::new_node_id(name);
                    s.set_mode(SchemaMode::Flexible);
                    paid.grow(s.held_bytes())?;
                    s
                }
            };
            entry.insert(StagedLabel {
                schema,
                read_revision,
                dirty: read_revision.is_none(),
                proved_over: None,
                checked_at_commit: false,
                implies_change: None,
                before: None,
                disagrees: Default::default(),
            })
        }
    })
}

/// Hold back every declaration that would take effect with the commit while
/// a type it implies, or one implying it, stays as it was until the package's
/// certification ends, when the two disagree in between: they come into force
/// together. What still disagrees after it, the commit refuses.
fn hold_back_mismatched(
    staged: &mut BTreeMap<String, StagedLabel>,
    budget: &QueryBudget,
) -> Result<(), BudgetStop> {
    loop {
        for child in staged.values() {
            for parent in child.schema.implies() {
                budget.work(1)?;
                if let Some(parent) = staged.get(parent)
                    && !child.in_force().agrees_with(parent.in_force())
                {
                    child.disagrees.set(true);
                    parent.disagrees.set(true);
                }
            }
        }
        // One held back can disagree with another that is not: again, until
        // none is. Each is held back once at most.
        let mut held = false;
        for label in staged.values_mut() {
            if label.disagrees.take() {
                held |= label.hold_back();
            }
        }
        if !held {
            return Ok(());
        }
    }
}

/// Write one created or changed label at its next revision: checked at the
/// commit, published as a candidate the certification `operation` proves, or
/// admitted as refusing no stored node. The label and the operation when it
/// is certified.
fn save_staged_label(
    store: &LocalSchemaStore<'_>,
    txn: &mut Transaction<'_>,
    label: &mut StagedLabel,
    operation: Option<GenerationId>,
    paid: &mut MemoryCharge<'_>,
) -> Result<Option<(String, GenerationId)>, DatabaseError> {
    if let Some(read) = label.read_revision {
        label.schema.schema_revision = read.checked_add(1).ok_or_else(|| {
            refused(format!(
                "label '{}' has no schema revision left",
                label.schema.name
            ))
        })?;
    }
    // Declared facts that could refuse a stored node, or a changed
    // implication, are published as a candidate, proved and reconciled in
    // the background; the facts in force stay until the proof puts it in
    // force.
    let implies = label.implies_change.take();
    let mut certified = None;
    if let Some(operation) = operation
        && (label.proved_over.is_some() || implies.is_some())
    {
        let (declared, declared_mode) = match (label.proved_over.take(), label.before.take()) {
            (Some(ProvedOver::Before), Some((properties, mode))) => (
                core::mem::replace(&mut label.schema.properties, properties),
                core::mem::replace(&mut label.schema.mode, mode),
            ),
            _ => {
                paid.grow(label.schema.properties_bytes())?;
                (label.schema.properties.clone(), label.schema.mode)
            }
        };
        label.schema.set_candidate(LabelCandidate {
            properties: declared,
            mode: declared_mode,
            implies,
            operation,
        });
        certified = Some((label.schema.name.clone(), operation));
    }
    if label.checked_at_commit {
        // Every stored node is checked against the definition at the commit,
        // with writers under the old one held out.
        store.save_label_txn(txn, &label.schema)?;
    } else {
        // A candidate is proved in the background; writers under the revision
        // before are drained or refused at this commit, so the proof reads
        // every node they wrote. Facts that refuse no stored node leave
        // nothing to prove, but the commit still holds them to the types
        // implying the label and the labels it implies.
        store.publish_candidate_txn(txn, &label.schema)?;
    }
    Ok(certified)
}

/// Each published object's operation (the certification that proves its
/// label, or a validating constraint's holder) and the revision of the label
/// it is published at.
fn assign_operations_and_revisions(
    objects: &mut [PublishedObject],
    revision_of: &[Option<String>],
    certifications: &[(String, GenerationId)],
    staged: &BTreeMap<String, StagedLabel>,
) {
    for (object, holder) in objects.iter_mut().zip(revision_of) {
        let certified_by = match object.object {
            CatalogObject::Label if object.disposition != Disposition::Retained => {
                Some(object.name.as_str())
            }
            CatalogObject::Constraint
                if object.disposition == Disposition::Created
                    && object.operation.is_none()
                    && object.state == Some(ConstraintState::Validating) =>
            {
                holder.as_deref()
            }
            _ => None,
        };
        if let Some((_, operation)) =
            certified_by.and_then(|l| certifications.iter().find(|(c, _)| c == l))
        {
            object.operation = Some(*operation);
        }
    }
    for (object, label) in objects.iter_mut().zip(revision_of) {
        if let Some(staged) = label.as_ref().and_then(|name| staged.get(name)) {
            object.revision = staged.schema.schema_revision;
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
