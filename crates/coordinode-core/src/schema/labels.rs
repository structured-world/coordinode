//! Label kinds: which label of a node is its type, and what a type label may
//! declare about the labels it implies.
//!
//! A node carries exactly one type label as its primary label, whatever the
//! order its labels are written in. The labels that type implies (transitively)
//! go with it, and any other label must be auxiliary. A record stores the
//! primary label first, then the node's own auxiliary labels; the implied ones
//! belong to the type and are derived from its compiled [`ImpliedLabels`], so
//! a change of what a type implies rewrites no record. [`Membership`] is the
//! node's complete label set.
//!
//! Labels here are the catalog identities a record stores ([`LabelId`]); the
//! caller binds names to them once per catalog view.

use alloc::borrow::Cow;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use smallvec::SmallVec;

use crate::budget::{BudgetStop, MemoryCharge, table_bytes, table_growth};
use crate::schema::definition::{LabelKind, LabelSchema, PropertyDef};
use crate::schema::label_id::LabelId;

mod cycle;
mod declaration;
mod graph;
mod moved;

pub use cycle::implication_cycle;
pub use declaration::check_label_declaration;
pub use moved::{MovedLabels, Stands, labels_moved};

/// What the catalog says about one label, as label resolution needs it. A
/// label without a definition is a FLEXIBLE type label implying nothing.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LabelFacts {
    /// Type or auxiliary.
    pub kind: LabelKind,
    /// The labels it names in `IMPLIES`.
    pub implies: SmallVec<[LabelId; 2]>,
}

/// Why a node's labels cannot stand together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LabelKindError {
    /// No label of the node is a type label: auxiliary labels only, or none.
    NoTypeLabel {
        /// The node's labels, as written.
        labels: Vec<LabelId>,
    },
    /// Two type labels, neither implying the other.
    TwoTypeLabels {
        /// One of them.
        first: LabelId,
        /// The other.
        second: LabelId,
    },
    /// Type labels imply one another in a cycle, so none is primary.
    ImplicationCycle {
        /// The labels on the cycle.
        labels: Vec<LabelId>,
    },
}

impl LabelKindError {
    /// The error as a person reads it, each label by the name `name_of`
    /// gives it.
    pub fn describe(&self, name_of: impl Fn(LabelId) -> String) -> String {
        let list = |labels: &[LabelId]| {
            labels
                .iter()
                .map(|l| alloc::format!(":{}", name_of(*l)))
                .collect::<Vec<_>>()
                .join(", ")
        };
        match self {
            Self::NoTypeLabel { labels } if labels.is_empty() => {
                String::from("node has no type label: it has no label")
            }
            Self::NoTypeLabel { labels } => {
                alloc::format!("node has no type label: {} are all auxiliary", list(labels))
            }
            Self::TwoTypeLabels { first, second } => alloc::format!(
                "node has two type labels :{} and :{}, neither implying the other",
                name_of(*first),
                name_of(*second)
            ),
            Self::ImplicationCycle { labels } => {
                alloc::format!("labels {} imply one another in a cycle", list(labels))
            }
        }
    }
}

/// A node's labels as the engine stores them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeLabels<'a> {
    /// The primary label first, then the node's auxiliary labels in id
    /// order, each once; the labels the type implies are not among them.
    /// Borrowed when the labels as written are already the stored ones.
    pub labels: Cow<'a, [LabelId]>,
}

impl NodeLabels<'_> {
    /// The node's primary label.
    pub fn primary(&self) -> LabelId {
        // `resolve_node_labels` returns a value only with a primary label.
        self.labels[0]
    }

    /// The same labels, owned.
    pub fn into_owned(self) -> NodeLabels<'static> {
        NodeLabels {
            labels: Cow::Owned(self.labels.into_owned()),
        }
    }
}

/// Resolve `labels`, written in any order, into the labels a node stores:
/// its single type label first, then its auxiliary labels. A written label
/// the type implies is the type's, not stored. `facts` answers for each
/// label the node carries or its type implies; `work` is told what following
/// the implications takes, and may stop it.
///
/// # Errors
///
/// The outer error is `facts`' or `work`'s own. The inner one says why the
/// labels cannot type a node.
pub fn resolve_node_labels<'a, E>(
    labels: &'a [LabelId],
    mut facts: impl FnMut(LabelId) -> Result<LabelFacts, E>,
    mut work: impl FnMut(u64) -> Result<(), E>,
) -> Result<Result<NodeLabels<'a>, LabelKindError>, E> {
    // One type label, the common case, is stored as is.
    if let [only] = labels
        && facts(*only)?.kind == LabelKind::Type
    {
        return Ok(Ok(NodeLabels {
            labels: Cow::Borrowed(labels),
        }));
    }

    let mut written: SmallVec<[(LabelId, LabelFacts); 4]> = SmallVec::new();
    for &label in labels {
        if written.iter().any(|(l, _)| *l == label) {
            continue;
        }
        written.push((label, facts(label)?));
    }

    // Each written type label with the labels it implies, transitively.
    let mut types: SmallVec<[(LabelId, Vec<LabelId>); 4]> = SmallVec::new();
    for (label, label_facts) in &written {
        if label_facts.kind == LabelKind::Type {
            let closure = match implied_closure(*label, label_facts, &mut facts, &mut work)? {
                Ok(closure) => closure,
                Err(cycle) => return Ok(Err(cycle)),
            };
            types.push((*label, closure));
        }
    }
    if types.is_empty() {
        return Ok(Err(LabelKindError::NoTypeLabel {
            labels: labels.to_vec(),
        }));
    }

    // The primary label is the type no other written type implies.
    let mut primary: Option<usize> = None;
    for (at, (label, _)) in types.iter().enumerate() {
        let implied = types
            .iter()
            .any(|(other, closure)| other != label && closure.contains(label));
        if implied {
            continue;
        }
        if let Some(first) = primary {
            return Ok(Err(LabelKindError::TwoTypeLabels {
                first: types[first].0,
                second: *label,
            }));
        }
        primary = Some(at);
    }
    let Some(primary) = primary else {
        // Every written type implies another: they form a cycle.
        return Ok(Err(LabelKindError::ImplicationCycle {
            labels: types.iter().map(|(l, _)| *l).collect(),
        }));
    };
    let primary = types[primary].0;

    // Every other written type is implied by the primary one: with a single
    // type no other implies, each is reached from it. Those belong to the
    // type, not to the node, and are not stored; the auxiliary labels are
    // the node's own.
    let mut auxiliary: SmallVec<[LabelId; 4]> = written
        .iter()
        .filter(|(label, label_facts)| {
            *label != primary && label_facts.kind == LabelKind::Auxiliary
        })
        .map(|(label, _)| *label)
        .collect();
    auxiliary.sort_unstable();
    let canonical =
        labels.len() == auxiliary.len() + 1 && labels[0] == primary && labels[1..] == auxiliary[..];
    if canonical {
        return Ok(Ok(NodeLabels {
            labels: Cow::Borrowed(labels),
        }));
    }
    let mut stored = Vec::with_capacity(auxiliary.len() + 1);
    stored.push(primary);
    stored.extend_from_slice(&auxiliary);
    Ok(Ok(NodeLabels {
        labels: Cow::Owned(stored),
    }))
}

/// The labels type label `label` implies, transitively, without itself, in
/// id order: what every node of the type carries besides its stored labels.
/// `facts` answers for `label` and each label it reaches; `work` is told what
/// following the implications between them takes, and may stop it.
///
/// # Errors
///
/// The outer error is `facts`' or `work`'s own; the inner one names an
/// implication cycle.
pub fn compile_implied<E>(
    label: LabelId,
    mut facts: impl FnMut(LabelId) -> Result<LabelFacts, E>,
    mut work: impl FnMut(u64) -> Result<(), E>,
) -> Result<Result<ImpliedLabels, LabelKindError>, E> {
    let own = facts(label)?;
    if own.implies.is_empty() {
        return Ok(Ok(ImpliedLabels::default()));
    }
    Ok(
        implied_closure(label, &own, &mut facts, &mut work)?.map(|mut closure| {
            closure.sort_unstable();
            ImpliedLabels(closure.into_boxed_slice())
        }),
    )
}

/// The labels a type implies, transitively, in id order: compiled once from
/// a catalog view and shared by every node of the type read under it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ImpliedLabels(Box<[LabelId]>);

impl ImpliedLabels {
    /// The labels, in id order.
    pub fn as_slice(&self) -> &[LabelId] {
        &self.0
    }

    /// Whether `label` is among them.
    pub fn contains(&self, label: LabelId) -> bool {
        self.0.binary_search(&label).is_ok()
    }

    /// What their list holds.
    pub fn held_bytes(&self) -> u64 {
        size_of_val(self.as_slice()) as u64
    }
}

/// The compiled [`ImpliedLabels`] of each type met under one catalog view,
/// compiled once per type and shared by every node of it read under that
/// view: a membership test after the first costs no catalog read and no
/// walk of the implication graph.
#[derive(Debug, Clone, Default)]
pub struct ImpliedCache {
    compiled: rustc_hash::FxHashMap<LabelId, ImpliedLabels>,
}

impl ImpliedCache {
    /// Compile what `primary` implies under `facts`, unless it was, telling
    /// `work` what it takes. A walk that is stopped leaves nothing compiled.
    ///
    /// # Errors
    ///
    /// The outer error is `facts`' or `work`'s own; the inner one names an
    /// implication cycle.
    pub fn compile<E>(
        &mut self,
        primary: LabelId,
        facts: impl FnMut(LabelId) -> Result<LabelFacts, E>,
        work: impl FnMut(u64) -> Result<(), E>,
    ) -> Result<Result<(), LabelKindError>, E> {
        if self.compiled.contains_key(&primary) {
            return Ok(Ok(()));
        }
        Ok(compile_implied(primary, facts, work)?.map(|implied| {
            self.compiled.insert(primary, implied);
        }))
    }

    /// Keep `implied` as what `primary` implies, not compiled yet. `paid`
    /// pays for [`ImpliedLabels::held_bytes`] of it already, and for its place
    /// before it is made.
    ///
    /// # Errors
    ///
    /// The budget's refusal, with nothing kept and nothing paid for it.
    pub fn keep(
        &mut self,
        primary: LabelId,
        implied: ImpliedLabels,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        let outgrown = match pay_for_place(&self.compiled, 0, paid) {
            Ok(outgrown) => outgrown,
            Err(refused) => {
                let held = implied.held_bytes();
                drop(implied);
                paid.shrink(held);
                return Err(refused);
            }
        };
        self.compiled.insert(primary, implied);
        paid.shrink(outgrown);
        Ok(())
    }

    /// What `primary` implies, when compiled.
    pub fn implied(&self, primary: LabelId) -> Option<&ImpliedLabels> {
        self.compiled.get(&primary)
    }

    /// The membership of a node storing `stored`, when its type was
    /// compiled; a record without labels has the empty membership.
    pub fn membership<'a>(&'a self, stored: &'a [LabelId]) -> Option<Membership<'a>> {
        match stored.first() {
            None => Some(Membership::stored_only(stored)),
            Some(primary) => self
                .compiled
                .get(primary)
                .map(|implied| Membership::new(stored, implied)),
        }
    }

    /// Forget every compiled type: the catalog view they were compiled
    /// under no longer holds. Returns what they held, the table staying as it
    /// is.
    pub fn clear(&mut self) -> u64 {
        let held = self.compiled.values().map(ImpliedLabels::held_bytes).sum();
        self.compiled.clear();
        held
    }
}

/// Make `paid` pay for one more entry of `known`, holding `held` bytes beside
/// the table. Returns what the table it outgrows was paid for with, to give
/// back once the entry is in.
fn pay_for_place<K, V>(
    known: &rustc_hash::FxHashMap<K, V>,
    held: u64,
    paid: &mut MemoryCharge<'_>,
) -> Result<u64, BudgetStop> {
    let room = known.capacity();
    let table = table_growth::<(K, V)>(known.len(), room);
    paid.grow(table + held)?;
    Ok(if table > 0 {
        table_bytes::<(K, V)>(room)
    } else {
        0
    })
}

/// The labels one reader met under one catalog view: each name bound to its
/// identity (or to none), each identity named, and what each type implies,
/// all learned once from the catalog and kept for every row read after.
/// Membership tests through it cost no catalog read, and a name is borrowed,
/// never copied, for each row that needs it.
#[derive(Debug, Clone, Default)]
pub struct LabelView {
    ids: rustc_hash::FxHashMap<String, Option<LabelId>>,
    names: rustc_hash::FxHashMap<LabelId, String>,
    /// The relationship types met that the catalog knows.
    relationship_types: rustc_hash::FxHashMap<String, ()>,
    implied: ImpliedCache,
    /// What each type met implies under the candidates published at the
    /// view: what a writer holds a label to while a change of it is proved.
    candidate_implied: ImpliedCache,
}

impl LabelView {
    /// The identity `name` is bound to, when met: `Some(None)` for a name
    /// bound to none.
    pub fn id(&self, name: &str) -> Option<Option<LabelId>> {
        self.ids.get(name).copied()
    }

    /// Learn that `name` is bound to `id` (`None`: to no identity).
    pub fn learn_id(&mut self, name: &str, id: Option<LabelId>) {
        self.ids.insert(name.into(), id);
        if let Some(id) = id {
            self.names.entry(id).or_insert_with(|| name.into());
        }
    }

    /// [`Self::learn_id`], `paid` paying for what the view takes more by it
    /// first.
    ///
    /// # Errors
    ///
    /// The budget's refusal: what was not paid for is not kept.
    pub fn learn_id_paid(
        &mut self,
        name: &str,
        id: Option<LabelId>,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        if let Some(bound) = self.ids.get_mut(name) {
            *bound = id;
        } else {
            let outgrown = pay_for_place(&self.ids, name.len() as u64, paid)?;
            self.ids.insert(name.into(), id);
            paid.shrink(outgrown);
        }
        match id {
            Some(id) if !self.names.contains_key(&id) => {
                let outgrown = pay_for_place(&self.names, name.len() as u64, paid)?;
                self.names.insert(id, name.into());
                paid.shrink(outgrown);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Whether relationship type `name` was met as one the catalog knows.
    pub fn knows_relationship_type(&self, name: &str) -> bool {
        self.relationship_types.contains_key(name)
    }

    /// Learn that the catalog knows relationship type `name`, not met yet: it
    /// keeps knowing it, whatever becomes of the writes that made it known.
    /// `paid` pays for its place first.
    ///
    /// # Errors
    ///
    /// The budget's refusal, with nothing learned.
    pub fn learn_relationship_type(
        &mut self,
        name: &str,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        let outgrown = pay_for_place(&self.relationship_types, name.len() as u64, paid)?;
        self.relationship_types.insert(name.into(), ());
        paid.shrink(outgrown);
        Ok(())
    }

    /// The name `id` was allocated for, when met.
    pub fn name(&self, id: LabelId) -> Option<&str> {
        self.names.get(&id).map(String::as_str)
    }

    /// Learn the name `id` was allocated for.
    pub fn learn_name(&mut self, id: LabelId, name: String) {
        self.names.insert(id, name);
    }

    /// [`Self::learn_name`] of an identity not named yet: `paid` pays for the
    /// name already, as it was made, and here for its place.
    ///
    /// # Errors
    ///
    /// The budget's refusal, with nothing learned and the name given back.
    pub fn learn_name_paid(
        &mut self,
        id: LabelId,
        name: String,
        paid: &mut MemoryCharge<'_>,
    ) -> Result<(), BudgetStop> {
        match pay_for_place(&self.names, 0, paid) {
            Ok(outgrown) => {
                self.names.insert(id, name);
                paid.shrink(outgrown);
                Ok(())
            }
            Err(stop) => {
                let held = name.capacity() as u64;
                drop(name);
                paid.shrink(held);
                Err(stop)
            }
        }
    }

    /// What each type met implies.
    pub fn implied(&self) -> &ImpliedCache {
        &self.implied
    }

    /// The label at place `at` of what `primary` implies, for a walk that
    /// learns of each while it reads the next; `None` past the last, and for a
    /// type not compiled.
    pub fn implied_at(&self, primary: LabelId, at: usize) -> Option<LabelId> {
        let implied = self.implied.implied(primary)?;
        implied.as_slice().get(at).copied()
    }

    /// Whether every label a node storing `stored` carries is known by name,
    /// what its type implies being compiled.
    pub fn names_carried(&self, stored: &[LabelId]) -> bool {
        self.implied
            .membership(stored)
            .is_some_and(|carried| carried.iter().all(|label| self.names.contains_key(&label)))
    }

    /// [`Self::implied`], to compile a type into.
    pub fn implied_mut(&mut self) -> &mut ImpliedCache {
        &mut self.implied
    }

    /// What each type met implies under the candidates published at the
    /// view.
    pub fn candidate_implied(&self) -> &ImpliedCache {
        &self.candidate_implied
    }

    /// [`Self::candidate_implied`], to compile a type into.
    pub fn candidate_implied_mut(&mut self) -> &mut ImpliedCache {
        &mut self.candidate_implied
    }

    /// Forget what the view said about `name` and every compiled type: the
    /// reader changed that label's binding or definition. The names of
    /// identities stay, since an identity keeps its name. Returns what was
    /// forgotten held, the tables staying as they are.
    pub fn forget(&mut self, name: &str) -> u64 {
        let bound = self
            .ids
            .remove_entry(name)
            .map_or(0, |(name, _)| name.len() as u64);
        bound + self.implied.clear() + self.candidate_implied.clear()
    }
}

/// The labels a node carries: the ones its record stores (its type first,
/// then its own auxiliary labels in id order) and the ones its type implies,
/// borrowed from both without building a list.
#[derive(Debug, Clone, Copy)]
pub struct Membership<'a> {
    stored: &'a [LabelId],
    implied: &'a [LabelId],
}

impl<'a> Membership<'a> {
    /// The membership of a node storing `stored` whose type implies
    /// `implied`.
    pub fn new(stored: &'a [LabelId], implied: &'a ImpliedLabels) -> Self {
        Self {
            stored,
            implied: implied.as_slice(),
        }
    }

    /// The membership of a node whose type implies nothing.
    pub fn stored_only(stored: &'a [LabelId]) -> Self {
        Self {
            stored,
            implied: &[],
        }
    }

    /// The node's type label; `None` for a record without labels.
    pub fn primary(&self) -> Option<LabelId> {
        self.stored.first().copied()
    }

    /// Whether the node carries `label`.
    pub fn contains(&self, label: LabelId) -> bool {
        self.stored.contains(&label) || self.implied.binary_search(&label).is_ok()
    }

    /// Every label the node carries, each once: its type first, then the
    /// implied and auxiliary ones merged in id order.
    pub fn iter(&self) -> impl Iterator<Item = LabelId> + use<'a> {
        let (primary, auxiliary) = self
            .stored
            .split_first()
            .map_or((None, &[][..]), |(p, a)| (Some(*p), a));
        primary.into_iter().chain(MergedLabels {
            left: self.implied,
            right: auxiliary,
        })
    }

    /// How many labels the node carries.
    pub fn len(&self) -> usize {
        self.iter().count()
    }

    /// Whether the node carries no label.
    pub fn is_empty(&self) -> bool {
        self.stored.is_empty()
    }
}

/// Two id-ordered label lists merged in id order, a label in both yielded
/// once.
struct MergedLabels<'a> {
    left: &'a [LabelId],
    right: &'a [LabelId],
}

impl Iterator for MergedLabels<'_> {
    type Item = LabelId;

    fn next(&mut self) -> Option<LabelId> {
        match (self.left.split_first(), self.right.split_first()) {
            (Some((&l, left)), Some((&r, right))) => match l.cmp(&r) {
                core::cmp::Ordering::Less => {
                    self.left = left;
                    Some(l)
                }
                core::cmp::Ordering::Greater => {
                    self.right = right;
                    Some(r)
                }
                core::cmp::Ordering::Equal => {
                    self.left = left;
                    self.right = right;
                    Some(l)
                }
            },
            (Some((&l, left)), None) => {
                self.left = left;
                Some(l)
            }
            (None, Some((&r, right))) => {
                self.right = right;
                Some(r)
            }
            (None, None) => None,
        }
    }
}

/// How many labels a walk of the implication graph compares for one unit of
/// work.
const COMPARED_PER_UNIT: u64 = 8;

/// The labels `label` implies, transitively, without itself. `work` is told
/// of every implication followed, one to a label met before included, which
/// `facts` is not asked for.
fn implied_closure<E>(
    label: LabelId,
    label_facts: &LabelFacts,
    facts: &mut impl FnMut(LabelId) -> Result<LabelFacts, E>,
    work: &mut impl FnMut(u64) -> Result<(), E>,
) -> Result<Result<Vec<LabelId>, LabelKindError>, E> {
    let mut closure: Vec<LabelId> = Vec::new();
    let mut pending: SmallVec<[LabelId; 8]> = label_facts.implies.iter().copied().collect();
    while let Some(next) = pending.pop() {
        work(1 + closure.len() as u64 / COMPARED_PER_UNIT)?;
        if next == label {
            let mut labels = closure;
            labels.push(label);
            return Ok(Err(LabelKindError::ImplicationCycle { labels }));
        }
        if closure.contains(&next) {
            continue;
        }
        pending.extend(facts(next)?.implies);
        closure.push(next);
    }
    Ok(Ok(closure))
}

/// Why a label declaration cannot be accepted.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LabelDeclarationError {
    /// An auxiliary label declares something only a type label may.
    #[error("auxiliary label :{label} cannot declare {what}")]
    AuxiliaryDeclares {
        /// The label.
        label: String,
        /// What it declares: properties, TEMPORAL, a table key or IMPLIES.
        what: &'static str,
    },
    /// A type label names an auxiliary label in `IMPLIES`.
    #[error(":{label} cannot imply :{implied}, an auxiliary label")]
    ImpliesAuxiliary {
        /// The implying label.
        label: String,
        /// The auxiliary label it names.
        implied: String,
    },
    /// `IMPLIES` leads back to the label itself.
    #[error(":{label} implies itself through {path:?}")]
    ImpliesItself {
        /// The label.
        label: String,
        /// The labels on the way back to it.
        path: Vec<String>,
    },
    /// An implied label declares a property the implying label does not
    /// declare with the same type.
    #[error(
        ":{label} implies :{implied}, whose property `{property}` ({declared}) \
         :{label} does not declare with that type"
    )]
    ImpliedPropertyMissing {
        /// The implying label.
        label: String,
        /// The implied label declaring the property.
        implied: String,
        /// The property.
        property: String,
        /// Its type as the implied label declares it.
        declared: String,
    },
}

/// Why `child` cannot directly imply `parent` under some pair of their
/// interpretations that can be in force together, or `None` when it can under
/// every one. Two candidates of one operation are put in force together, so
/// neither is ever beside the other's definition in force; candidates of
/// different operations are independent, and each may come into force first.
/// An interpretation of `child` that does not imply `parent` asks nothing.
pub fn direct_implication_conflict(
    child: &LabelSchema,
    parent: &LabelSchema,
) -> Option<LabelDeclarationError> {
    let child_now = LabelReading::in_force(child);
    let parent_now = LabelReading::in_force(parent);
    let child_next = LabelReading::candidate(child);
    let parent_next = LabelReading::candidate(parent);
    let together = match (child.candidate(), parent.candidate()) {
        (Some(child), Some(parent)) => child.operation == parent.operation,
        _ => false,
    };
    child_now
        .misfit(parent_now)
        .or_else(|| child_next?.misfit(parent_next?))
        .or_else(|| match together {
            true => None,
            false => misfit_apart(child, parent),
        })
        .map(|misfit| misfit.refusing(&child.name, &parent.name))
}

/// Whether the candidates of `child` and `parent`, published by one
/// operation, must come into force together: either one alone would leave
/// `child` implying a `parent` it does not fit.
pub fn candidates_come_together(child: &LabelSchema, parent: &LabelSchema) -> bool {
    misfit_apart(child, parent).is_some()
}

/// What `child` and `parent` disagree over with the candidate of only one of
/// the two in force.
fn misfit_apart<'l>(child: &'l LabelSchema, parent: &'l LabelSchema) -> Option<Misfit<'l>> {
    let child_now = LabelReading::in_force(child);
    let parent_now = LabelReading::in_force(parent);
    LabelReading::candidate(child)
        .and_then(|next| next.misfit(parent_now))
        .or_else(|| child_now.misfit(LabelReading::candidate(parent)?))
}

/// A label under one interpretation of its definition, as far as what a type
/// implies depends on it. Borrowed: a pair of labels is compared without
/// copying either definition.
#[derive(Debug, Clone, Copy)]
pub struct LabelReading<'l> {
    label: &'l LabelSchema,
    properties: &'l BTreeMap<String, PropertyDef>,
    implies: &'l [String],
}

impl<'l> LabelReading<'l> {
    /// `label` as it is in force.
    pub fn in_force(label: &'l LabelSchema) -> Self {
        Self::declaring(label, &label.properties)
    }

    /// `label` as it is in force, but declaring `properties`.
    pub fn declaring(
        label: &'l LabelSchema,
        properties: &'l BTreeMap<String, PropertyDef>,
    ) -> Self {
        Self {
            label,
            properties,
            implies: label.implies(),
        }
    }

    /// `label` as its candidate would have it, `None` without one. A
    /// candidate leaves the name and the kind as they are.
    pub fn candidate(label: &'l LabelSchema) -> Option<Self> {
        let candidate = label.candidate()?;
        Some(Self {
            label,
            properties: &candidate.properties,
            implies: candidate.implies.as_deref().unwrap_or(label.implies()),
        })
    }

    /// Whether this label, if it implies `parent`, can: a label that does not
    /// imply `parent` agrees with whatever it declares.
    pub fn agrees_with(self, parent: LabelReading<'_>) -> bool {
        self.misfit(parent).is_none()
    }

    /// Why this label cannot imply `parent`; `None` when it can or does not.
    fn misfit<'p>(self, parent: LabelReading<'p>) -> Option<Misfit<'p>> {
        if self.implies.binary_search(&parent.label.name).is_err() {
            None
        } else if parent.label.is_auxiliary() {
            Some(Misfit::Auxiliary)
        } else {
            undeclared_property(self.properties, parent.properties).map(Misfit::Property)
        }
    }
}

/// Why a label cannot imply another.
#[derive(Debug, Clone, Copy)]
enum Misfit<'p> {
    /// The other is an auxiliary label.
    Auxiliary,
    /// The other declares this property, and the implying label does not with
    /// the same type.
    Property(&'p PropertyDef),
}

impl Misfit<'_> {
    /// The refusal of `label` implying `implied` for this.
    fn refusing(self, label: &str, implied: &str) -> LabelDeclarationError {
        let (label, implied) = (label.into(), implied.into());
        match self {
            Self::Auxiliary => LabelDeclarationError::ImpliesAuxiliary { label, implied },
            Self::Property(property) => LabelDeclarationError::ImpliedPropertyMissing {
                label,
                implied,
                property: property.name.clone(),
                declared: property.property_type.to_string(),
            },
        }
    }
}

/// The first property among `implied` that `implying` does not declare with
/// the same type; `None` when every one is there.
fn undeclared_property<'p>(
    implying: &BTreeMap<String, PropertyDef>,
    implied: &'p BTreeMap<String, PropertyDef>,
) -> Option<&'p PropertyDef> {
    implied.values().find(|property| {
        implying
            .get(&property.name)
            .is_none_or(|p| p.property_type != property.property_type)
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
