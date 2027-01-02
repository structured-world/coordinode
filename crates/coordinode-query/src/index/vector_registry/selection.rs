//! Which interpretation of its label a vector index answers a reader with.
//!
//! While a change of what a type implies is certified, an index keeps the
//! members of both interpretations in one graph and records the ones only
//! one of them carries. A reader is answered with its own: the other's
//! members still lead the traversal on to its own, but are never results.
//! A reader whose interpretation the index does not hold is answered from
//! the store instead.

use std::sync::atomic::Ordering;

use coordinode_core::graph::node::NodeId;
use coordinode_modality::GenerationId;
use coordinode_search::tantivy::Scope;
use coordinode_vector::health::HealthSignal;
use coordinode_vector::hnsw::{AdmissionError, SearchResult, VectorDomainError};
use rustc_hash::FxHashMap;

use super::{Layout, VectorIndexKey, VectorIndexRegistry};
use crate::index::membership::LabelCarriers;
use crate::index::selection::{Answer, BothCarriers, Held, answer, prepared};

/// The interpretations an index holds of its label and the members only one
/// of them carries.
#[derive(Debug, Default)]
pub(super) struct Selection {
    held: Held,
    /// Which change of the record this is (see
    /// [`VectorIndexRegistry::held_at`]).
    revision: u64,
    /// Members only the candidate carries ([`Scope::Gained`]) or only the
    /// base ([`Scope::Retired`]); every other member is carried by both.
    moved: FxHashMap<u64, Scope>,
    /// The certification proving the candidate; `None` with no candidate, or
    /// for one no certification proves.
    certified: Option<CertifiedChange>,
    /// The dimension of the first stored vector only the candidate brings,
    /// once the index is prepared for it; `None` when there is none.
    gained: Option<usize>,
}

/// The change of its label's carriers an index follows, as the certification
/// proving it sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CertifiedChange {
    /// The certification: a later one of the same carriers is another change.
    pub operation: GenerationId,
    /// The first vector of a member only the candidate carries that the
    /// index did not take. Such a change cannot come into force.
    pub refused: Option<AdmissionError>,
}

/// A vector index that refused the change a certification proves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefusedChange {
    /// The label of the index.
    pub label: String,
    /// Its property.
    pub property: String,
    /// The node and what is wrong with its vector.
    pub refused: AdmissionError,
}

/// How far the vector indexes are with the change a certification proves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Following {
    /// Each answers readers of the facts in force and of the candidates.
    Prepared,
    /// These, as `(label, property)`, do not yet, and none refused it.
    Unprepared(Vec<(String, String)>),
    /// This one cannot take a node the change would bring it.
    Refused(RefusedChange),
}

impl core::fmt::Display for RefusedChange {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "the vector index on :{}({}) cannot take node {}: {}",
            self.label,
            self.property,
            NodeId::from_raw(self.refused.id).to_element_id(),
            self.refused.error
        )
    }
}

impl Selection {
    /// Whether a search answering with `scope` left out returns `id`.
    fn admits(&self, without: Option<Scope>, id: u64) -> bool {
        without.is_none_or(|scope| self.moved.get(&id) != Some(&scope))
    }
}

/// Whose interpretation of the label a search answers.
#[derive(Debug, Clone, Copy)]
pub enum Reader<'a> {
    /// A reader for whom the label's carriers are these, as its view of the
    /// catalog has them; `None` for a label without an identity.
    Of(Option<&'a LabelCarriers>),
    /// A caller with no view of the catalog, answered with every member.
    Any,
}

impl VectorIndexRegistry {
    fn next_revision(&self) -> u64 {
        self.revisions.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// The changes of what the indexes hold and of which are registered, for
    /// a caller waiting for one to hold an interpretation.
    pub fn held_changes(&self) -> &std::sync::Arc<crate::index::selection::HeldChanges> {
        &self.held_changes
    }

    /// How far the vector indexes are with the change the certification
    /// `operation` proves: `moved` gives, for a label it moves, the carriers
    /// in force and those with every published candidate put in force, and
    /// `None` for any other label, read from one catalog state.
    ///
    /// An index is judged by one state of its record. What it kept for an
    /// earlier certification of the same carriers does not count: nodes may
    /// have been written since that this one has to answer for. An index
    /// without a record is filled by its own build, which reads the catalog
    /// as it then stands.
    ///
    /// # Errors
    ///
    /// What `moved` fails with.
    pub fn following<E>(
        &self,
        operation: GenerationId,
        moved: &mut impl FnMut(&str) -> Result<Option<BothCarriers>, E>,
    ) -> Result<Following, E> {
        let mut unprepared = Vec::new();
        for def in self.all_definitions() {
            let property = def.property();
            // The catalog is read with no record locked.
            let Some((in_force, candidate)) = moved(&def.label)? else {
                continue;
            };
            let selections = self.selections.read().unwrap_or_else(|e| e.into_inner());
            let Some(selection) = selections.get(&(def.label.clone(), property.to_string())) else {
                continue;
            };
            let certified = selection.certified.filter(|c| c.operation == operation);
            if let Some(refused) = certified.and_then(|c| c.refused) {
                return Ok(Following::Refused(RefusedChange {
                    label: def.label.clone(),
                    property: property.to_string(),
                    refused,
                }));
            }
            let prepared = in_force == candidate
                || (certified.is_some() && prepared(&selection.held, &in_force, &candidate));
            if !prepared {
                unprepared.push((def.label.clone(), property.to_string()));
            }
        }
        Ok(if unprepared.is_empty() {
            Following::Prepared
        } else {
            Following::Unprepared(unprepared)
        })
    }

    /// The interpretations the index of `(label, property)` holds; `None`
    /// when nothing filled it under a recorded one.
    pub fn held(&self, label: &str, property: &str) -> Option<Held> {
        self.held_at(label, property).map(|(held, _)| held)
    }

    /// [`Self::held`] with the revision of the record: a later change of
    /// the record carries another.
    pub fn held_at(&self, label: &str, property: &str) -> Option<(Held, u64)> {
        self.selections
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(label.to_string(), property.to_string()))
            .map(|s| (s.held.clone(), s.revision))
    }

    /// Visit every index, as `(label, property)`, with its freshness signal
    /// and the record of what it holds, for its maintainer to claim the
    /// freshness of each; nothing is copied.
    ///
    /// The records are read-locked throughout, before the signals: a build
    /// puts its record down before it starts, so an index found ready here
    /// has the record its graph was filled under.
    pub fn for_each_maintained(
        &self,
        mut visit: impl FnMut(&(String, String), &HealthSignal, Option<&Held>),
    ) {
        let selections = self.selections.read().unwrap_or_else(|e| e.into_inner());
        let health = self.health.read().unwrap_or_else(|e| e.into_inner());
        for (key, signal) in health.iter() {
            visit(key, signal, selections.get(key).map(|s| &s.held));
        }
    }

    /// The revision of the record of what the index of `key` holds.
    pub(super) fn filled_at(&self, key: &VectorIndexKey) -> Option<u64> {
        self.selections
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .map(|s| s.revision)
    }

    /// Record that the index of `(label, property)` was filled with the
    /// members `carriers` carry, and with nothing else.
    pub fn record_built(&self, label: &str, property: &str, carriers: Option<LabelCarriers>) {
        let revision = self.next_revision();
        self.selections
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                (label.to_string(), property.to_string()),
                Selection {
                    held: Held::built(carriers),
                    revision,
                    moved: FxHashMap::default(),
                    certified: None,
                    gained: None,
                },
            );
        // What a change brought is out by now.
        self.let_go_of_dimension(label, property);
        self.held_changes.changed();
    }

    /// Have the index of `(label, property)` keep no dimension of vectors a
    /// change not come into force brought and took away again.
    fn let_go_of_dimension(&self, label: &str, property: &str) {
        if let Some(layout) = self.layout_of(&(label.to_string(), property.to_string())) {
            layout.let_go_of_dimension();
        }
    }

    /// Hold the graphs of the index of `key` to `dimension`, which it has for
    /// good from now on. The members a change not in force brought it leave
    /// when theirs is another: the change is refused by them, and the index
    /// goes on for the facts in force.
    pub(super) fn hold_layout_to(
        &self,
        key: &VectorIndexKey,
        layout: &Layout,
        dimension: usize,
        health: &HealthSignal,
    ) {
        let mut selections = self.selections.write().unwrap_or_else(|e| e.into_inner());
        let Some(selection) = selections.get_mut(key) else {
            layout.hold_to(dimension, &[], health);
            return;
        };
        let gained: Vec<u64> = selection
            .moved
            .iter()
            .filter(|(_, scope)| **scope == Scope::Gained)
            .map(|(id, _)| *id)
            .collect();
        let left = layout.hold_to(dimension, &gained, health);
        // The least, so members of one group name the same.
        let (Some(other), Some(&first)) = (left, gained.iter().min()) else {
            return;
        };
        selection.moved.retain(|_, scope| *scope != Scope::Gained);
        if let Some((_, prepared)) = &mut selection.held.candidate {
            *prepared = false;
        }
        if let Some(certified) = &mut selection.certified {
            certified.refused.get_or_insert(AdmissionError {
                id: first,
                error: VectorDomainError::DimensionMismatch {
                    left: other,
                    right: dimension,
                },
            });
        }
    }

    /// The dimension of the first stored vector the change `operation` proves
    /// alone brings the index of `(label, property)`: `Some(None)` when it
    /// brings none, `None` while the index is not prepared for the change and
    /// nothing says.
    pub(crate) fn gained_dimension(
        &self,
        (label, property): (&str, &str),
        operation: GenerationId,
    ) -> Option<Option<usize>> {
        self.selections
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(label.to_string(), property.to_string()))
            .filter(|s| s.certified.is_some_and(|c| c.operation == operation))
            .filter(|s| matches!(s.held.candidate, Some((_, true))))
            .map(|s| s.gained)
    }

    /// Forget what the index of `(label, property)` was filled with: a new
    /// index under the key holds nothing recorded yet. The caller tells
    /// [`Self::held_changes`] once the new index, or none, is in its place:
    /// a waiter woken before that would look at the old one and sleep again.
    pub(super) fn forget_selection(&self, key: &VectorIndexKey) {
        self.selections
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key);
    }

    /// Begin keeping the members of `candidate` beside those of `base`, the
    /// index's own, in the index of `(label, property)`: only while its
    /// record is still at `revision`. `operation` is the certification
    /// proving the change, `None` when none does. The revision the record now
    /// carries, or `None` when it had moved on.
    pub fn begin_change(
        &self,
        (label, property): (&str, &str),
        revision: u64,
        (base, candidate): BothCarriers,
        operation: Option<GenerationId>,
    ) -> Option<u64> {
        let next = self.next_revision();
        let mut selections = self.selections.write().unwrap_or_else(|e| e.into_inner());
        let selection = selections.get_mut(&(label.to_string(), property.to_string()))?;
        if selection.revision != revision || selection.held.base.as_ref() != Some(&base) {
            return None;
        }
        // The members an earlier candidate alone carried leave first: kept,
        // they would count as carried by both.
        for (&id, &scope) in &selection.moved {
            if scope == Scope::Gained {
                self.remove_member(label, property, id);
            }
        }
        self.let_go_of_dimension(label, property);
        selection.gained = None;
        selection.held = Held {
            base: Some(base),
            candidate: Some((candidate, false)),
        };
        selection.revision = next;
        selection.moved.clear();
        selection.certified = operation.map(|operation| CertifiedChange {
            operation,
            refused: None,
        });
        drop(selections);
        self.held_changes.changed();
        Some(next)
    }

    /// The certified change the index of `(label, property)` follows, while
    /// its record is at `revision`.
    pub fn certified_at(
        &self,
        (label, property): (&str, &str),
        revision: u64,
    ) -> Option<CertifiedChange> {
        self.selections
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(label.to_string(), property.to_string()))
            .filter(|s| s.revision == revision)
            .and_then(|s| s.certified)
    }

    /// Record that the index of `(label, property)` did not take the vector
    /// `refused` of a member only the candidate carries, while its record is
    /// at `revision`: the certification proving the change learns of it, and
    /// the index no longer counts as prepared for the candidate. The first
    /// refusal stands. `false` when no certification proves the change or the
    /// record moved on, and nothing was recorded.
    pub fn refuse_change(
        &self,
        (label, property): (&str, &str),
        revision: u64,
        refused: AdmissionError,
    ) -> bool {
        let mut selections = self.selections.write().unwrap_or_else(|e| e.into_inner());
        let Some(selection) = selections
            .get_mut(&(label.to_string(), property.to_string()))
            .filter(|s| s.revision == revision)
        else {
            return false;
        };
        let Some(certified) = &mut selection.certified else {
            return false;
        };
        if certified.refused.is_some() {
            return true;
        }
        certified.refused = Some(refused);
        if let Some((_, prepared)) = &mut selection.held.candidate {
            *prepared = false;
        }
        drop(selections);
        self.held_changes.changed();
        true
    }

    /// Record which interpretation alone carries member `id` of the index of
    /// `(label, property)`, `None` for both, while its record is at
    /// `revision`. Recorded before the member is inserted and cleared after
    /// it is removed, so a search never takes it for one of both.
    pub fn mark(
        &self,
        (label, property): (&str, &str),
        revision: u64,
        id: u64,
        scope: Option<Scope>,
    ) -> bool {
        let mut selections = self.selections.write().unwrap_or_else(|e| e.into_inner());
        let Some(selection) = selections.get_mut(&(label.to_string(), property.to_string())) else {
            return false;
        };
        if selection.revision != revision {
            return false;
        }
        match scope {
            Some(scope) => selection.moved.insert(id, scope),
            None => selection.moved.remove(&id),
        };
        true
    }

    /// Record the index of `(label, property)` holding every member of the
    /// candidate it keeps, while its record is at `revision`. `gained` is the
    /// dimension of the first stored vector only the candidate brings.
    pub fn finish_change(
        &self,
        (label, property): (&str, &str),
        revision: u64,
        gained: Option<usize>,
    ) -> bool {
        let mut selections = self.selections.write().unwrap_or_else(|e| e.into_inner());
        let Some(selection) = selections.get_mut(&(label.to_string(), property.to_string())) else {
            return false;
        };
        let finished = match &mut selection.held.candidate {
            // One refused meanwhile, by a vector the pass had met, stays so.
            Some((_, prepared))
                if selection.revision == revision
                    && selection.certified.is_none_or(|c| c.refused.is_none()) =>
            {
                *prepared = true;
                selection.gained = gained;
                true
            }
            _ => false,
        };
        drop(selections);
        if finished {
            self.held_changes.changed();
        }
        finished
    }

    /// Bring the index of `(label, property)` back to one interpretation,
    /// `in_force`, once the change it followed ended, while its record is at
    /// `revision`: the members of the `dropped` scope leave the graph and
    /// every other one counts as carried by it. One step under the record's
    /// lock, so no search sees the graph without them and the record still
    /// holding the interpretation they belong to.
    pub fn settle_change(
        &self,
        (label, property): (&str, &str),
        revision: u64,
        dropped: Scope,
        in_force: Option<LabelCarriers>,
    ) -> bool {
        let next = self.next_revision();
        let mut selections = self.selections.write().unwrap_or_else(|e| e.into_inner());
        let Some(selection) = selections.get_mut(&(label.to_string(), property.to_string())) else {
            return false;
        };
        if selection.revision != revision {
            return false;
        }
        for (&id, &scope) in &selection.moved {
            if scope == dropped {
                self.remove_member(label, property, id);
            }
        }
        self.let_go_of_dimension(label, property);
        *selection = Selection {
            held: Held::built(in_force),
            revision: next,
            moved: FxHashMap::default(),
            certified: None,
            gained: None,
        };
        drop(selections);
        self.held_changes.changed();
        true
    }

    /// The members only one interpretation carries in the index of
    /// `(label, property)`, with the scope of each.
    pub fn moved(&self, label: &str, property: &str) -> Vec<(u64, Scope)> {
        self.selections
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(label.to_string(), property.to_string()))
            .map(|s| s.moved.iter().map(|(&id, &scope)| (id, scope)).collect())
            .unwrap_or_default()
    }

    /// Whether the index of `(label, property)` is still being prepared for
    /// `reader`'s interpretation of the label: until it holds it whole, a
    /// read answers to the index's build policy, as during a build.
    pub fn preparing_for(&self, (label, property): (&str, &str), reader: Reader<'_>) -> bool {
        let Reader::Of(carriers) = reader else {
            return false;
        };
        self.selections
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(label.to_string(), property.to_string()))
            .is_some_and(|s| answer(carriers, &s.held) == Answer::Preparing)
    }

    /// Run `search` with the admission `reader` is answered with in the index
    /// of `(label, property)`, its record read-locked throughout, so the
    /// graph and the members it leaves out are of one state. `Ok(None)` when
    /// the index does not hold the reader's interpretation.
    pub(super) fn with_admission<E>(
        &self,
        (label, property): (&str, &str),
        reader: Reader<'_>,
        search: impl FnOnce(Option<&dyn Fn(u64) -> bool>) -> Result<Option<Vec<SearchResult>>, E>,
    ) -> Result<Option<Vec<SearchResult>>, E> {
        let selections = self.selections.read().unwrap_or_else(|e| e.into_inner());
        let Some(selection) = selections.get(&(label.to_string(), property.to_string())) else {
            return search(None);
        };
        let without = match reader {
            Reader::Any => {
                return search(None);
            }
            Reader::Of(carriers) => match answer(carriers, &selection.held) {
                Answer::Whole => return search(None),
                Answer::Without(scope) => scope,
                // Still being prepared for the reader's interpretation:
                // the members only the facts it left carry are kept out,
                // and the ones it gains not inserted yet are what a reader
                // admitted under the index's build policy misses, as during
                // a build.
                Answer::Preparing => {
                    self.held_changes.ask_again();
                    Scope::Retired
                }
                Answer::Unable => {
                    self.held_changes.ask_again();
                    return Ok(None);
                }
            },
        };
        let admits = |id: u64| selection.admits(Some(without), id);
        search(Some(&admits))
    }
}
