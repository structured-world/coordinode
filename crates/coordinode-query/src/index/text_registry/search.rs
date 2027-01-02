//! Text searches over one state of the store: the indexes they may use are
//! taken together, and each search runs on what was taken.

use core::borrow::Borrow;
use core::ops::Range;
use std::sync::Arc;

use coordinode_core::budget::{BatchedWork, BudgetStop, QueryBudget};
use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{NodeId, decode_temporal_node_key};
use coordinode_modality::{LocalNodeStore, NodeStore as _};
use coordinode_search::tantivy::multi_lang::{TextIndexView, TextRequest};
use coordinode_search::tantivy::pending::{Matches, PendingDocuments, ReadDocuments};
use coordinode_search::tantivy::{HighlightedResult, Scope, TextSearchError};
use coordinode_storage::engine::transaction::Transaction;

use super::read_memory::ReadMemory;
use super::{
    FindError, NodeGrouper, NodeRows, StateText, TextHandle, TextIndexRegistry, TextSource,
    Versions,
};
use crate::index::coverage::{IndexDelta, ViewWatch};
use crate::index::membership::LabelCarriers;
use crate::index::selection::{Answer, answer};

/// One text index a reader takes into its [`TextView`].
#[derive(Debug, Clone, Copy)]
pub struct TextTarget<'a> {
    /// The indexed label.
    pub label: &'a str,
    /// The indexed property.
    pub property: &'a str,
    /// The label's carriers as the reader sees the catalog: the index
    /// answers with that interpretation, leaving another's documents out, or
    /// every node is read in place of this index when it does not hold it
    /// (see [`answer`]).
    pub carriers: Option<&'a LabelCarriers>,
}

/// Several text indexes with the documents read in place of theirs, all from
/// one state of the store: any number of searches run on it, whatever is
/// committed meanwhile. Nothing is searched, and no index is held against
/// its worker, by keeping one.
///
/// The reading transaction's own later writes change it through
/// [`Self::read_own`] alone, which reads the nodes it wrote and nothing of
/// what others committed.
#[derive(Debug)]
pub struct TextView {
    /// In the order of label and property.
    indexes: Vec<Taken>,
    /// The valid-time instants it can be searched at, ascending.
    instants: Vec<i64>,
    /// The nodes whose documents were read from the store, sorted.
    superseded: Arc<[u64]>,
    /// The nodes the transaction wrote itself, sorted, as
    /// [`Self::read_own`] last read them.
    own: Arc<[u64]>,
    /// Pays for the node ids and the texts. The documents made of the texts
    /// hold charges of their own. Settled whenever nothing is being read.
    memory: ReadMemory,
}

/// One index of a view, or why it does not answer.
#[derive(Debug)]
struct Taken {
    label: String,
    property: String,
    index: Result<TakenIndex, FindError>,
}

#[derive(Debug)]
struct TakenIndex {
    view: TextIndexView,
    /// The scope of documents the reader's interpretation does not hold.
    exclude: Option<Scope>,
    carriers: Option<LabelCarriers>,
    /// Every node was read in place of this index, which answers for none.
    every: bool,
    /// Read when the view was taken.
    read: ReadTexts,
    /// Of the nodes the transaction wrote.
    own: ReadTexts,
}

/// One index while its view is being taken.
struct Part<'a> {
    target: &'a TextTarget<'a>,
    view: TextIndexView,
    exclude: Option<Scope>,
    every: bool,
    read: ReadTexts,
}

/// Where the documents read in place of an index's own come from: the
/// reading transaction, its shard and the valid-time instants, ascending, a
/// temporal node matches by its states at.
type ReadAt<'r, 't> = (&'r Transaction<'t>, u16, &'r [i64]);

/// The text one node has at the instants of a view at the places `at`.
#[derive(Debug)]
struct ReadText {
    id: NodeId,
    text: String,
    /// The language the node names for it at those instants.
    language: Option<String>,
    at: Range<usize>,
}

impl ReadText {
    /// Bytes it owns besides its place.
    fn owned(&self) -> u64 {
        (self.text.len() + self.language.as_ref().map_or(0, String::len)) as u64
    }
}

/// The texts read for one index, until the documents of every instant are
/// made of them.
#[derive(Debug, Default)]
struct ReadTexts {
    /// Grown by [`ReadMemory::room_for`], so its room is charged whether it
    /// is in use or not.
    texts: Vec<ReadText>,
    /// Bytes of the texts in it and of their languages' names, charged apart
    /// from its room.
    text_bytes: u64,
    /// One for each instant once the first is asked for.
    documents: Vec<Option<ReadDocuments>>,
}

/// Bytes a list of `nodes` node ids shared by a view's searches is charged.
fn shared_ids(nodes: usize) -> u64 {
    (nodes * size_of::<u64>()) as u64
}

impl ReadTexts {
    fn push(
        &mut self,
        id: NodeId,
        StateText { text, language }: StateText<'_>,
        at: Range<usize>,
        memory: &mut ReadMemory,
    ) -> Result<(), BudgetStop> {
        let bytes = (text.len() + language.map_or(0, str::len)) as u64;
        memory.room_for_owning(&mut self.texts, bytes)?;
        self.text_bytes += bytes;
        self.texts.push(ReadText {
            id,
            text: text.to_owned(),
            language: language.map(str::to_owned),
            at,
        });
        Ok(())
    }

    /// Keep the text `source` takes from node `id`, stored as `rows`, at each
    /// of `instants`: once for neighbouring instants it is the same at, in the
    /// same language.
    fn keep(
        &mut self,
        source: &TextSource<'_>,
        (id, rows, instants): (NodeId, &NodeRows, &[i64]),
        memory: &mut ReadMemory,
    ) -> Result<(), BudgetStop> {
        let mut from = 0;
        while from < instants.len() {
            let text = source.text_at(rows, instants[from]);
            let until = match rows {
                NodeRows::Plain(_) => instants.len(),
                NodeRows::Timeline(_) => instants[from + 1..]
                    .iter()
                    .position(|at| source.text_at(rows, *at) != text)
                    .map_or(instants.len(), |more| from + 1 + more),
            };
            if let Some(text) = text {
                self.push(id, text, from..until, memory)?;
            }
            from = until;
        }
        Ok(())
    }

    /// Drop the texts of `nodes`, sorted. Their places stay, charged, for the
    /// texts read next.
    fn forget(&mut self, nodes: &[NodeId], memory: &mut ReadMemory) {
        let mut freed = 0;
        self.texts.retain(|read| {
            let kept = nodes.binary_search(&read.id).is_err();
            if !kept {
                freed += read.owned();
            }
            kept
        });
        self.text_bytes -= freed;
        memory.let_go(freed);
    }

    /// Drop the texts and the room they were in.
    fn drop_texts(&mut self, memory: &mut ReadMemory) {
        memory.drop_list(core::mem::take(&mut self.texts));
        memory.let_go(core::mem::take(&mut self.text_bytes));
    }

    /// Drop everything, with what it was charged: the texts from `memory`,
    /// the documents from their own.
    fn clear(&mut self, memory: &mut ReadMemory) {
        self.drop_texts(memory);
        self.documents.clear();
    }

    /// The documents of the texts at the instant at place `on` of
    /// `instants`, made for `view` the first time they are asked for. They
    /// hold a charge of their own on the query of `memory`, which paid for
    /// the texts; those go with the last documents made of them.
    fn documents_at(
        &mut self,
        (property, on, instants): (&str, usize, usize),
        view: &TextIndexView,
        memory: &mut ReadMemory,
    ) -> Result<ReadDocuments, TextSearchError> {
        if self.documents.is_empty() {
            if self.texts.is_empty() {
                // The room of texts read and forgotten again is of no use.
                self.drop_texts(memory);
                memory.settle();
                return Ok(ReadDocuments::default());
            }
            self.documents.resize(instants, None);
        }
        if let Some(documents) = &self.documents[on] {
            return Ok(documents.clone());
        }
        let last = self.documents.iter().filter(|made| made.is_none()).count() == 1;
        let documents = if last {
            // Drained, not taken: the room goes with its charge after them.
            let made = view.documents(
                property,
                self.texts
                    .drain(..)
                    .filter(|read| read.at.contains(&on))
                    .map(|read| (read.id.as_raw(), read.text, read.language)),
                memory.apart(),
            );
            self.drop_texts(memory);
            memory.settle();
            made?
        } else {
            // Read where they are, for the instants still to come.
            view.documents(
                property,
                self.texts
                    .iter()
                    .filter(|read| read.at.contains(&on))
                    .map(|read| (read.id.as_raw(), &read.text, read.language.as_ref())),
                memory.apart(),
            )?
        };
        self.documents[on] = Some(documents.clone());
        Ok(documents)
    }
}

/// Ids read in one batch: what the read keeps aside for them stays small.
const READ_BATCH: usize = 256;

/// Hand each node of `ids`, each once, with its rows as `txn` sees them, its
/// own writes included, to `visit`, in no promised order. One node's rows are
/// held at a time, charged to `memory` before they are decoded: a node with
/// much beside the text a search is after costs the query that only while it
/// is read. `visit` charges what it keeps to the same `memory`.
fn for_each_node_of(
    (txn, shard_id): (&Transaction<'_>, u16),
    ids: &[NodeId],
    memory: &mut ReadMemory,
    meter: &mut BatchedWork<'_>,
    mut visit: impl FnMut(&mut ReadMemory, NodeId, &NodeRows) -> Result<(), FindError>,
) -> Result<(), FindError> {
    let mut visit = |memory: &mut ReadMemory, id, rows: NodeRows| {
        visit(memory, id, &rows)?;
        drop(rows);
        memory.visited();
        Ok::<(), FindError>(())
    };
    // Those with no row of their own: a temporal node keeps only its versions.
    let mut without: Vec<NodeId> = Vec::new();
    memory.room_for(&mut without, ids.len().min(READ_BATCH))?;
    for batch in ids.chunks(READ_BATCH) {
        // The batch charges its keys and lists to the query, all of them
        // before it hands over the first row.
        memory.settle();
        let budget = Some(meter.budget());
        LocalNodeStore::for_each_stored_of(txn, shard_id, batch, budget, |slot, key, stored| {
            let Some(stored) = stored else {
                without.push(batch[slot]);
                return Ok(());
            };
            let mut record = memory.decode(stored, None)?;
            memory.apply_own_deltas(txn, key, &mut record)?;
            visit(memory, batch[slot], NodeRows::Plain(Some(record)))
        })?;
        for id in without.drain(..) {
            let mut versions = Vec::new();
            let prefix = LocalNodeStore.version_prefix(shard_id, id);
            let work = |units| meter.add(units);
            LocalNodeStore::prefix_for_each_record(txn, &prefix, work, |key, stored, ()| {
                memory.row((key.len() + stored.len()) as u64)?;
                if let Some((_, _, from)) = decode_temporal_node_key(key) {
                    let record = memory.decode(stored, Some(&mut versions))?;
                    versions.push((from, record));
                }
                Ok::<(), FindError>(())
            })?;
            memory.row(0)?;
            let rows = if versions.is_empty() {
                NodeRows::Plain(None)
            } else {
                NodeRows::Timeline(versions)
            };
            visit(memory, id, rows)?;
        }
    }
    memory.drop_list(without);
    Ok(())
}

/// [`for_each_node_of`] for every node of the shard, in id order.
fn for_each_node(
    (txn, shard_id): (&Transaction<'_>, u16),
    memory: &mut ReadMemory,
    meter: &mut BatchedWork<'_>,
    mut visit: impl FnMut(&mut ReadMemory, NodeId, &NodeRows) -> Result<(), FindError>,
) -> Result<(), FindError> {
    let mut grouper = NodeGrouper::default();
    let mut visit = |memory: &mut ReadMemory, id, rows: NodeRows| {
        visit(memory, id, &rows)?;
        drop(rows);
        memory.visited();
        Ok(())
    };
    let prefix = LocalNodeStore.shard_scan_prefix(shard_id);
    let work = |units| meter.add(units);
    LocalNodeStore::prefix_for_each_record(txn, &prefix, work, |key, stored, ()| {
        memory.row((key.len() + stored.len()) as u64)?;
        let decode = |memory: &mut ReadMemory, stored: &[u8], versions: Option<&mut Versions>| {
            let own = versions.is_none();
            let mut record = memory.decode(stored, versions)?;
            // A version of a temporal node is only ever written whole.
            if own {
                memory.apply_own_deltas(txn, key, &mut record)?;
            }
            Ok(record)
        };
        grouper.push(memory, (key, stored), decode, &mut visit)
    })?;
    memory.row(0)?;
    grouper.flush(memory, &mut visit)
}

impl TextTarget<'_> {
    fn not_ready(&self, reason: &str) -> FindError {
        FindError::NotReady {
            label: self.label.to_owned(),
            property: self.property.to_owned(),
            reason: reason.to_owned(),
        }
    }

    fn taken(&self, index: Result<TakenIndex, FindError>) -> Taken {
        Taken {
            label: self.label.to_owned(),
            property: self.property.to_owned(),
            index,
        }
    }
}

/// A failure of the index of `(label, property)` as its search fails with it.
pub(super) fn index_error((label, property): (&str, &str), e: TextSearchError) -> FindError {
    match e {
        TextSearchError::Budget(stop) => FindError::Budget(stop),
        TextSearchError::ReaderBehind | TextSearchError::CommitUnknown(_) => FindError::NotReady {
            label: label.to_owned(),
            property: property.to_owned(),
            reason: e.to_string(),
        },
        other => FindError::Failed(format!("text index :{label}({property}): {other}")),
    }
}

/// Where each of `parts` reads its text, by the field ids of `names`, and the
/// texts it read so far.
fn reading<'p, 'a: 'p>(
    parts: impl Iterator<Item = &'p mut Part<'a>>,
    names: &FieldInterner,
) -> Vec<(TextSource<'p>, &'p mut ReadTexts)> {
    parts
        .map(|part| {
            let (target, view) = (part.target, &part.view);
            let fields = (target.property, view.language_property(target.property));
            let source = TextSource::new(names, target.carriers, fields);
            (source, &mut part.read)
        })
        .collect()
}

impl TextView {
    /// A view of no index, holding `charge`.
    #[cfg(test)]
    pub(crate) fn of_no_index(charge: coordinode_core::budget::QueryCharge) -> Self {
        Self {
            indexes: Vec::new(),
            instants: Vec::new(),
            superseded: Arc::default(),
            own: Arc::default(),
            memory: ReadMemory::new(charge),
        }
    }

    /// Search the index of `(label, property)` as the nodes are at the
    /// valid-time instant `at`; `Ok(None)` when there was no such index when
    /// the view was taken.
    ///
    /// # Errors
    ///
    /// [`FindError::Budget`] when `meter`, charged for the documents scored,
    /// stopped it, or the documents read did not fit the query's memory;
    /// [`FindError::NotReady`] when that index could not answer as the view
    /// was taken; [`FindError::Failed`] when the query cannot be run, or the
    /// view was not taken for `at`.
    pub fn find(
        &mut self,
        (label, property, at): (&str, &str, i64),
        request: TextRequest<'_>,
        matches: Matches,
        meter: &mut BatchedWork<'_>,
    ) -> Result<Option<Vec<HighlightedResult>>, FindError> {
        let Ok(on) = self.indexes.binary_search_by(|taken| {
            (taken.label.as_str(), taken.property.as_str()).cmp(&(label, property))
        }) else {
            return Ok(None);
        };
        let Ok(instant) = self.instants.binary_search(&at) else {
            return Err(FindError::Failed(format!(
                "a text search at valid time {at}, which the statement did not name"
            )));
        };
        let taken = &mut self.indexes[on];
        let index = match &mut taken.index {
            Ok(index) => index,
            Err(e) => return Err(e.clone()),
        };
        let place = (property, instant, self.instants.len());
        let read = index
            .read
            .documents_at(place, &index.view, &mut self.memory);
        let made = read.and_then(|read| {
            let own = index
                .own
                .documents_at(place, &index.view, &mut self.memory)?;
            let superseded = (!index.every).then(|| Arc::clone(&self.superseded));
            Ok(PendingDocuments::reading(superseded, read).replacing(Arc::clone(&self.own), own))
        });
        let pending = match made {
            Ok(pending) => pending,
            Err(e) => {
                // The texts may be spent: a later search of this index must
                // not run without them.
                let e = index_error((label, property), e);
                taken.index = Err(e.clone());
                return Err(e);
            }
        };
        index
            .view
            .find(request, matches, &pending, index.exclude, meter)
            .map(Some)
            .map_err(|e| index_error((label, property), e))
    }

    /// Read the nodes `own` (sorted, each once), all that the transaction
    /// wrote so far, again: their documents as it wrote them are searched
    /// from here on in place of any the view holds of them. Every other node
    /// stays as the view was taken. `false` when a version of one of them
    /// comes from a commit that was in flight when the transaction began: the
    /// rest of that commit may be missing from the view, which must not be
    /// searched then.
    ///
    /// # Errors
    ///
    /// [`FindError::Budget`] or [`FindError::Failed`]; the view must not be
    /// searched then.
    pub fn read_own(
        &mut self,
        (txn, shard_id): (&Transaction<'_>, u16),
        own: &[NodeId],
        names: &FieldInterner,
        meter: &mut BatchedWork<'_>,
    ) -> Result<bool, FindError> {
        if own.is_empty() && self.own.is_empty() {
            return Ok(true);
        }
        #[cfg(any(test, feature = "test-hooks"))]
        for taken in &self.indexes {
            super::run_hook(&super::BEFORE_OWN_READ, &taken.property);
        }
        let replaced = self.own.len();
        self.own = Arc::default();
        self.memory.let_go(shared_ids(replaced));
        self.memory
            .keep(shared_ids(own.len()))
            .map_err(FindError::Budget)?;
        self.own = own.iter().map(|id| id.as_raw()).collect();
        meter.add(own.len() as u64).map_err(FindError::Budget)?;
        let (instants, memory) = (&self.instants[..], &mut self.memory);
        let mut reading = Vec::with_capacity(self.indexes.len());
        for taken in &mut self.indexes {
            let Ok(index) = &mut taken.index else {
                continue;
            };
            index.own.clear(memory);
            let language = index.view.language_property(&taken.property);
            let fields = (taken.property.as_str(), language);
            let source = TextSource::new(names, index.carriers.as_ref(), fields);
            reading.push((source, &mut index.own));
        }
        // The rows read: a node's own, or a version of a temporal node.
        let mut read: Vec<(NodeId, Option<i64>)> = Vec::new();
        for_each_node_of((txn, shard_id), own, memory, meter, |memory, id, rows| {
            match rows {
                NodeRows::Plain(_) => {
                    memory.room_for(&mut read, 1)?;
                    read.push((id, None));
                }
                NodeRows::Timeline(versions) => {
                    memory.room_for(&mut read, versions.len())?;
                    read.extend(versions.iter().map(|(from, _)| (id, Some(*from))));
                }
            }
            for (source, texts) in &mut reading {
                texts.keep(source, (id, rows, instants), memory)?;
            }
            Ok(())
        })?;
        memory.settle();
        // Asked after they were read: whatever they show has landed by now.
        for (id, version) in &read {
            if LocalNodeStore.written_in_flight(txn, shard_id, *id, *version)? {
                return Ok(false);
            }
        }
        memory.drop_list(read);
        memory.settle();
        Ok(true)
    }
}

impl TextIndexRegistry {
    /// The labels with an index over `property`.
    pub fn labels_indexing(&self, property: &str) -> Vec<String> {
        self.indexes.read().map_or_else(
            |_| Vec::new(),
            |indexes| {
                indexes
                    .keys()
                    .filter(|(_, over)| over == property)
                    .map(|(label, _)| label.clone())
                    .collect()
            },
        )
    }

    /// Take the indexes of `targets` as `read` sees the store, all of them
    /// from one state of it: each index, and in place of its documents of
    /// the nodes written since its position, of `also` (the reading
    /// transaction's uncommitted writes, and the nodes written after its
    /// view or a named read timestamp) and of the nodes whose held state
    /// does not hold at the instants of the read, their documents as `read`
    /// sees them. An index that does not hold the reader's interpretation of
    /// its label has every node read in place of it, and of no other. A
    /// target without an index is left out.
    ///
    /// The indexes are read-locked together while they are taken and the
    /// nodes they do not answer for are chosen, once for all of them, `also`
    /// asked under the same locks: a commit folded before is among the nodes
    /// `also` names. They are let go before anything is read or searched: a
    /// commit folded after that is not in what was taken. One being rebuilt
    /// is taken as its last commit before that, without waiting: what was
    /// written since is not folded either, and is read from the store.
    ///
    /// The view of `read` alone does not fix what those nodes hold, since a
    /// commit stamped below it may land while they are read. Such commits
    /// are followed from before those nodes are chosen. While one of them
    /// wrote a node read here, the nodes of every one seen so far are read
    /// again once those commits are whole in the store, and the view is that
    /// later state; one that touched none of the nodes read is left out as a
    /// whole. No commit is held off, and none is waited for that has not
    /// begun to land here. Each round reads the nodes of the commits that
    /// landed during the round before it. That is also why every index one
    /// statement may search is taken at once, for every instant it searches
    /// at: one taken later could hold such a commit already.
    ///
    /// `names` is asked for the field dictionary before each read, once the
    /// commits landing from then on are followed: a record names no field
    /// registered after it was written, and one that lands later is read
    /// again by a dictionary asked for after it. What the view holds is
    /// charged to `budget`, the query's, for as long as the view is kept, and
    /// each node's rows while they are read.
    ///
    /// # Errors
    ///
    /// [`FindError::Budget`] when `budget` or `meter`, charged for the nodes
    /// read, stopped it; [`FindError::Failed`] when the nodes could not be
    /// read; what `names` and `also` fail with. An index that cannot answer
    /// fails its own searches only.
    pub fn view_of<N: Borrow<FieldInterner>>(
        &self,
        targets: &[TextTarget<'_>],
        read: ReadAt<'_, '_>,
        mut names: impl FnMut() -> Result<N, FindError>,
        mut also: impl FnMut() -> Result<IndexDelta, FindError>,
        budget: &Arc<QueryBudget>,
        meter: &mut BatchedWork<'_>,
    ) -> Result<TextView, FindError> {
        loop {
            let memory = ReadMemory::new(budget.hold_for_query(0).map_err(FindError::Budget)?);
            let taken = self.take_once(targets, read, &mut names, &mut also, memory, meter)?;
            if let Some(view) = taken {
                return Ok(view);
            }
            // The store was replaced under the read, or the feed no longer
            // tells what landed meanwhile. The query's own deadline and
            // cancellation end this.
            meter.budget().check().map_err(FindError::Budget)?;
        }
    }

    /// [`Self::view_of`]; `None` when which nodes changed meanwhile is not
    /// known.
    fn take_once<N: Borrow<FieldInterner>>(
        &self,
        targets: &[TextTarget<'_>],
        read: ReadAt<'_, '_>,
        names: &mut impl FnMut() -> Result<N, FindError>,
        also: &mut impl FnMut() -> Result<IndexDelta, FindError>,
        mut memory: ReadMemory,
        meter: &mut BatchedWork<'_>,
    ) -> Result<Option<TextView>, FindError> {
        let (txn, shard_id, instants) = read;
        // Locked in the order of their names and each once: two callers
        // taking them in different orders, or one taking an index twice,
        // would wait on each other through a writer queued between them.
        let mut order: Vec<&TextTarget<'_>> = targets.iter().collect();
        order.sort_unstable_by_key(|target| (target.label, target.property));
        order.dedup_by_key(|target| (target.label, target.property));
        let installed: Vec<(&TextTarget<'_>, TextHandle)> = order
            .into_iter()
            .filter_map(|target| Some((target, self.get(target.label, target.property)?)))
            .collect();

        let mut indexes = Vec::with_capacity(installed.len());
        let mut parts: Vec<Part<'_>> = Vec::with_capacity(installed.len());
        // The nodes read in place of the indexes that answer for the others.
        let mut superseded: Vec<NodeId> = Vec::new();
        let mut locked = Vec::with_capacity(installed.len());
        for (target, handle) in &installed {
            #[cfg(any(test, feature = "test-hooks"))]
            super::run_hook(&super::BEFORE_SEARCH, target.property);
            let of = (target.label, target.property);
            let held = handle
                .installed
                .read()
                .map_err(|_| FindError::Failed(super::poisoned(of)))?;
            // Read under the index's lock, which every change of what it
            // holds takes too: the documents and the interpretations they
            // hold agree.
            let (exclude, every) = match answer(target.carriers, &held.held) {
                Answer::Whole => (None, false),
                Answer::Without(scope) => (Some(scope), false),
                Answer::Preparing => {
                    self.held_changes.ask_again();
                    let reason = "the index is still following a change of what a type implies";
                    indexes.push(target.taken(Err(target.not_ready(reason))));
                    continue;
                }
                Answer::Unable => {
                    self.held_changes.ask_again();
                    (None, true)
                }
            };
            let view = match held.view(of) {
                Ok(view) => view,
                Err(e) => {
                    indexes.push(target.taken(Err(e)));
                    continue;
                }
            };
            if !every {
                for at in instants {
                    for node in held.validities.outside(*at) {
                        memory
                            .room_for(&mut superseded, 1)
                            .map_err(FindError::Budget)?;
                        superseded.push(NodeId::from_raw(node));
                    }
                }
            }
            locked.push(held);
            parts.push(Part {
                target,
                view,
                exclude,
                every,
                read: ReadTexts::default(),
            });
        }

        let coverage = self.coverage();
        // Before the first read, so whatever one of them may see beside what
        // was whole by now is followed. A transaction that pinned no view
        // reads whatever is there.
        let mut watch = coverage
            .as_ref()
            .map(|coverage| coverage.watch(shard_id, txn.snapshot().unwrap_or(u64::MAX)));
        let mut known = true;
        if !parts.iter().all(|part| part.every) {
            // What is not folded yet first, then what `also` finds in the
            // store: an entry leaves the one only once it is in the other.
            let unfolded = match &coverage {
                Some(coverage) => coverage.delta(shard_id),
                None => IndexDelta::Nodes(Default::default()),
            };
            for delta in [unfolded, also()?] {
                match delta {
                    IndexDelta::Nodes(nodes) => {
                        memory
                            .room_for(&mut superseded, nodes.len())
                            .map_err(FindError::Budget)?;
                        superseded.extend(nodes);
                    }
                    IndexDelta::Unknown => known = false,
                }
            }
        }
        drop(locked);
        #[cfg(any(test, feature = "test-hooks"))]
        for part in &parts {
            super::run_hook(&super::BEFORE_READ, part.target.property);
        }

        if known {
            superseded.sort_unstable();
            superseded.dedup();
        } else {
            // Which nodes the indexes do not answer for is not known.
            superseded.clear();
            parts.iter_mut().for_each(|part| part.every = true);
        }
        let walked = parts.iter().any(|part| part.every);
        read_texts(
            parts.iter_mut().filter(|part| !part.every),
            read,
            &superseded,
            names,
            &mut memory,
            meter,
        )?;
        if walked {
            let every = parts.iter_mut().filter(|part| part.every);
            let mut reading = reading(every, names()?.borrow());
            for_each_node((txn, shard_id), &mut memory, meter, |memory, id, rows| {
                for (source, texts) in &mut reading {
                    texts.keep(source, (id, rows, instants), memory)?;
                }
                Ok(())
            })?;
        }
        // Where nothing was read from the store, no commit can have mixed
        // into it.
        if (walked || !superseded.is_empty())
            && let Some(watch) = &mut watch
        {
            let read_so_far = (&mut superseded, walked);
            if !read_landed(
                watch,
                &mut parts,
                read_so_far,
                read,
                names,
                &mut memory,
                meter,
            )? {
                return Ok(None);
            }
        }

        indexes.extend(parts.into_iter().map(|part| {
            part.target.taken(Ok(TakenIndex {
                view: part.view,
                exclude: part.exclude,
                carriers: part.target.carriers.cloned(),
                every: part.every,
                read: part.read,
                own: ReadTexts::default(),
            }))
        }));
        indexes.sort_unstable_by(|a, b| (&a.label, &a.property).cmp(&(&b.label, &b.property)));
        memory
            .keep(shared_ids(superseded.len()))
            .map_err(FindError::Budget)?;
        let shared: Arc<[u64]> = superseded.iter().map(|id| id.as_raw()).collect();
        memory.drop_list(superseded);
        memory.settle();
        Ok(Some(TextView {
            indexes,
            instants: instants.to_vec(),
            superseded: shared,
            own: Arc::default(),
            memory,
        }))
    }
}

/// Read the texts of `ids`, sorted, into `parts`.
fn read_texts<'p, 'a: 'p, N: Borrow<FieldInterner>>(
    parts: impl Iterator<Item = &'p mut Part<'a>>,
    (txn, shard_id, instants): ReadAt<'_, '_>,
    ids: &[NodeId],
    names: &mut impl FnMut() -> Result<N, FindError>,
    memory: &mut ReadMemory,
    meter: &mut BatchedWork<'_>,
) -> Result<(), FindError> {
    if ids.is_empty() {
        return Ok(());
    }
    meter.add(ids.len() as u64).map_err(FindError::Budget)?;
    let mut reading = reading(parts, names()?.borrow());
    for_each_node_of((txn, shard_id), ids, memory, meter, |memory, id, rows| {
        for (source, texts) in &mut reading {
            texts.keep(source, (id, rows, instants), memory)?;
        }
        Ok(())
    })
}

/// Bring what `parts` read, the nodes of `superseded` and with `walked` every
/// node, to one state of the store: while a commit that landed under the view
/// meanwhile wrote one of them, read the nodes of all such commits again,
/// whole. `false` when which nodes changed is not known, and nothing read
/// before can be relied on.
fn read_landed<N: Borrow<FieldInterner>>(
    watch: &mut ViewWatch,
    parts: &mut [Part<'_>],
    (superseded, walked): (&mut Vec<NodeId>, bool),
    read: ReadAt<'_, '_>,
    names: &mut impl FnMut() -> Result<N, FindError>,
    memory: &mut ReadMemory,
    meter: &mut BatchedWork<'_>,
) -> Result<bool, FindError> {
    // Written by commits the view leaves out so far, sorted.
    let mut left_out: Vec<NodeId> = Vec::new();
    loop {
        let known = match watch.landed() {
            IndexDelta::Nodes(nodes) => {
                memory
                    .room_for(&mut left_out, nodes.len())
                    .map_err(FindError::Budget)?;
                left_out.extend(nodes);
                left_out.sort_unstable();
                left_out.dedup();
                let mixed = if walked {
                    !left_out.is_empty()
                } else {
                    left_out
                        .iter()
                        .any(|id| superseded.binary_search(id).is_ok())
                };
                if !mixed {
                    memory.drop_list(left_out);
                    return Ok(true);
                }
                true
            }
            IndexDelta::Unknown => false,
        };
        // The rest of a commit seen in part, or of a replacement, is there
        // once this returns.
        watch.settle(meter.budget()).map_err(FindError::Budget)?;
        if !known {
            return Ok(false);
        }
        for part in &mut *parts {
            part.read.forget(&left_out, memory);
        }
        read_texts(parts.iter_mut(), read, &left_out, names, memory, meter)?;
        memory
            .room_for(superseded, left_out.len())
            .map_err(FindError::Budget)?;
        superseded.append(&mut left_out);
        superseded.sort_unstable();
        superseded.dedup();
    }
}
