//! Text index registry: tracks active tantivy text indexes for full-text search.
//!
//! Holds in-memory tantivy index instances keyed by (label, property).
//! Indexes are built from stored node text and maintained from the entries
//! applied to the store, never from a statement before it commits; a search
//! reads each index together with the writes it has not folded yet (see
//! [`IndexCoverage`]).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use coordinode_core::budget::BudgetStop;
use coordinode_core::graph::intern::FieldInterner;
use coordinode_core::graph::node::{NodeId, NodeRecord, decode_node_key, decode_temporal_node_key};
use coordinode_modality::{LocalNodeStore, NodeStore as _, StoreError};
use coordinode_search::tantivy::multi_lang::{
    MultiLangConfig, MultiLanguageTextIndex, TextIndexView,
};
use coordinode_search::tantivy::validity::{Validities, Validity};
use coordinode_search::tantivy::{Scope, TextSearchError, TextSearchResult};
use coordinode_storage::engine::transaction::Transaction;
use coordinode_storage::error::StorageError;

use super::coverage::IndexCoverage;
use super::definition::{IndexDefinition, IndexId, TextIndexConfig};
use super::selection::{FollowError, Held};
use crate::executor::temporal_read::{TimelineFields, state_span};

mod read_memory;
mod search;

pub use search::{TextTarget, TextView};

/// Key for text index lookup: (label, property).
type TextIndexKey = (String, String);

/// The label's carriers documents are judged by, and the candidate's when
/// they are kept in scopes (see [`TextIndexRegistry::apply_rows`]).
pub type Judged = (
    Option<crate::index::membership::LabelCarriers>,
    Option<Option<crate::index::membership::LabelCarriers>>,
);

/// Why a search of a text index ([`TextView::find`]) did not answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FindError {
    /// The query's budget stopped it.
    Budget(BudgetStop),
    /// The index cannot answer yet: its reader is behind its last commit
    /// until the worker maintaining it catches it up, whether that commit
    /// landed is unknown until the index is opened again, or it follows a
    /// change of what a type implies. Nothing older is answered meanwhile.
    NotReady {
        /// The indexed label.
        label: String,
        /// The indexed property.
        property: String,
        /// Why, for a person.
        reason: String,
    },
    /// The nodes could not be read or the query not run, as described.
    Failed(String),
}

impl core::fmt::Display for FindError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Budget(stop) => stop.fmt(f),
            Self::Failed(reason) => f.write_str(reason),
            Self::NotReady {
                label,
                property,
                reason,
            } => write!(f, "text index :{label}({property}) is not ready: {reason}"),
        }
    }
}

impl std::error::Error for FindError {}

impl From<BudgetStop> for FindError {
    fn from(stop: BudgetStop) -> Self {
        Self::Budget(stop)
    }
}

impl From<StoreError> for FindError {
    fn from(e: StoreError) -> Self {
        match e {
            // The query's own budget, whichever layer spent it.
            StoreError::Budget(stop) | StoreError::Storage(StorageError::Budget(stop)) => {
                Self::Budget(stop)
            }
            other => Self::Failed(format!("read the nodes of a text search: {other}")),
        }
    }
}

impl From<StorageError> for FindError {
    fn from(e: StorageError) -> Self {
        StoreError::from(e).into()
    }
}

/// One installed text index with the interpretations its documents hold:
/// both change under one lock, and a step on an index dropped or replaced
/// since changes that installation alone, never the one registered after.
struct Installed {
    documents: Documents,
    /// Where the held state of each node with a timeline holds.
    validities: Validities,
    held: Held,
    /// Moves whenever `held` changes or the documents are replaced; drawn
    /// from the registry's sequence, so no two installations share one.
    revision: u64,
}

/// What searches of an installed index answer from.
enum Documents {
    /// The index, as its last commit left it.
    Index(Box<MultiLanguageTextIndex>),
    /// Its last commit, or why that does not answer, while a rebuild works on
    /// the index itself. A rebuild that panicked never puts the index back:
    /// that commit goes on answering, and no write is taken any more.
    Rebuilding(Result<TextIndexView, FindError>),
}

/// Thread-safe handle to one installed text index.
type TextHandle = Arc<InstalledSlot>;

/// An installed text index under its locks.
struct InstalledSlot {
    /// Held through every change of the index, a rebuild's reading of the
    /// whole store included, so changes follow one another. Taken before
    /// `installed`, and by no reader.
    changing: Mutex<()>,
    /// Never held through a rebuild: what is there answers until it ends.
    installed: RwLock<Installed>,
}

/// The index of `(label, property)` cannot be locked.
fn poisoned((label, property): (&str, &str)) -> String {
    format!("text index :{label}({property}): lock poisoned")
}

impl Installed {
    /// The last commit, to search while the index moves on.
    ///
    /// # Errors
    ///
    /// Why it does not answer, as the search of `(label, property)` fails.
    fn view(&self, of: (&str, &str)) -> Result<TextIndexView, FindError> {
        match &self.documents {
            Documents::Index(index) => index.view().map_err(|e| search::index_error(of, e)),
            Documents::Rebuilding(last) => last.clone(),
        }
    }

    /// Take the index of `of` out to rebuild it, its last commit answering in
    /// its place; `None` when a rebuild never put it back.
    fn take_out(&mut self, of: (&str, &str)) -> Option<Box<MultiLanguageTextIndex>> {
        let last = Documents::Rebuilding(self.view(of));
        match core::mem::replace(&mut self.documents, last) {
            Documents::Index(index) => Some(index),
            Documents::Rebuilding(_) => None,
        }
    }
}

/// Registry of active tantivy text indexes.
///
/// Uses interior mutability (`RwLock`) so register/unregister/on_text_written
/// can all be called via `&self`. This allows the executor to manage indexes
/// through an immutable `ExecutionContext` reference.
pub struct TextIndexRegistry {
    /// Active text indexes: (label, property) → live tantivy index.
    indexes: RwLock<HashMap<TextIndexKey, TextHandle>>,
    /// Index definitions keyed by (label, property) for metadata lookup.
    definitions: RwLock<HashMap<TextIndexKey, IndexDefinition>>,
    /// Base directory for tantivy index data. Each index gets a subdirectory.
    base_dir: PathBuf,
    /// The writes the indexes have not folded, when a worker maintains them
    /// from the applied entries; a registry without one serves what it holds.
    coverage: RwLock<Option<Arc<IndexCoverage>>>,
    /// The last revision given to an installation's interpretations.
    revisions: core::sync::atomic::AtomicU64,
    /// The owned footprints the index files are charged to.
    footprints: coordinode_storage::engine::footprint::Footprints,
    /// Moves whenever what an index holds changes or an index comes or
    /// goes.
    held_changes: crate::index::selection::HeldChanges,
}

/// The stored rows of one node, as a text index reads them.
#[derive(Debug, Clone)]
pub enum NodeRows {
    /// A node without a timeline: its record, if it exists.
    Plain(Option<NodeRecord>),
    /// A temporal node's versions in ascending `valid_from` order.
    Timeline(Vec<(i64, NodeRecord)>),
}

/// What a text index holds for one node at one valid-time instant.
#[derive(Debug, Clone, PartialEq)]
pub struct NodeText {
    /// The node.
    pub node_id: NodeId,
    /// The indexed text, when the node has it at the instant.
    pub text: Option<String>,
    /// The language the node names for that text, when it names one and the
    /// index leaves it to the node.
    pub language: Option<String>,
    /// The valid time over which the node keeps that text, or its lack.
    pub validity: Validity,
    /// Which interpretations of the index's label hold the node's document
    /// while a change of what a type implies is followed.
    pub scope: Scope,
}

/// The text of one state of a node, and the language that state names for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StateText<'r> {
    text: &'r str,
    language: Option<&'r str>,
}

/// How a text index reads one property of one label off a node's rows.
#[derive(Debug, Clone, Copy)]
pub struct TextSource<'a> {
    carriers: Option<&'a crate::index::membership::LabelCarriers>,
    /// The carriers under the change being followed, when one is: a node
    /// either interpretation holds has a document, in its scope.
    candidate: Option<Option<&'a crate::index::membership::LabelCarriers>>,
    field_id: Option<u32>,
    /// The property a node names the language of the text by, with its field
    /// id; `None` when the index does not leave the language to the node.
    language: Option<(&'a str, Option<u32>)>,
    timeline: TimelineFields,
}

impl<'a> TextSource<'a> {
    /// The text of `property` on the nodes `carriers` names (the carriers of
    /// the index's label, [`crate::index::membership::label_carriers`];
    /// `None` while the label has no identity), by the field ids of
    /// `interner`; with the language each node names for it by `language`,
    /// the index's [`MultiLangConfig::language_property`].
    pub fn new(
        interner: &FieldInterner,
        carriers: Option<&'a crate::index::membership::LabelCarriers>,
        (property, language): (&str, Option<&'a str>),
    ) -> Self {
        Self {
            carriers,
            candidate: None,
            field_id: interner.lookup(property),
            language: language.map(|name| (name, interner.lookup(name))),
            timeline: TimelineFields {
                valid_to: interner.lookup("valid_to"),
                deleted: interner.lookup("__deleted__"),
            },
        }
    }

    /// This source while a change of what a type implies is followed, the
    /// label's carriers under it being `candidate`: a node either
    /// interpretation holds has its text, in the scope of the
    /// interpretations that hold it.
    #[must_use]
    pub fn following(
        mut self,
        candidate: Option<&'a crate::index::membership::LabelCarriers>,
    ) -> Self {
        self.candidate = Some(candidate);
        self
    }

    /// The scope of `record`'s document: `None` when no interpretation
    /// holds it.
    fn scope(&self, record: &NodeRecord) -> Option<Scope> {
        let carried = |carriers: Option<&crate::index::membership::LabelCarriers>| {
            carriers.is_some_and(|carriers| carriers.carried_by(&record.labels))
        };
        let in_force = carried(self.carriers);
        let candidate = self.candidate.map_or(in_force, carried);
        match (in_force, candidate) {
            (true, true) => Some(Scope::Shared),
            (true, false) => Some(Scope::Retired),
            (false, true) => Some(Scope::Gained),
            (false, false) => None,
        }
    }

    /// `record`'s text and its scope, when an interpretation holds it.
    fn text<'r>(&self, record: &'r NodeRecord) -> (Option<StateText<'r>>, Scope) {
        // The index covers every node carrying its label.
        let Some(scope) = self.scope(record) else {
            return (None, Scope::Shared);
        };
        let text = self
            .field_id
            .and_then(|field| record.props.get(&field))
            .and_then(|value| value.as_str())
            .map(|text| StateText {
                text,
                language: self.language_of(record),
            });
        (text, scope)
    }

    /// The language `record` names for its text. A label that keeps the
    /// properties it does not declare apart has the name among those.
    fn language_of<'r>(&self, record: &'r NodeRecord) -> Option<&'r str> {
        let (name, field) = self.language?;
        field
            .and_then(|field| record.get(field))
            .or_else(|| record.get_extra(name))?
            .as_str()
    }

    /// The text of the node stored as `rows` at valid-time instant `at`, as
    /// [`Self::at`] has it, where the rows hold it.
    fn text_at<'r>(&self, rows: &'r NodeRows, at: i64) -> Option<StateText<'r>> {
        let record = match rows {
            NodeRows::Plain(record) => record.as_ref(),
            NodeRows::Timeline(versions) => {
                let versions = versions.iter().map(|(from, record)| (*from, record));
                let state = state_span(versions, at, self.timeline).state;
                state.positive().map(|(_, record)| record)
            }
        };
        record.and_then(|record| self.text(record).0)
    }

    /// What the index holds for `node_id`, stored as `rows`, at valid-time
    /// instant `at`: a temporal node's state valid then, held over the
    /// interval its timeline keeps that state.
    pub fn at(&self, node_id: NodeId, rows: &NodeRows, at: i64) -> NodeText {
        let held = |(state, scope): (Option<StateText<'_>>, Scope), validity| NodeText {
            node_id,
            text: state.map(|state| state.text.to_owned()),
            language: state.and_then(|state| state.language).map(str::to_owned),
            validity,
            scope,
        };
        match rows {
            NodeRows::Plain(record) => {
                let text = record
                    .as_ref()
                    .map_or((None, Scope::Shared), |r| self.text(r));
                held(text, Validity::ALWAYS)
            }
            NodeRows::Timeline(versions) => {
                let span = state_span(
                    versions.iter().map(|(from, record)| (*from, record)),
                    at,
                    self.timeline,
                );
                // A timeline none of whose versions carries the label never
                // enters this index.
                let ours = versions
                    .iter()
                    .any(|(_, record)| self.scope(record).is_some());
                let text = span
                    .state
                    .positive()
                    .map_or((None, Scope::Shared), |(_, r)| self.text(r));
                let validity = if ours {
                    Validity {
                        from: span.from,
                        until: span.until,
                    }
                } else {
                    Validity::ALWAYS
                };
                held(text, validity)
            }
        }
    }
}

/// The rows of `ids` (sorted) as `read` sees them, its own writes included,
/// for the worker maintaining the indexes: a query reads them one node at a
/// time against its budget instead.
///
/// # Errors
///
/// The store could not be read or a row decoded.
pub fn read_nodes(
    read: &Transaction<'_>,
    shard_id: u16,
    ids: &[NodeId],
) -> Result<Vec<(NodeId, NodeRows)>, String> {
    let records = LocalNodeStore
        .get_many(read, shard_id, ids)
        .map_err(|e| format!("read {} written nodes: {e}", ids.len()))?;
    let mut out = Vec::with_capacity(ids.len());
    for (id, record) in ids.iter().copied().zip(records) {
        if record.is_some() {
            out.push((id, NodeRows::Plain(record)));
            continue;
        }
        // No row of its own: a temporal node keeps only its versions.
        let versions = LocalNodeStore
            .versions(read, shard_id, id)
            .map_err(|e| format!("read the versions of node {}: {e}", id.as_raw()))?;
        out.push((
            id,
            if versions.is_empty() {
                NodeRows::Plain(None)
            } else {
                NodeRows::Timeline(versions)
            },
        ));
    }
    Ok(out)
}

/// A temporal node's versions, each with the instant it is valid from.
type Versions = Vec<(i64, NodeRecord)>;

/// The visitor of [`NodeGrouper`]: what the reader holds for the rows, a node
/// and its rows.
type NodeVisit<'v, H, E> = dyn FnMut(&mut H, NodeId, NodeRows) -> Result<(), E> + 'v;

/// Turns the node rows of a shard, in key order, into nodes with their rows:
/// a temporal node's versions sort together under its id, so they are
/// gathered and handed over whole when the next node's row comes. A node is
/// visited before a row of the next one is decoded, so what a reader holds
/// for decoded rows, such as their charge, is of one node at a time.
#[derive(Default)]
struct NodeGrouper {
    /// A temporal node and its versions read so far.
    timeline: Option<(NodeId, Versions)>,
}

impl NodeGrouper {
    /// Take the next row. `decode` is given the versions the record joins, a
    /// plain node's none: a reader that charges their list makes the room in
    /// it there.
    fn push<H, E>(
        &mut self,
        held: &mut H,
        (key, value): (&[u8], &[u8]),
        mut decode: impl FnMut(&mut H, &[u8], Option<&mut Versions>) -> Result<NodeRecord, E>,
        visit: &mut NodeVisit<'_, H, E>,
    ) -> Result<(), E> {
        let Some((_, id, valid_from)) = decode_temporal_node_key(key) else {
            self.flush(held, visit)?;
            if let Some((_, id)) = decode_node_key(key) {
                let record = decode(held, value, None)?;
                visit(held, id, NodeRows::Plain(Some(record)))?;
            }
            return Ok(());
        };
        if self.timeline.as_ref().is_some_and(|(node, _)| *node != id) {
            self.flush(held, visit)?;
        }
        let (_, versions) = self.timeline.get_or_insert_with(|| (id, Vec::new()));
        let record = decode(held, value, Some(&mut *versions))?;
        versions.push((valid_from, record));
        Ok(())
    }

    fn flush<H, E>(&mut self, held: &mut H, visit: &mut NodeVisit<'_, H, E>) -> Result<(), E> {
        match self.timeline.take() {
            Some((node, versions)) => visit(held, node, NodeRows::Timeline(versions)),
            None => Ok(()),
        }
    }
}

/// The visitor of [`for_each_rows_batch`]: one batch of nodes with their rows.
pub type RowsVisit<'v> = dyn FnMut(&[(NodeId, NodeRows)]) -> Result<(), FollowError> + 'v;

/// Every node of `shard_id` with its rows, in id order, as `engine` holds
/// them now, handed to `visit` `batch` nodes at a time.
///
/// # Errors
///
/// The scan failed, a row did not decode, or `visit` failed.
pub fn for_each_rows_batch(
    engine: &coordinode_storage::engine::core::StorageEngine,
    shard_id: u16,
    batch: usize,
    visit: &mut RowsVisit<'_>,
) -> Result<(), FollowError> {
    let mut pending: Vec<(NodeId, NodeRows)> = Vec::with_capacity(batch);
    for_each_node_latest(engine, shard_id, &mut |(), id, rows| {
        pending.push((id, rows));
        if pending.len() >= batch {
            visit(&pending)?;
            pending.clear();
        }
        Ok(())
    })?;
    if pending.is_empty() {
        return Ok(());
    }
    visit(&pending)
}

/// Every node of `shard_id` with its rows, in id order, as `engine` holds
/// them now, streamed.
fn for_each_node_latest(
    engine: &coordinode_storage::engine::core::StorageEngine,
    shard_id: u16,
    visit: &mut NodeVisit<'_, (), FollowError>,
) -> Result<(), FollowError> {
    let decode = |(): &mut (), value: &[u8], _: Option<&mut Versions>| {
        NodeRecord::from_msgpack(value)
            .map_err(|e| FollowError::Refused(format!("decode a node record: {e}")))
    };
    let mut grouper = NodeGrouper::default();
    let mut failure = None;
    LocalNodeStore
        .for_each_row_in_shard(engine, shard_id, &mut |key, value| {
            Ok(match grouper.push(&mut (), (key, value), decode, visit) {
                Ok(()) => std::ops::ControlFlow::Continue(()),
                Err(e) => {
                    failure = Some(e);
                    std::ops::ControlFlow::Break(())
                }
            })
        })
        .map_err(|e| FollowError::of_store("scan the node rows", &e))?;
    if let Some(e) = failure {
        return Err(e);
    }
    grouper.flush(&mut (), visit)
}

/// The property whose index a search is about to lock, and the step a test
/// runs there once: the caller has chosen its view, and what lands now is
/// after it.
#[cfg(any(test, feature = "test-hooks"))]
pub type SearchHook = (String, Box<dyn FnOnce() + Send>);

/// The step [`SearchHook`] names, taken by the next search of its property.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_SEARCH: parking_lot::Mutex<Option<SearchHook>> = parking_lot::Mutex::new(None);

/// The step [`SearchHook`] names, taken by the next search of its property
/// once it has taken its indexes and chosen the nodes it reads from the
/// store, before it reads them.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_READ: parking_lot::Mutex<Option<SearchHook>> = parking_lot::Mutex::new(None);

/// Test hook: a step run once when a view that has the property's index is
/// about to read the nodes its transaction wrote since it was taken.
#[cfg(any(test, feature = "test-hooks"))]
pub static BEFORE_OWN_READ: parking_lot::Mutex<Option<SearchHook>> = parking_lot::Mutex::new(None);

#[cfg(any(test, feature = "test-hooks"))]
fn run_hook(hook: &parking_lot::Mutex<Option<SearchHook>>, property: &str) {
    let hook = hook.lock().take_if(|(of, _)| of == property);
    if let Some((_, step)) = hook {
        step();
    }
}

impl TextIndexRegistry {
    /// Create an empty registry with the given base directory for index storage.
    pub fn new(base_dir: impl Into<PathBuf>) -> Self {
        Self {
            indexes: RwLock::new(HashMap::new()),
            definitions: RwLock::new(HashMap::new()),
            base_dir: base_dir.into(),
            coverage: RwLock::new(None),
            revisions: core::sync::atomic::AtomicU64::new(0),
            footprints: Default::default(),
            held_changes: Default::default(),
        }
    }

    /// The changes of what the indexes hold, for a caller waiting for one
    /// to hold an interpretation.
    pub fn held_changes(&self) -> &crate::index::selection::HeldChanges {
        &self.held_changes
    }

    /// The text indexes a change is to be waited for that do not answer
    /// readers of both the carriers in force and those with every published
    /// candidate put in force yet, each as `(label, property)`: `moved` gives
    /// both for a label the change moves and `None` for any other, read from
    /// one catalog state.
    ///
    /// # Errors
    ///
    /// What `moved` fails with.
    pub fn unprepared<E>(
        &self,
        moved: &mut impl FnMut(&str) -> Result<Option<crate::index::selection::BothCarriers>, E>,
    ) -> Result<Vec<(String, String)>, E> {
        let mut unprepared = Vec::new();
        for def in self.definitions() {
            let Some((in_force, candidate)) = moved(&def.label)? else {
                continue;
            };
            for property in &def.properties {
                let held = self.held(&def.label, property).unwrap_or_default();
                if !crate::index::selection::prepared(&held, &in_force, &candidate) {
                    unprepared.push((def.label.clone(), property.clone()));
                }
            }
        }
        Ok(unprepared)
    }

    /// A revision no installation was given before.
    fn next_revision(&self) -> u64 {
        // Never wraps: one per change of an index, far below u64::MAX.
        self.revisions
            .fetch_add(1, core::sync::atomic::Ordering::Relaxed)
            + 1
    }

    /// Charge the index files to `footprints`: the store's owned footprint,
    /// whose limit an index build cannot pass.
    #[must_use]
    pub fn with_footprints(
        mut self,
        footprints: coordinode_storage::engine::footprint::Footprints,
    ) -> Self {
        self.footprints = footprints;
        self
    }

    /// Learn from `coverage` which writes the indexes have not folded, so a
    /// search answers for them itself.
    pub fn set_coverage(&self, coverage: Arc<IndexCoverage>) {
        if let Ok(mut slot) = self.coverage.write() {
            *slot = Some(coverage);
        }
    }

    /// Where searches learn the writes the indexes have not folded, if a
    /// worker maintains them.
    pub fn coverage(&self) -> Option<Arc<IndexCoverage>> {
        self.coverage.read().ok().and_then(|r| r.clone())
    }

    /// The earliest instant at which some held state of a temporal node
    /// stops holding, over every index: the next time a fold is due without a
    /// write.
    pub fn first_end(&self) -> Option<i64> {
        let indexes = self.indexes.read().ok()?;
        indexes
            .values()
            .filter_map(|handle| handle.installed.read().ok()?.validities.first_end())
            .min()
    }

    /// Whether some index's reader is behind its last commit, so its
    /// searches refuse until [`Self::catch_up_lagging`] moves it.
    pub fn any_lagging(&self) -> bool {
        self.indexes.read().is_ok_and(|indexes| {
            indexes.values().any(|handle| {
                handle
                    .installed
                    .read()
                    .is_ok_and(|installed| match &installed.documents {
                        Documents::Index(index) => index.inner().reader_behind(),
                        // Looked at again once the rebuild ended, which moves
                        // the reader itself.
                        Documents::Rebuilding(last) => last.is_err(),
                    })
            })
        })
    }

    /// Move every reader left behind its last commit there: the repair the
    /// worker maintaining the indexes runs, never a search. Returns whether
    /// every one now follows.
    pub fn catch_up_lagging(&self) -> bool {
        let Ok(indexes) = self.indexes.read() else {
            return false;
        };
        let mut all = true;
        for ((label, property), handle) in indexes.iter() {
            let Ok(installed) = handle.installed.read() else {
                all = false;
                continue;
            };
            match &installed.documents {
                Documents::Index(index) => {
                    if let Err(e) = index.catch_up() {
                        tracing::warn!(label, property, error = %e, "text index reader still behind its last commit");
                        all = false;
                    }
                }
                Documents::Rebuilding(last) => all &= last.is_ok(),
            }
        }
        all
    }

    /// The nodes whose held state in the index of `(label, property)` does
    /// not hold at `at`, in no order the caller may rely on.
    pub fn outside(&self, label: &str, property: &str, at: i64) -> Vec<NodeId> {
        let Some(handle) = self.get(label, property) else {
            return Vec::new();
        };
        let Ok(installed) = handle.installed.read() else {
            return Vec::new();
        };
        let outside = installed.validities.outside(at);
        outside.map(NodeId::from_raw).collect()
    }

    /// Apply one batch of changes to the index of `(label, property)` in one
    /// commit: a node with text has its document replaced, a node without is
    /// taken out, and each node's validity is recorded with its document, so
    /// a reader sees both or neither.
    pub fn apply_changes(
        &self,
        label: &str,
        property: &str,
        changes: &[NodeText],
    ) -> Result<(), String> {
        self.change_index((label, property), (None, false), |index, _, validities| {
            let language = index.config().language_property(property);
            let (upserts, removals) = split_changes((property, language), changes);
            index.apply_scoped_changes(&upserts, &removals)?;
            for change in changes {
                validities.set(change.node_id.as_raw(), change.validity);
            }
            Ok(())
        })
        .map(drop)
    }

    /// Write the documents of the nodes `rows` (at valid-time instant `at`)
    /// in the index of `(label, property)` under the interpretations
    /// `choose` picks from the ones the index holds, read under the index's
    /// write lock: the label's carriers its documents are judged by, and the
    /// candidate's when they are kept in scopes. `choose` returning `None`
    /// writes nothing. Returns whether it wrote.
    ///
    /// Judging the documents by what the index holds at the moment they are
    /// written, rather than by a catalog read before, keeps every document
    /// in the interpretations a reader is answered with.
    ///
    /// # Errors
    ///
    /// A failed write; nothing of it is visible then.
    pub fn apply_rows(
        &self,
        (label, property): (&str, &str),
        interner: &FieldInterner,
        (rows, at): (&[(NodeId, NodeRows)], i64),
        guard: Option<u64>,
        choose: impl FnOnce(&Held) -> Option<Judged>,
    ) -> Result<bool, String> {
        let guard = (guard, false);
        let wrote = self.change_index((label, property), guard, |index, held, validities| {
            let Some((carriers, candidate)) = choose(held) else {
                return Ok(false);
            };
            let fields = (property, index.config().language_property(property));
            let mut source = TextSource::new(interner, carriers.as_ref(), fields);
            if let Some(candidate) = candidate.as_ref() {
                source = source.following(candidate.as_ref());
            }
            let changes: Vec<NodeText> = rows
                .iter()
                .map(|(id, rows)| source.at(*id, rows, at))
                .collect();
            let (upserts, removals) = split_changes(fields, &changes);
            index.apply_scoped_changes(&upserts, &removals)?;
            for change in &changes {
                validities.set(change.node_id.as_raw(), change.validity);
            }
            Ok(true)
        })?;
        Ok(wrote.is_some_and(|(wrote, _)| wrote))
    }

    /// Bring the index of `(label, property)` back to one interpretation,
    /// `settled`, in one step under its write lock while its
    /// interpretations are at revision `guard`: the documents of `dropped`
    /// go and the others count as shared (see
    /// [`MultiLanguageTextIndex::settle`]). Returns whether it settled:
    /// not when there is no such index or the revision moved.
    ///
    /// # Errors
    ///
    /// A failed write; the index is left as it was then.
    pub fn settle(
        &self,
        (label, property): (&str, &str),
        dropped: Scope,
        guard: u64,
        settled: Held,
    ) -> Result<bool, String> {
        let guard = (Some(guard), true);
        let done = self.change_index((label, property), guard, |index, held, _| {
            index.settle(dropped)?;
            *held = settled;
            Ok(())
        })?;
        Ok(done.is_some())
    }

    /// The interpretations the documents of the index of `(label, property)`
    /// hold as searches find them; `None` when there is no such index.
    pub fn held(&self, label: &str, property: &str) -> Option<Held> {
        let handle = self.get(label, property)?;
        let installed = handle.installed.read().ok()?;
        Some(installed.held.clone())
    }

    /// [`Self::held`] with its revision, to decide a change of them by: a
    /// step bound to one revision is refused once another changed them, even
    /// back to equal ones. Waits for a rebuild under way, which leaves other
    /// ones: decided by those before it, a second rebuild would follow.
    pub fn held_at(&self, label: &str, property: &str) -> Option<(Held, u64)> {
        let handle = self.get(label, property)?;
        let _changing = handle.changing.lock().ok()?;
        let installed = handle.installed.read().ok()?;
        Some((installed.held.clone(), installed.revision))
    }

    /// Run `step` on the index of `(label, property)` and the
    /// interpretations its documents hold, under the index's write lock, so
    /// a search sees the documents and what they hold change together;
    /// `Ok(None)` when there is no such index.
    pub fn with_index<T>(
        &self,
        label: &str,
        property: &str,
        step: impl FnOnce(&mut MultiLanguageTextIndex, &mut Held) -> Result<T, TextSearchError>,
    ) -> Result<Option<T>, String> {
        Ok(self
            .with_index_at(label, property, None, step)?
            .map(|(outcome, _)| outcome))
    }

    /// [`Self::with_index`] only while the interpretations are at revision
    /// `guard` when given, returning the step's outcome and the revision
    /// after it; `Ok(None)` when there is no such index or the revision
    /// moved.
    pub fn with_index_at<T>(
        &self,
        label: &str,
        property: &str,
        guard: Option<u64>,
        step: impl FnOnce(&mut MultiLanguageTextIndex, &mut Held) -> Result<T, TextSearchError>,
    ) -> Result<Option<(T, u64)>, String> {
        self.change_index((label, property), (guard, false), |index, held, _| {
            step(index, held)
        })
    }

    /// [`Self::with_index_at`] with the intervals the nodes' states hold
    /// over, moving the revision on even when the interpretations end equal
    /// when `rewrites` is set: a step after which no step bound to the
    /// documents before may run.
    fn change_index<T>(
        &self,
        (label, property): (&str, &str),
        (guard, rewrites): (Option<u64>, bool),
        step: impl FnOnce(
            &mut MultiLanguageTextIndex,
            &mut Held,
            &mut Validities,
        ) -> Result<T, TextSearchError>,
    ) -> Result<Option<(T, u64)>, String> {
        let Some(handle) = self.get(label, property) else {
            return Ok(None);
        };
        let poisoned = || poisoned((label, property));
        let _changing = handle.changing.lock().map_err(|_| poisoned())?;
        let mut installed = handle.installed.write().map_err(|_| poisoned())?;
        if guard.is_some_and(|guard| guard != installed.revision) {
            return Ok(None);
        }
        // What the installation holds changes with its documents, under its
        // lock: a step on one dropped or replaced meanwhile changes only it.
        let Installed {
            documents: Documents::Index(index),
            validities,
            held,
            revision,
        } = &mut *installed
        else {
            return Err(poisoned());
        };
        // Changed on a copy: a failed step leaves what it holds as it was.
        let mut after = held.clone();
        let outcome = step(index, &mut after, validities)
            .map_err(|e| format!("text index :{label}({property}): {e}"))?;
        if after != *held || rewrites {
            *held = after;
            *revision = self.next_revision();
            self.held_changes.changed();
        }
        Ok(Some((outcome, *revision)))
    }

    /// Rebuild the index of `(label, property)` from `scan`, the nodes'
    /// texts as the store holds them under the interpretations it returns
    /// with them; how many documents it then holds. `scan` is given the
    /// property a node names the language of its text by, when the index
    /// leaves that to the node.
    ///
    /// Changes of the index wait from before the scan until the rebuilt
    /// contents are committed, so one folded in meanwhile lands after the
    /// rebuild rather than under it: the scan reads every commit applied
    /// before it started, and the worker folds every one after. Searches do
    /// not wait: they answer from the last commit before the rebuild, with
    /// the interpretations and intervals of its documents, until all of it is
    /// replaced in one step. A failed rebuild leaves the index as it was,
    /// unless whether its commit landed is unknown: searches refuse it then.
    ///
    /// # Errors
    ///
    /// The scan or a write failed.
    pub fn rebuild_index(
        &self,
        label: &str,
        property: &str,
        scan: impl FnOnce(Option<&str>) -> Result<(Vec<NodeText>, Held), String>,
    ) -> Result<usize, String> {
        let of = (label, property);
        let Some(handle) = self.get(label, property) else {
            return Ok(0);
        };
        let _changing = handle.changing.lock().map_err(|_| poisoned(of))?;
        let installed = || handle.installed.write().map_err(|_| poisoned(of));
        let mut index = installed()?.take_out(of).ok_or_else(|| poisoned(of))?;
        let rebuilt = scan(index.config().language_property(property))
            .map_err(TextSearchError::IndexCorrupted)
            .and_then(|(scanned, held)| {
                let language = index.config().language_property(property);
                let (documents, _) = split_changes((property, language), &scanned);
                index.replace_all_scoped(&documents)?;
                let mut validities = Validities::default();
                for node in &scanned {
                    validities.set(node.node_id.as_raw(), node.validity);
                }
                Ok((documents.len(), validities, held))
            });
        let mut installed = installed()?;
        // What is replaced is dropped once searches can go on.
        let _last = core::mem::replace(&mut installed.documents, Documents::Index(index));
        let (documents, validities, held) =
            rebuilt.map_err(|e| format!("text index :{label}({property}): {e}"))?;
        let _before = core::mem::replace(&mut installed.validities, validities);
        installed.held = held;
        installed.revision = self.next_revision();
        drop(installed);
        self.held_changes.changed();
        Ok(documents)
    }

    /// How the index of `property` alone reads its text under `config`. The
    /// property is always named, so it is indexed even when it is the one
    /// that names the language of others. An analyzer named for it reads
    /// queries too; otherwise the declared default does, and texts of no
    /// language detected.
    fn config_of(config: &TextIndexConfig, property: &str) -> MultiLangConfig {
        const DETECTED: &str = "auto_detect";
        let named = config.fields.get(property).map(|field| &field.analyzer);
        let named = named.filter(|analyzer| *analyzer != DETECTED);
        let analyzer = named.map_or(DETECTED, String::as_str);
        MultiLangConfig {
            default_language: named.unwrap_or(&config.default_language).clone(),
            field_analyzers: HashMap::from([(property.to_owned(), analyzer.to_owned())]),
            language_override_property: config.language_override_property.clone(),
        }
    }

    /// Register a new text index, creating tantivy directories.
    ///
    /// For multi-field indexes, creates a SEPARATE tantivy index per property
    /// (each with its own per-field analyzer from the config). This is because
    /// tantivy's single-field schema stores one text blob per document —
    /// sharing one index across properties would overwrite on the same node_id.
    ///
    /// Uses interior mutability — safe to call via `&self`.
    ///
    /// Returns whether this call registered it: `false` when the same
    /// generation of the index is registered already, which is then left as
    /// it is. Only the caller that registered it rebuilds it.
    pub fn register(&self, def: IndexDefinition) -> Result<bool, String> {
        let Some(config) = def.text_config.as_ref() else {
            return Err(format!(
                "register called with non-text IndexDefinition: {def}"
            ));
        };

        // Held until the definition is stored: the check and the creation are
        // one step, so two callers registering one new generation (the
        // statement that created it and the follower of applied definitions)
        // cannot both create it. A second creation would empty the directory
        // the first one's rebuild is writing.
        let canonical_key = (def.label.clone(), def.property().to_string());
        let mut defs = self
            .definitions
            .write()
            .map_err(|_| "text index registry lock poisoned".to_string())?;
        if defs
            .get(&canonical_key)
            .is_some_and(|registered| registered.generation == def.generation)
        {
            return Ok(false);
        }

        // Create one tantivy index per indexed property.
        for prop in &def.properties {
            // Per-property subdirectory of the generation:
            // text_idx_{generation}_{prop}. A rebuild into a new generation
            // gets a directory of its own.
            let idx_dir = self
                .base_dir
                .join(format!("text_idx_{}_{prop}", def.generation.as_raw()));
            if let Err(e) = std::fs::create_dir_all(&idx_dir) {
                return Err(format!("failed to create text index directory: {e}"));
            }

            let per_field_config = Self::config_of(config, prop);

            // Every registration is followed by a rebuild from the store (on
            // open, on CREATE TEXT INDEX, after a restore), so the index starts
            // empty and its files need no durability: a crash loses nothing
            // the next rebuild does not restore.
            let text_index = match MultiLanguageTextIndex::create_scratch(
                &idx_dir,
                15_000_000,
                per_field_config.clone(),
                self.footprints.clone(),
            ) {
                Ok(index) => index,
                // An index replaced in this process may still have its files
                // mapped by a reader finishing a search, and Windows refuses
                // to remove a mapped file: the new one starts in a fresh
                // directory beside it instead.
                Err(first) => {
                    let nanos = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_nanos())
                        .unwrap_or_default();
                    let fresh = idx_dir.with_extension(nanos.to_string());
                    MultiLanguageTextIndex::create_scratch(
                        &fresh,
                        15_000_000,
                        per_field_config,
                        self.footprints.clone(),
                    )
                    .map_err(|e| format!("failed to create text index for {prop}: {first}; {e}"))?
                }
            };

            let key = (def.label.clone(), prop.clone());
            // A new index holds no interpretation until it is built, under a
            // revision no other installation had: a step bound to a dropped
            // one is refused rather than mistaken for one on this.
            let installed = Installed {
                documents: Documents::Index(Box::new(text_index)),
                validities: Validities::default(),
                held: Held::default(),
                revision: self.next_revision(),
            };
            if let Ok(mut indexes) = self.indexes.write() {
                let slot = InstalledSlot {
                    changing: Mutex::new(()),
                    installed: RwLock::new(installed),
                };
                indexes.insert(key, Arc::new(slot));
            }
        }

        // Store definition under the first property (canonical key for metadata lookup).
        defs.insert(canonical_key, def);
        self.held_changes.changed();
        Ok(true)
    }

    /// Unregister a text index by label and any one of its properties.
    ///
    /// For multi-field indexes, removes all (label, property) entries.
    pub fn unregister(&self, label: &str, property: &str) {
        let canonical_key = (label.to_string(), property.to_string());

        // Find the definition to get all properties.
        let all_properties: Vec<String> = self
            .definitions
            .read()
            .ok()
            .and_then(|defs| defs.get(&canonical_key).map(|d| d.properties.clone()))
            .unwrap_or_else(|| vec![property.to_string()]);

        if let Ok(mut indexes) = self.indexes.write() {
            for prop in &all_properties {
                indexes.remove(&(label.to_string(), prop.clone()));
            }
        }
        if let Ok(mut defs) = self.definitions.write() {
            defs.remove(&canonical_key);
        }
        self.held_changes.changed();
    }

    /// [`Self::unregister`] the index `id`, whatever it is registered under:
    /// one created since in its place stays.
    pub fn unregister_index(&self, id: IndexId) {
        // Held to the end, as in `register`: no other index takes the place
        // between the look and the removal.
        let Ok(mut defs) = self.definitions.write() else {
            return;
        };
        let Some(key) = defs
            .iter()
            .find(|(_, def)| def.id == id)
            .map(|(key, _)| key.clone())
        else {
            return;
        };
        if let Some(def) = defs.remove(&key)
            && let Ok(mut indexes) = self.indexes.write()
        {
            for prop in &def.properties {
                indexes.remove(&(def.label.clone(), prop.clone()));
            }
        }
        drop(defs);
        self.held_changes.changed();
    }

    /// Get a handle to the text index for a (label, property) pair.
    fn get(&self, label: &str, property: &str) -> Option<TextHandle> {
        let indexes = self.indexes.read().ok()?;
        indexes
            .get(&(label.to_string(), property.to_string()))
            .cloned()
    }

    /// Check if a text index exists for a (label, property).
    pub fn has_index(&self, label: &str, property: &str) -> bool {
        self.indexes
            .read()
            .map(|m| m.contains_key(&(label.to_string(), property.to_string())))
            .unwrap_or(false)
    }

    /// Number of registered text indexes.
    pub fn len(&self) -> usize {
        self.indexes.read().map(|m| m.len()).unwrap_or(0)
    }

    /// Whether the registry is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Collect all registered index definitions (snapshot).
    pub fn definitions(&self) -> Vec<IndexDefinition> {
        self.definitions
            .read()
            .map(|m| m.values().cloned().collect())
            .unwrap_or_default()
    }

    /// Index or update a text document for applicable text indexes on a label.
    ///
    /// Uses `MultiLanguageTextIndex::add_node()` with a single-property map
    /// so that per-field language resolution is applied (explicit analyzer,
    /// per-node override, auto-detect, or default). This ensures tokens
    /// match the query-time tokenization in `search()`/`search_with_language()`.
    pub fn on_text_written(&self, label: &str, node_id: NodeId, property: &str, text: &str) {
        let mut props = HashMap::new();
        props.insert(property.to_string(), text.to_string());
        let written = self.with_index(label, property, |index, _| {
            index.add_node(node_id.as_raw(), &props)
        });
        if let Err(e) = written {
            tracing::warn!(
                label,
                property,
                node_id = node_id.as_raw(),
                "failed to index text: {e}"
            );
        }
    }

    /// Remove a document from applicable text indexes.
    pub fn on_text_deleted(&self, label: &str, node_id: NodeId, property: &str) {
        let deleted = self.with_index(label, property, |index, _| {
            index.delete_document(node_id.as_raw())
        });
        if let Err(e) = deleted {
            tracing::warn!(
                label,
                property,
                node_id = node_id.as_raw(),
                "failed to delete text from index: {e}"
            );
        }
    }

    /// Search the last commit of the text index for a (label, property) pair,
    /// the one before its rebuild while that runs; `None` when there is no
    /// such index or it does not answer.
    pub fn search(
        &self,
        label: &str,
        property: &str,
        query: &str,
        limit: usize,
    ) -> Option<Vec<TextSearchResult>> {
        use coordinode_search::tantivy::multi_lang::TextRequest;
        use coordinode_search::tantivy::pending::{Matches, PendingDocuments};

        let handle = self.get(label, property)?;
        // The lock is let go before the search runs.
        let view = handle.installed.read().ok()?.view((label, property)).ok()?;
        let request = TextRequest::Terms {
            query,
            language: None,
            snippets: false,
        };
        let hits = view
            .find(
                request,
                Matches::Top(limit),
                &PendingDocuments::none(),
                None,
                &mut coordinode_core::budget::Unmetered,
            )
            .ok()?;
        let found = hits.into_iter().map(|hit| TextSearchResult {
            node_id: hit.node_id,
            score: hit.score,
        });
        Some(found.collect())
    }

    /// Get the base directory.
    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }
}

/// What a text index of `(label, property)` holds when it covers the store
/// as it stands now, at valid-time instant `at`: every node of `label` on
/// `shard_id` with its text, and every temporal node of `label` with the
/// interval its state at `at` holds over, text or not; with the
/// interpretation those texts hold, the label's carriers in force. `language`
/// is the property a node names the language of its text by, as
/// [`TextIndexRegistry::rebuild_index`] gives it.
///
/// # Errors
///
/// The scan of the node partition failed or a row did not decode.
pub fn stored_texts(
    engine: &coordinode_storage::engine::core::StorageEngine,
    shard_id: u16,
    interner: &FieldInterner,
    label: &str,
    (property, language): (&str, Option<&str>),
    at: i64,
) -> Result<(Vec<NodeText>, Held), FollowError> {
    let carriers = crate::index::membership::label_carriers(engine, label)
        .map_err(|e| FollowError::of_store("read the label's carriers", &e))?;
    let texts = stored_texts_with(
        engine,
        shard_id,
        TextSource::new(interner, carriers.as_ref(), (property, language)),
        at,
    )?;
    Ok((texts, Held::built(carriers)))
}

/// [`stored_texts`] as `source` reads the nodes: under both interpretations
/// of a change it follows, each document in its scope.
///
/// # Errors
///
/// As [`stored_texts`].
fn stored_texts_with(
    engine: &coordinode_storage::engine::core::StorageEngine,
    shard_id: u16,
    source: TextSource<'_>,
    at: i64,
) -> Result<Vec<NodeText>, FollowError> {
    let mut texts = Vec::new();
    for_each_node_latest(engine, shard_id, &mut |(), id, rows| {
        let held = source.at(id, &rows, at);
        if held.text.is_some() || held.validity != Validity::ALWAYS {
            texts.push(held);
        }
        Ok(())
    })?;
    Ok(texts)
}

/// Documents to hold, by node and in their scopes, and the nodes to take out.
type DocumentChanges = (
    Vec<coordinode_search::tantivy::multi_lang::ScopedUpsert>,
    Vec<u64>,
);

/// `changes` as the documents the index takes for the nodes with text, each
/// with the language its node names by `language`, and the nodes to take out.
fn split_changes(
    (property, language): (&str, Option<&str>),
    changes: &[NodeText],
) -> DocumentChanges {
    let mut upserts = Vec::new();
    let mut removals = Vec::new();
    for change in changes {
        match &change.text {
            Some(text) => {
                let named = language.zip(change.language.as_ref());
                let mut props = HashMap::with_capacity(1 + usize::from(named.is_some()));
                if let Some((name, language)) = named {
                    props.insert(name.to_string(), language.clone());
                }
                props.insert(property.to_string(), text.clone());
                upserts.push((change.node_id.as_raw(), props, change.scope));
            }
            None => removals.push(change.node_id.as_raw()),
        }
    }
    (upserts, removals)
}

impl Default for TextIndexRegistry {
    fn default() -> Self {
        Self::new(std::env::temp_dir().join("coordinode_text_indexes"))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
