//! Multi-language text index with per-document language resolution.
//!
//! `MultiLanguageTextIndex` wraps [`TextIndex`] and provides the 4-level
//! language cascade:
//!
//! 1. **Explicit per-field analyzer** (from index config) — highest priority
//! 2. **Per-node `_language` property** (opt-in override) — mid priority
//! 3. **Auto-detection** (whatlang-rs trigram) — fallback
//! 4. **Index-level default** — lowest priority
//!
//! This enables mixed-language documents in a single tantivy index,
//! where each field value is tokenized with the appropriate language pipeline.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use std::collections::HashSet;

use coordinode_core::budget::{Meter, QueryCharge, Unmetered};
use tantivy::tokenizer::PreTokenizedString;

use super::corpus::Corpus;
use super::pending::{Highlight, Matches, PendingDocuments, ReadDocuments, results_bytes};
use super::tokenize;
use super::view::{self, IndexView};
use super::{Aside, HighlightedResult, Scope, TextIndex, TextSearchError, TextSearchResult};

/// What one write has done so far, so a node it touches twice is counted
/// once and its committed document is read once.
struct Batch {
    /// The committed state the write started from.
    searcher: tantivy::Searcher,
    /// Tokens and scope of the documents this write staged, by node.
    staged: HashMap<u64, (Vec<String>, Scope)>,
    /// Nodes whose committed document this write already removed.
    forgotten: HashSet<u64>,
    /// Every committed document was removed.
    cleared: bool,
}

impl Batch {
    fn new(searcher: tantivy::Searcher) -> Self {
        Self {
            searcher,
            staged: HashMap::new(),
            forgotten: HashSet::new(),
            cleared: false,
        }
    }
}

/// One node's document as a write puts it: its text by property, in a scope.
pub type ScopedUpsert = (u64, HashMap<String, String>, Scope);

/// What a search looks for.
#[derive(Debug, Clone, Copy)]
pub enum TextRequest<'a> {
    /// The terms of `query` tokenized by `language` (the index's default
    /// when `None`), any of them matching, `word*` as a prefix; with
    /// highlighted snippets when `snippets` is set.
    Terms {
        query: &'a str,
        language: Option<&'a str>,
        snippets: bool,
    },
    /// `query` in the query syntax with each term widened to its edit-1
    /// neighbourhood, over the index's stored tokens.
    Fuzzy { query: &'a str, snippets: bool },
}

/// Configuration for a multi-language text index.
#[derive(Debug, Clone)]
pub struct MultiLangConfig {
    /// Default language for the index (lowest-priority fallback).
    /// Used when no other resolution level determines the language.
    pub default_language: String,

    /// Per-field explicit analyzer overrides.
    /// Keys are field names, values are language/analyzer names.
    ///
    /// Example: `{"title_en": "english", "title_ru": "russian", "body": "auto_detect"}`
    pub field_analyzers: HashMap<String, String>,

    /// Name of the node property that overrides the index default.
    /// If a node has this property set (e.g., `_language: "russian"`),
    /// all `auto_detect` fields use that language instead of auto-detection.
    ///
    /// Default: `"_language"`
    pub language_override_property: String,
}

impl Default for MultiLangConfig {
    fn default() -> Self {
        Self {
            default_language: "english".to_string(),
            field_analyzers: HashMap::new(),
            language_override_property: "_language".to_string(),
        }
    }
}

impl MultiLangConfig {
    /// Create a config with a specific default language.
    pub fn with_default_language(language: impl Into<String>) -> Self {
        Self {
            default_language: language.into(),
            ..Default::default()
        }
    }

    /// Add a per-field explicit analyzer.
    pub fn with_field_analyzer(
        mut self,
        field_name: impl Into<String>,
        analyzer: impl Into<String>,
    ) -> Self {
        self.field_analyzers
            .insert(field_name.into(), analyzer.into());
        self
    }

    /// Set the language override property name.
    pub fn with_override_property(mut self, property: impl Into<String>) -> Self {
        self.language_override_property = property.into();
        self
    }

    /// The node property that may name the language of `field`'s text;
    /// `None` when an analyzer named for the field settles it.
    pub fn language_property(&self, field: &str) -> Option<&str> {
        let detected = |analyzer: &String| analyzer == "auto_detect";
        self.field_analyzers
            .get(field)
            .is_none_or(detected)
            .then_some(self.language_override_property.as_str())
    }
}

/// A multi-language text index supporting per-document and per-field
/// language resolution.
///
/// Wraps a single tantivy `TextIndex` where documents may use different
/// tokenizers via `PreTokenizedString`. The language for each field value
/// is resolved through a 4-level cascade.
pub struct MultiLanguageTextIndex {
    inner: TextIndex,
    config: Arc<MultiLangConfig>,
}

impl MultiLanguageTextIndex {
    /// Open or create a multi-language text index.
    ///
    /// The index uses the config's `default_language` for queries through
    /// the standard `search()` method. Per-document language selection
    /// happens at write time via `add_node()`.
    pub fn open_or_create(
        dir: &Path,
        heap_size_bytes: usize,
        config: MultiLangConfig,
    ) -> Result<Self, TextSearchError> {
        // Use "none" as the schema-level tokenizer — actual tokenization
        // is done per-document via PreTokenizedString. The schema tokenizer
        // is only used as fallback for queries without explicit language.
        let inner = TextIndex::open_or_create(dir, heap_size_bytes, Some("none"))?;
        Self::counted(inner, config)
    }

    /// `inner` with its live documents counted.
    fn counted(mut inner: TextIndex, config: MultiLangConfig) -> Result<Self, TextSearchError> {
        let (corpus, aside) = inner.recount()?;
        inner.corpus = Some(corpus);
        inner.aside = aside;
        Ok(Self::over(inner, config))
    }

    fn over(inner: TextIndex, config: MultiLangConfig) -> Self {
        Self {
            inner,
            config: Arc::new(config),
        }
    }

    /// Whether every live document is shared: none is kept apart for one
    /// interpretation of a change.
    pub fn all_shared(&self) -> bool {
        self.inner.aside.retired.docs == 0 && self.inner.aside.gained.docs == 0
    }

    /// Bring the documents back to one interpretation once the change they
    /// are kept apart for ended, in one commit: those of `dropped` go, by
    /// their scope's term, and their statistics, counted apart all along,
    /// leave the corpus; the documents of the other scope stay as they are
    /// and count as shared from then on, as the index moves on to the next
    /// change, whose tags never name them. No document is read or rewritten;
    /// the step costs one pass over the dropped scope's vocabulary to take
    /// its statistics out, under the write lock, and the commit that marks
    /// its documents deleted, linear in that scope's postings of its term.
    ///
    /// # Errors
    ///
    /// A failed write; the index is left as it was then.
    pub fn settle(&mut self, dropped: Scope) -> Result<(), TextSearchError> {
        if dropped == Scope::Shared {
            return Ok(());
        }
        self.write(|index, _| {
            let term = index.inner.read_fields().scope_term(dropped);
            index.inner.writer.delete_term(term);
            if let (Some(corpus), Some(gone)) =
                (index.inner.corpus.as_mut(), index.inner.aside.of(dropped))
            {
                corpus.subtract(gone);
            }
            index.inner.aside = super::Aside::default();
            // Committed with the deletion: a reopen reads the remaining tags
            // under the next change, never the one they were written in. A
            // failed commit puts the epoch back (see `Self::write`).
            index.inner.epoch += 1;
            Ok(true)
        })
    }

    /// The nodes whose live document is in `scope`, ascending.
    ///
    /// # Errors
    ///
    /// A failed read of the index.
    pub fn scope_members(&self, scope: Scope) -> Result<Vec<u64>, TextSearchError> {
        self.inner.scope_members(scope)
    }

    /// Create an empty index at `dir`, replacing whatever it held, with files
    /// written unsynced (see [`TextIndex::create_scratch`]): for an index the
    /// caller rebuilds from its source every time it creates it. Its files are
    /// charged to `footprints`.
    pub fn create_scratch(
        dir: &Path,
        heap_size_bytes: usize,
        config: MultiLangConfig,
        footprints: coordinode_storage::engine::footprint::Footprints,
    ) -> Result<Self, TextSearchError> {
        // Tokenization happens per document via PreTokenizedString, as in
        // `open_or_create`.
        let mut inner = TextIndex::create_scratch(dir, heap_size_bytes, Some("none"), footprints)?;
        inner.corpus = Some(Corpus::default());
        Ok(Self::over(inner, config))
    }

    /// Wrap an existing `TextIndex` with multi-language support.
    ///
    /// Useful for tests and migration from single-language to multi-language.
    /// The wrapped index uses the config's `default_language` for queries.
    /// Its documents were written without their tokens, so it scores with
    /// Tantivy's own statistics.
    pub fn wrap(inner: TextIndex, config: MultiLangConfig) -> Self {
        Self::over(inner, config)
    }

    /// Add a node's text fields to the index.
    ///
    /// `properties` is a map of field_name → text_value for all text fields
    /// that should be indexed. The language for each field is resolved via
    /// the 4-level cascade.
    ///
    /// Only fields listed in the config's `field_analyzers` (or all fields
    /// if `field_analyzers` is empty) are indexed.
    pub fn add_node(
        &mut self,
        node_id: u64,
        properties: &HashMap<String, String>,
    ) -> Result<(), TextSearchError> {
        self.write(|index, batch| index.stage_node(batch, node_id, properties, Scope::Shared))
    }

    /// Add multiple nodes in a single batch commit.
    pub fn add_nodes_batch(
        &mut self,
        nodes: &[(u64, HashMap<String, String>)],
    ) -> Result<(), TextSearchError> {
        self.write(|index, batch| {
            let mut changed = false;
            for (node_id, properties) in nodes {
                changed |= index.stage_node(batch, *node_id, properties, Scope::Shared)?;
            }
            Ok(changed)
        })
    }

    /// Replace the documents of `upserts` and remove those of `removals`, in
    /// one commit: a reader sees all of the changes or none. A node listed in
    /// both ends up as its upsert. A removal of a node the index does not
    /// hold costs no commit, so writes outside the index leave it untouched.
    pub fn apply_changes(
        &mut self,
        upserts: &[(u64, HashMap<String, String>)],
        removals: &[u64],
    ) -> Result<(), TextSearchError> {
        self.write(|index, batch| {
            let mut changed = false;
            for node_id in removals {
                changed |= index.forget(batch, *node_id)?;
            }
            for (node_id, properties) in upserts {
                // A node whose text tokenizes to nothing is left out, as
                // removed.
                changed |= index.stage_node(batch, *node_id, properties, Scope::Shared)?;
            }
            Ok(changed)
        })
    }

    /// [`Self::apply_changes`] with each document put in its own scope.
    ///
    /// # Errors
    ///
    /// A failed write; nothing of it is visible then.
    pub fn apply_scoped_changes(
        &mut self,
        upserts: &[ScopedUpsert],
        removals: &[u64],
    ) -> Result<(), TextSearchError> {
        self.write(|index, batch| {
            let mut changed = false;
            for node_id in removals {
                changed |= index.forget(batch, *node_id)?;
            }
            for (node_id, properties, scope) in upserts {
                changed |= index.stage_node(batch, *node_id, properties, *scope)?;
            }
            Ok(changed)
        })
    }

    /// Run `work`, which stages changes and says whether it staged any, and
    /// commit them. A commit that landed stands, even when the reader could
    /// not follow it at once (see [`TextIndex`]'s reads). A failure before
    /// the commit landed discards everything staged and counts the committed
    /// documents again, so the statistics never describe documents a reader
    /// cannot see. A commit whose outcome cannot be read back leaves the
    /// index refusing every later write, its own and the inner index's
    /// alike, until it is opened again.
    ///
    /// As the writer, it first catches a reader left behind the last commit
    /// up: the staging reads the committed documents.
    fn write(
        &mut self,
        work: impl FnOnce(&mut Self, &mut Batch) -> Result<bool, TextSearchError>,
    ) -> Result<(), TextSearchError> {
        self.inner.writable()?;
        self.inner.catch_up()?;
        let mut batch = Batch::new(self.inner.searcher()?);
        let epoch = self.inner.epoch;
        let outcome = match work(self, &mut batch) {
            Ok(true) => self.publish(),
            Ok(false) => Ok(()),
            Err(e) => Err(e),
        };
        if outcome.is_err() {
            // The committed documents are read under the change the last
            // commit recorded. One whose outcome is unknown is not discarded:
            // the index takes no more writes, and what it serves stays the
            // last commit its reader holds, counted as that.
            self.inner.epoch = epoch;
            let rollback = if matches!(outcome, Err(TextSearchError::CommitUnknown(_))) {
                Ok(())
            } else {
                self.inner.discard_staged()
            };
            // The staging counted documents no reader will see. Count the
            // committed ones again, whatever happened to the writer; if even
            // that read fails, drop the exact statistics so searches use
            // Tantivy's own counts of the committed index instead.
            if self.inner.corpus.is_some() {
                match self.inner.recount() {
                    Ok((corpus, aside)) => {
                        self.inner.corpus = Some(corpus);
                        self.inner.aside = aside;
                    }
                    Err(_) => {
                        self.inner.corpus = None;
                        self.inner.aside = Aside::default();
                    }
                }
            }
            rollback?;
        }
        outcome
    }

    /// Stage the removal of `node_id`'s document; whether there was one.
    fn forget(&mut self, batch: &mut Batch, node_id: u64) -> Result<bool, TextSearchError> {
        let found = if let Some((tokens, scope)) = batch.staged.remove(&node_id) {
            Some((Some(tokens), scope))
        } else if batch.cleared || !batch.forgotten.insert(node_id) {
            None
        } else {
            self.inner
                .read_fields()
                .live_tokens(&batch.searcher, node_id)?
        };
        let Some((tokens, scope)) = found else {
            return Ok(false);
        };
        if let (Some(corpus), Some(tokens)) = (self.inner.corpus.as_mut(), tokens) {
            corpus.remove(&tokens);
            if let Some(scoped) = self.inner.aside.of_mut(scope) {
                scoped.remove(&tokens);
            }
        }
        self.inner.writer.delete_term(tantivy::Term::from_field_u64(
            self.inner.node_id_field,
            node_id,
        ));
        Ok(true)
    }

    /// Whether the index holds a live document of `node_id`.
    pub fn contains(&self, node_id: u64) -> Result<bool, TextSearchError> {
        let term = tantivy::Term::from_field_u64(self.inner.node_id_field, node_id);
        let query = tantivy::query::TermQuery::new(term, tantivy::schema::IndexRecordOption::Basic);
        let live = self
            .inner
            .searcher()?
            .search(&query, &tantivy::collector::Count)?;
        Ok(live > 0)
    }

    /// Replace the whole index with `documents`, in one commit: a document
    /// of a node not listed is gone, and a reader sees the old set or the new
    /// one, never a mix.
    pub fn replace_all(
        &mut self,
        documents: &[(u64, HashMap<String, String>)],
    ) -> Result<(), TextSearchError> {
        self.write(|index, batch| {
            index.clear_staged(batch)?;
            for (node_id, properties) in documents {
                index.stage_node(batch, *node_id, properties, Scope::Shared)?;
            }
            Ok(true)
        })
    }

    /// [`Self::replace_all`] with each document put in its own scope.
    ///
    /// # Errors
    ///
    /// A failed write; the index is left as it was then.
    pub fn replace_all_scoped(
        &mut self,
        documents: &[ScopedUpsert],
    ) -> Result<(), TextSearchError> {
        self.write(|index, batch| {
            index.clear_staged(batch)?;
            for (node_id, properties, scope) in documents {
                index.stage_node(batch, *node_id, properties, *scope)?;
            }
            Ok(true)
        })
    }

    /// Stage the removal of every committed document.
    fn clear_staged(&mut self, batch: &mut Batch) -> Result<(), TextSearchError> {
        self.inner.writer.delete_all_documents()?;
        batch.cleared = true;
        batch.staged.clear();
        if self.inner.corpus.is_some() {
            self.inner.corpus = Some(Corpus::default());
        }
        self.inner.aside = Aside::default();
        Ok(())
    }

    /// Queue `node_id`'s document built from `properties` in place of any
    /// earlier one, or only the removal of that one when there is no text;
    /// whether anything changed. Nothing is visible to readers until
    /// [`Self::publish`].
    fn stage_node(
        &mut self,
        batch: &mut Batch,
        node_id: u64,
        properties: &HashMap<String, String>,
        scope: Scope,
    ) -> Result<bool, TextSearchError> {
        let fields = self.inner.read_fields();
        let built = self
            .config
            .body(properties)
            .map(|body| fields.document(node_id, body, scope));
        let removed = self.forget(batch, node_id)?;
        let Some((doc, tokens)) = built else {
            return Ok(removed);
        };
        self.inner.writer.add_document(doc)?;
        if let Some(corpus) = self.inner.corpus.as_mut() {
            corpus.add(&tokens);
            if let Some(scoped) = self.inner.aside.of_mut(scope) {
                scoped.add(&tokens);
            }
        }
        batch.staged.insert(node_id, (tokens, scope));
        Ok(true)
    }

    /// The last commit with its statistics, to search while the index moves
    /// on: its searches all answer from the documents it holds now, however
    /// many run and whatever is written meanwhile. Costs a few reference
    /// counts, whatever the index holds.
    ///
    /// # Errors
    ///
    /// [`TextSearchError::ReaderBehind`] and
    /// [`TextSearchError::CommitUnknown`] while the index cannot answer.
    pub fn view(&self) -> Result<TextIndexView, TextSearchError> {
        Ok(TextIndexView {
            index: self.inner.view()?,
            config: Arc::clone(&self.config),
        })
    }

    /// Commit the staged changes and make them visible to readers.
    fn publish(&mut self) -> Result<(), TextSearchError> {
        // No birth-time bounds to keep: the documents carry none.
        self.inner.commit_staged()?;
        self.inner.follow_commit();
        Ok(())
    }

    /// Search using the index's default language for query tokenization.
    pub fn search(
        &self,
        query_str: &str,
        limit: usize,
    ) -> Result<Vec<TextSearchResult>, TextSearchError> {
        self.inner
            .search_with_language(query_str, limit, &self.config.default_language)
    }

    /// Search with HTML-highlighted snippets using the index's default language.
    ///
    /// Uses the same language-aware tokenization as `search()` so that stemming
    /// and stopword filtering are consistent between indexing and query time.
    /// This avoids the tokenizer mismatch that occurs when using
    /// `inner().search_with_highlights()` directly (which uses the schema-level
    /// `QueryParser` tokenizer, not the per-language pipeline).
    pub fn search_with_highlights(
        &self,
        query_str: &str,
        limit: usize,
    ) -> Result<Vec<HighlightedResult>, TextSearchError> {
        self.inner.search_with_highlights_and_language(
            query_str,
            limit,
            &self.config.default_language,
        )
    }

    /// Search using a specific language for query tokenization.
    pub fn search_with_language(
        &self,
        query_str: &str,
        limit: usize,
        language: &str,
    ) -> Result<Vec<TextSearchResult>, TextSearchError> {
        self.inner.search_with_language(query_str, limit, language)
    }

    /// Delete a document by node ID.
    pub fn delete_document(&mut self, node_id: u64) -> Result<(), TextSearchError> {
        self.write(|index, batch| index.forget(batch, node_id))
    }

    /// Number of documents in the index.
    ///
    /// # Errors
    ///
    /// [`TextSearchError::ReaderBehind`] while the reader is behind the
    /// last commit.
    pub fn num_docs(&self) -> Result<u64, TextSearchError> {
        self.inner.num_docs()
    }

    /// Every match of `query_str` in `language` (the index's default when
    /// `None`), with its score, all from one commit: what a membership
    /// predicate needs.
    ///
    /// # Errors
    ///
    /// As [`TextIndex::search_all_with_language`].
    pub fn search_all(
        &self,
        query_str: &str,
        language: Option<&str>,
    ) -> Result<Vec<TextSearchResult>, TextSearchError> {
        self.inner
            .search_all_with_language(query_str, language.unwrap_or(&self.config.default_language))
    }

    /// Move a reader left behind its last commit there (see
    /// [`TextIndex::catch_up`]): the owner's repair, never a read's.
    ///
    /// # Errors
    ///
    /// The reader still cannot be moved.
    pub fn catch_up(&self) -> Result<(), TextSearchError> {
        self.inner.catch_up()
    }

    /// Access the underlying `TextIndex`.
    pub fn inner(&self) -> &TextIndex {
        &self.inner
    }

    /// Mutable access to the underlying `TextIndex`.
    pub fn inner_mut(&mut self) -> &mut TextIndex {
        &mut self.inner
    }

    /// Access the configuration.
    pub fn config(&self) -> &MultiLangConfig {
        &self.config
    }
}

/// One commit of a [`MultiLanguageTextIndex`], taken by
/// [`MultiLanguageTextIndex::view`]: what several searches answer from
/// together. It keeps the files of its commit in use until it is dropped. A
/// clone is of the same commit and costs a few reference counts.
#[derive(Clone)]
pub struct TextIndexView {
    index: IndexView,
    config: Arc<MultiLangConfig>,
}

impl std::fmt::Debug for TextIndexView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextIndexView")
            .field("documents", &self.index.searcher.num_docs())
            .field("config", &self.config)
            .finish()
    }
}

impl TextIndexView {
    /// The node property that may name the language of the texts of
    /// `property` (see [`MultiLangConfig::language_property`]).
    pub fn language_property(&self, property: &str) -> Option<&str> {
        self.config.language_property(property)
    }

    /// The nodes' `texts` of `property`, each with the language its node
    /// names for it, tokenized as the index would, for a search to read in
    /// place of the index's own documents of them ([`PendingDocuments`]).
    /// They are taken one at a time, each only read.
    /// `charge`, which holds nothing yet, is raised before each growth of
    /// what the documents and the making of them take, and keeps what they
    /// hold for as long as any clone of them is there.
    ///
    /// # Errors
    ///
    /// [`TextSearchError::Budget`] when `charge` could not be raised, or the
    /// documents could not be made searchable; nothing stays charged.
    pub fn documents<T: AsRef<str>>(
        &self,
        property: &str,
        texts: impl Iterator<Item = (u64, T, Option<T>)>,
        charge: QueryCharge,
    ) -> Result<ReadDocuments, TextSearchError> {
        if !self.config.indexes(property) {
            return Ok(ReadDocuments::default());
        }
        // An empty text makes no document.
        let texts = texts
            .filter(|(_, text, _)| !text.as_ref().is_empty())
            .map(|(id, text, language)| (id, (text, language)));
        self.index
            .documents(texts, charge, |(text, language), memory| {
                let field = core::iter::once((property, text.as_ref()));
                let language = language.as_ref().map(AsRef::as_ref);
                self.config.body_of(field, language, memory)
            })
    }

    /// Run `request` over this view and `pending`, best score first,
    /// reporting the documents it reads and scores to `meter`, which can
    /// stop it. The documents of `exclude`, the scope the search's
    /// interpretation does not hold, are left out before the best matches
    /// are taken and scored against the rest of the corpus.
    ///
    /// # Errors
    ///
    /// A malformed query, a failed read, or the stop `meter` returned.
    ///
    /// Once it returns, `meter` holds the charge of the results alone.
    pub fn find<M: Meter>(
        &self,
        request: TextRequest<'_>,
        matches: Matches,
        pending: &PendingDocuments,
        exclude: Option<Scope>,
        meter: &mut M,
    ) -> Result<Vec<HighlightedResult>, TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let before = meter.held();
        let found = self.search(request, matches, pending, exclude, meter)?;
        meter.settle(before, results_bytes(&found))?;
        Ok(found)
    }

    fn search<M: Meter>(
        &self,
        request: TextRequest<'_>,
        matches: Matches,
        pending: &PendingDocuments,
        exclude: Option<Scope>,
        meter: &mut M,
    ) -> Result<Vec<HighlightedResult>, TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let body = self.index.fields.body;
        match request {
            TextRequest::Terms {
                query,
                language,
                snippets,
            } => {
                let language = language.unwrap_or(&self.config.default_language);
                let highlight = if snippets {
                    Highlight::Query
                } else {
                    Highlight::Off
                };
                match view::language_query(body, query, language, meter)? {
                    Some(query) => self
                        .index
                        .collect(&*query, matches, pending, exclude, highlight, meter),
                    None => Ok(Vec::new()),
                }
            }
            TextRequest::Fuzzy { query, snippets } => {
                let highlight = if snippets {
                    Highlight::Query
                } else {
                    Highlight::Off
                };
                let query =
                    view::parse_query(self.index.searcher.index(), body, query, None, true, meter)?;
                self.index
                    .collect(&*query, matches, pending, exclude, highlight, meter)
            }
        }
    }
}

impl MultiLangConfig {
    /// The text of a document built from `properties`, each field tokenized
    /// by the language the cascade resolves; `None` when there is no text.
    fn body(&self, properties: &HashMap<String, String>) -> Option<PreTokenizedString> {
        // Extract the language override from the node properties (level 2)
        let node_language_override = properties
            .get(&self.language_override_property)
            .map(|s| s.as_str());
        let fields = properties.iter().map(|(k, v)| (k.as_str(), v.as_str()));
        let Ok(body) = self.body_of(fields, node_language_override, &mut Unmetered);
        body
    }

    /// [`Self::body`] of `fields`, by name and value, with what it takes
    /// reserved from `meter` before it is allocated.
    fn body_of<'f, M: Meter>(
        &self,
        fields: impl Iterator<Item = (&'f str, &'f str)>,
        node_language_override: Option<&str>,
        meter: &mut M,
    ) -> Result<Option<PreTokenizedString>, M::Stop> {
        // Concatenate all indexed fields into a single text,
        // resolving language per-field for tokenization
        let mut all_tokens = Vec::new();
        let mut all_text = String::new();

        for (field_name, field_value) in fields {
            if !self.indexes(field_name) {
                continue;
            }

            let language =
                self.resolve_language(field_name, field_value, node_language_override, meter)?;

            let byte_offset = all_text.len();
            let room = byte_offset + 1 + field_value.len();
            if room > all_text.capacity() {
                // The buffer it replaces was reserved when it was taken.
                let room = room.max(2 * all_text.capacity());
                meter.scratch(room as u64)?;
                all_text.reserve_exact(room - byte_offset);
            }
            if !all_text.is_empty() {
                all_text.push(' ');
            }
            // Where this field starts, past the space.
            let text_start = all_text.len();
            all_text.push_str(field_value);

            let earlier = all_tokens.len();
            let mut tokens = tokenize::Tokens::over(all_tokens, meter);
            tokens.add(field_value, language)?;
            all_tokens = tokens.list;
            // Adjust offsets and positions for concatenated text
            for tok in &mut all_tokens[earlier..] {
                tok.offset_from += text_start;
                tok.offset_to += text_start;
                tok.position += earlier;
            }
        }

        if all_tokens.is_empty() && all_text.is_empty() {
            return Ok(None);
        }
        Ok(Some(PreTokenizedString {
            text: all_text,
            tokens: all_tokens,
        }))
    }

    /// Whether the property `name` is text of the document: one the
    /// analyzers name, or, when none are set, any but the one that overrides
    /// the language.
    fn indexes(&self, name: &str) -> bool {
        if self.field_analyzers.is_empty() {
            name != self.language_override_property
        } else {
            self.field_analyzers.contains_key(name)
        }
    }

    /// Resolve language for a field value using the 4-level cascade.
    ///
    /// Resolution order (highest to lowest priority):
    /// 1. Explicit per-field analyzer from config
    /// 2. Per-node `_language` property override
    /// 3. Auto-detection via whatlang-rs (when field or override is "auto_detect")
    /// 4. Index-level default language
    ///
    /// The name is lent, not copied: a node may give one of any length.
    fn resolve_language<'a, M: Meter>(
        &'a self,
        field_name: &str,
        field_value: &str,
        node_language_override: Option<&'a str>,
        meter: &mut M,
    ) -> Result<&'a str, M::Stop> {
        // Level 1: Explicit per-field analyzer; a field set to "auto_detect"
        // falls through to level 2.
        if let Some(field_lang) = self.field_analyzers.get(field_name)
            && field_lang != "auto_detect"
        {
            return Ok(field_lang);
        }

        // Level 2: Per-node language override; an override of "auto_detect"
        // falls through to level 3.
        if let Some(override_lang) = node_language_override
            && override_lang != "auto_detect"
        {
            return Ok(override_lang);
        }

        // Level 3: Auto-detection (whatlang)
        // Only triggered if field or override explicitly requested "auto_detect",
        // OR if no explicit field analyzer was set
        let should_auto_detect = self
            .field_analyzers
            .get(field_name)
            .map(|l| l == "auto_detect")
            .unwrap_or(true); // No explicit field → auto-detect by default

        if should_auto_detect {
            tokenize::reserve_detection(field_value.len(), meter)?;
            if let Some(detected) = crate::lang::detect_language(field_value) {
                return Ok(detected.name);
            }
        }

        // Level 4: Index-level default
        Ok(&self.default_language)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
