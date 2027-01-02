//! Searching an index together with the documents it has not caught up with.
//!
//! An index maintained behind its source holds stale or missing documents for
//! the nodes written since its position. A search leaves the index's
//! documents of those nodes out and runs the same query over a transient
//! segment of their current documents, scored with the index's corpus
//! statistics so the two result sets rank on one scale.

use std::collections::HashMap;
use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, Meter, QueryCharge};
use tantivy::query::{Bm25StatisticsProvider, BooleanQuery, Occur, Query, TermSetQuery};
use tantivy::schema::Field;
use tantivy::schema::document::Value as _;
use tantivy::tokenizer::PreTokenizedString;
use tantivy::{
    IndexBuilder, IndexSettings, ReloadPolicy, Searcher, SingleSegmentIndexWriter, Term,
};

use super::corpus::{Corpus, CorpusChange, map_bytes};
use super::paid::{Building, PaidDirectory, PaidMemory, Preparing};
use super::passage::{self, Marked, PASSAGE};
use super::ranked::{Ranked, RankedView, best_first};
use super::view::{IndexView, ReadFields};
use super::{HighlightedResult, Scope, TextSearchError};

/// Memory budget of the writer that builds a pending segment. It sizes the
/// writer's term table only; the arena grows with the documents.
const PENDING_SEGMENT_BUDGET: usize = 1 << 20;

/// Which of the index's documents a search leaves out.
#[derive(Debug, Clone)]
enum Superseded {
    /// The documents of these nodes, sorted.
    Nodes(Arc<[u64]>),
    /// Every document: the index answers for no node.
    All,
}

/// Documents read from the store, searched as an index of their own beside
/// the one they were made for. A clone shares them, and the memory they hold
/// stays charged to the query until the last is gone.
#[derive(Clone, Default)]
pub struct ReadDocuments {
    segment: Option<Searcher>,
    /// What the documents add to the corpus.
    added: Corpus,
    /// Last, so the charge outlives what it pays for.
    memory: Option<PaidMemory>,
}

impl std::fmt::Debug for ReadDocuments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReadDocuments")
            .field(
                "documents",
                &self.segment.as_ref().map(Searcher::num_docs).unwrap_or(0),
            )
            .field("bytes", &self.memory.as_ref().map_or(0, PaidMemory::bytes))
            .finish()
    }
}

/// The documents a search reads in place of the index's own, for the nodes
/// the index does not answer for.
#[derive(Debug, Clone)]
pub struct PendingDocuments {
    superseded: Superseded,
    /// The documents of the superseded nodes that have text.
    read: ReadDocuments,
    /// Nodes whose documents in the index and in `read` are both replaced,
    /// sorted.
    replaced: Arc<[u64]>,
    replacement: ReadDocuments,
}

impl PendingDocuments {
    /// Nothing pending: the index answers alone.
    pub fn none() -> Self {
        Self::reading(Some(Arc::default()), ReadDocuments::default())
    }

    /// The index's documents of the nodes `superseded` (sorted; every node
    /// when `None`) are left out, and `read` is searched beside it.
    pub fn reading(superseded: Option<Arc<[u64]>>, read: ReadDocuments) -> Self {
        Self {
            superseded: superseded.map_or(Superseded::All, Superseded::Nodes),
            read,
            replaced: Arc::default(),
            replacement: ReadDocuments::default(),
        }
    }

    /// These with the documents of the nodes `replaced` (sorted), wherever
    /// they are, left out for `replacement`.
    #[must_use]
    pub fn replacing(mut self, replaced: Arc<[u64]>, replacement: ReadDocuments) -> Self {
        self.replaced = replaced;
        self.replacement = replacement;
        self
    }
}

/// Which words a search's snippets highlight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Highlight {
    /// No snippets.
    Off,
    /// The words the query asks for: those a prefix or a fuzzy word stands
    /// for, and any other as it is.
    Query,
}

/// How many matches a search keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matches {
    /// The best `n` by score.
    Top(usize),
    /// Every match, as a membership predicate needs.
    All,
}

impl IndexView {
    /// The nodes' `texts` as documents to search beside this view, `body`
    /// making the tokenized body of one or saying it has none. They are taken
    /// one at a time, and `charge`, which holds nothing yet, pays for what
    /// `body` takes, as it reserves it, and for what each document adds,
    /// before it is added. Nothing is made or charged for no texts.
    pub(super) fn documents<T>(
        &self,
        texts: impl Iterator<Item = (u64, T)>,
        charge: QueryCharge,
        body: impl Fn(&T, &mut Preparing<'_>) -> Result<Option<PreTokenizedString>, BudgetStop>,
    ) -> Result<ReadDocuments, TextSearchError> {
        let mut texts = texts.peekable();
        if texts.peek().is_none() {
            return Ok(ReadDocuments::default());
        }
        let memory = PaidMemory::new(charge);
        let failure = |e| memory.failure(e);
        let mut building = Building::begin(&memory)?;
        let files = PaidDirectory::new(memory.clone());
        let mut writer: SingleSegmentIndexWriter = IndexBuilder::new()
            .schema(self.searcher.schema().clone())
            // The same analyzers, for snippets of these documents.
            .tokenizers(self.searcher.index().tokenizers().clone())
            // A segment of a few documents is not worth a thread of its own,
            // nor the copies of its blocks on their way there.
            .settings(IndexSettings {
                docstore_compress_dedicated_thread: false,
                ..IndexSettings::default()
            })
            .single_segment_index_writer(files.clone(), PENDING_SEGMENT_BUDGET)
            .map_err(failure)?;
        let mut added = Corpus::default();
        for (node_id, text) in texts {
            let Some(body) = body(&text, &mut building.preparing(writer.mem_usage()))? else {
                continue;
            };
            // The body has a copy of it.
            drop(text);
            building.before(writer.mem_usage(), &body)?;
            // In the search's own scope: what its interpretation holds of
            // these nodes was read, so none is left out again.
            let (document, tokens) = self.fields.document(node_id, body, Scope::Shared);
            let first_held = added.add(&tokens);
            writer.add_document(document).map_err(failure)?;
            building.added(writer.mem_usage(), added.df.terms(), first_held);
        }
        building.before_files(writer.mem_usage(), added.tokens)?;
        let index = writer.finalize().map_err(failure)?;
        let reader = index
            .reader_builder()
            .reload_policy(ReloadPolicy::Manual)
            .try_into()
            .map_err(failure)?;
        building.finish(files.held())?;
        Ok(ReadDocuments {
            segment: Some(reader.searcher()),
            added,
            memory: Some(memory),
        })
    }

    /// Run `query` over this view and `pending`, best score first (ties by
    /// node id), with snippets highlighting what `highlight` says, reporting
    /// the documents it reads and scores to `meter`, which can stop it. The
    /// index's documents of scope `exclude` are left out of the matches and
    /// of the corpus.
    pub(crate) fn collect<M: Meter>(
        &self,
        query: &dyn Query,
        matches: Matches,
        pending: &PendingDocuments,
        exclude: Option<Scope>,
        highlight: Highlight,
        meter: &mut M,
    ) -> Result<Vec<HighlightedResult>, TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let searcher = &self.searcher;
        // A scope is left out of statistics only the index counts exactly.
        let excluded = match exclude.and_then(|scope| self.aside.of(scope)) {
            Some(_) if self.corpus.is_none() => {
                return Err(TextSearchError::IndexCorrupted(
                    "an index without exact statistics cannot leave a scope out".to_string(),
                ));
            }
            excluded => excluded,
        };
        // One corpus for both sides, so their scores rank on one scale and a
        // term only the pending documents hold still scores there: the
        // index's live documents, less the excluded scope's, less the
        // superseded ones as this same searcher holds them (those of the
        // excluded scope are out already), plus the pending ones.
        // Those replaced are taken from wherever they are counted: out of
        // the index's unless superseded there already, and out of the read.
        let mut taken = TakenOut::new(self.fields);
        if let (Some(_), Superseded::Nodes(nodes)) = (&self.corpus, &pending.superseded) {
            let replaced = pending
                .replaced
                .iter()
                .filter(|id| nodes.binary_search(id).is_err());
            for node_id in nodes.iter().chain(replaced) {
                taken.take_out(searcher, *node_id, exclude, meter)?;
            }
        }
        if let Some(read) = &pending.read.segment {
            for node_id in pending.replaced.iter() {
                taken.take_out(read, *node_id, None, meter)?;
            }
        }
        let base = match (&pending.superseded, &self.corpus) {
            (Superseded::All, _) => Base::Nothing,
            (_, Some(corpus)) => Base::Exact(corpus),
            (_, None) => Base::Index(searcher),
        };
        let statistics = CorpusStatistics {
            base,
            searcher,
            body: self.fields.body,
            added: [&pending.read.added, &pending.replacement.added],
            removed: &taken,
            excluded: match pending.superseded {
                // Nothing of the index is counted.
                Superseded::All => None,
                _ => excluded,
            },
        };
        // What is left out only filters: it is never scored. A scored clause
        // would weigh its own term against the corpus above, which no longer
        // counts the documents that term matches (the scope is excluded from
        // it), and BM25 refuses a term held by more documents than the corpus.
        let unscored = |query: Box<dyn Query>| -> Box<dyn Query> {
            Box::new(tantivy::query::ConstScoreQuery::new(query, 0.0))
        };
        let without = |nodes: &[u64]| -> Option<(Occur, Box<dyn Query>)> {
            let terms = nodes
                .iter()
                .map(|id| Term::from_field_u64(self.fields.node_id, *id));
            (!nodes.is_empty())
                .then(|| (Occur::MustNot, unscored(Box::new(TermSetQuery::new(terms)))))
        };
        let current = |left_out: Vec<(Occur, Box<dyn Query>)>| -> Box<dyn Query> {
            if left_out.is_empty() {
                return query.box_clone();
            }
            let mut clauses = vec![(Occur::Must, query.box_clone())];
            clauses.extend(left_out);
            Box::new(BooleanQuery::new(clauses))
        };
        let mut left_out: Vec<(Occur, Box<dyn Query>)> = Vec::new();
        if let Some(scope) = exclude.filter(|s| *s != Scope::Shared) {
            let term = self.fields.scope_term(scope);
            left_out.push((
                Occur::MustNot,
                unscored(Box::new(tantivy::query::TermQuery::new(
                    term,
                    tantivy::schema::IndexRecordOption::Basic,
                ))),
            ));
        }
        let mut hits = match &pending.superseded {
            Superseded::All => Vec::new(),
            Superseded::Nodes(nodes) => {
                left_out.extend(without(nodes));
                left_out.extend(without(&pending.replaced));
                let current = current(left_out);
                self.hits(searcher, &*current, matches, &statistics, highlight, meter)?
            }
        };
        if let Some(read) = &pending.read.segment {
            let current = current(without(&pending.replaced).into_iter().collect());
            let more = self.hits(read, &*current, matches, &statistics, highlight, meter)?;
            join(&mut hits, more, meter)?;
        }
        if let Some(own) = &pending.replacement.segment {
            let more = self.hits(own, query, matches, &statistics, highlight, meter)?;
            join(&mut hits, more, meter)?;
        }
        if pending.read.segment.is_some() || pending.replacement.segment.is_some() {
            // Each side holds its own best, so the best of all are here.
            hits.sort_unstable_by(|a, b| best_first((a.score, a.node_id), (b.score, b.node_id)));
            if let Matches::Top(n) = matches {
                hits.truncate(n);
            }
        }
        Ok(hits)
    }

    /// The matches of `query` in `searcher`, scored with `statistics`, each
    /// document read and scored reported to `meter`, which keeps the charge
    /// of the matches alone.
    fn hits<M: Meter>(
        &self,
        searcher: &Searcher,
        query: &dyn Query,
        matches: Matches,
        statistics: &CorpusStatistics<'_>,
        highlight: Highlight,
        meter: &mut M,
    ) -> Result<Vec<HighlightedResult>, TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let before = meter.held();
        let hits = self.found(searcher, query, matches, statistics, highlight, meter)?;
        meter.settle(before, results_bytes(&hits))?;
        Ok(hits)
    }

    fn found<M: Meter>(
        &self,
        searcher: &Searcher,
        query: &dyn Query,
        matches: Matches,
        statistics: &CorpusStatistics<'_>,
        highlight: Highlight,
        meter: &mut M,
    ) -> Result<Vec<HighlightedResult>, TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let before = meter.held();
        let found = self
            .fields
            .ranked_view(searcher, statistics, None)
            .matches(query, matches, meter)?;
        // What finding them took is gone.
        meter.settle(
            before,
            (found.capacity() * core::mem::size_of::<Ranked>()) as u64,
        )?;
        meter.scratch((found.len() * core::mem::size_of::<HighlightedResult>()) as u64)?;
        let mut hits: Vec<HighlightedResult> = found
            .iter()
            .map(|hit| HighlightedResult {
                node_id: hit.node_id,
                score: hit.score,
                snippet_html: String::new(),
            })
            .collect();
        if highlight == Highlight::Off {
            return Ok(hits);
        }
        let body = self.fields.body;
        let mut marked = Marked::of_query(searcher, body, query, meter)?;
        // For documents written without the words they were indexed with: the
        // field's own analyzer made them.
        let mut analyzer = None;
        // Only the matches kept are read, for their snippets, one at a time:
        // of each its passage alone stays.
        let (before, marks) = (meter.held(), marked.paid());
        let mut kept = 0;
        for (hit, found) in hits.iter_mut().zip(&found) {
            meter.work(1)?;
            meter.scratch(PASSAGE)?;
            let doc = self
                .fields
                .stored_document(searcher, found.address, meter)?;
            if let Some(text) = doc.get_first(body).and_then(|value| value.as_str()) {
                hit.snippet_html = match self.fields.stored_words(&doc) {
                    Some(words) => passage::of_stored(&mut marked, words, text, meter)?,
                    None => {
                        let analyzer = match &mut analyzer {
                            Some(made) => made,
                            none => none.insert(searcher.index().tokenizer_for_field(body)?),
                        };
                        passage::of_analyzed(&mut marked, analyzer, text, meter)?
                    }
                };
                kept += hit.snippet_html.capacity() as u64;
            }
            drop(doc);
            meter.settle(before, kept + marked.paid() - marks)?;
        }
        Ok(hits)
    }
}

impl ReadFields {
    /// The documents of `searcher`, one of the index's or of its pending
    /// segments, scored with `statistics`, without those born after
    /// `born_by`.
    pub(super) fn ranked_view<'a>(
        &self,
        searcher: &'a Searcher,
        statistics: &'a dyn Bm25StatisticsProvider,
        born_by: Option<u64>,
    ) -> RankedView<'a> {
        RankedView {
            searcher,
            statistics,
            body: self.body,
            born_by,
        }
    }
}

/// What `hits` hold, for the meter that pays for them.
pub(super) fn results_bytes(hits: &Vec<HighlightedResult>) -> u64 {
    let snippets: usize = hits.iter().map(|hit| hit.snippet_html.capacity()).sum();
    (hits.capacity() * core::mem::size_of::<HighlightedResult>() + snippets) as u64
}

/// Append `more` to `hits`, the longer list paid before it is made.
fn join<M: Meter>(
    hits: &mut Vec<HighlightedResult>,
    more: Vec<HighlightedResult>,
    meter: &mut M,
) -> Result<(), M::Stop> {
    if hits.is_empty() {
        *hits = more;
        return Ok(());
    }
    let joined = hits.len() + more.len();
    if joined > hits.capacity() {
        meter.scratch((joined * core::mem::size_of::<HighlightedResult>()) as u64)?;
        hits.reserve_exact(more.len());
    }
    hits.extend(more);
    Ok(())
}

/// The documents a search reads anew, counted to be taken out of the corpus it
/// scores against, with what the counts take of the search's memory.
struct TakenOut {
    fields: ReadFields,
    docs: u64,
    tokens: u64,
    terms: HashMap<String, Holders>,
    /// Bytes reserved for the table of `terms`.
    table: u64,
    /// Bytes reserved for the text of `terms`, and how many are left.
    text: u64,
    room: u64,
}

/// How many of the documents counted hold a term.
struct Holders {
    docs: u64,
    /// The last of them, by its place among those counted: a term repeated
    /// in it is not counted again.
    last: u64,
}

impl TakenOut {
    fn new(fields: ReadFields) -> Self {
        Self {
            fields,
            docs: 0,
            tokens: 0,
            terms: HashMap::new(),
            table: 0,
            text: 0,
            room: 0,
        }
    }

    /// How many of the documents counted hold `term`.
    fn count(&self, term: &str) -> u64 {
        self.terms.get(term).map_or(0, |held| held.docs)
    }

    /// Count `node_id`'s document in `searcher`, unless it is of the scope
    /// `exclude`, which is counted apart. Its words are read once, from where
    /// they are stored, each a unit of the meter's work; only a term new to
    /// the counts is copied.
    fn take_out<M: Meter>(
        &mut self,
        searcher: &Searcher,
        node_id: u64,
        exclude: Option<Scope>,
        meter: &mut M,
    ) -> Result<(), TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        meter.work(1)?;
        let (held, counts) = (meter.held(), self.table + self.text);
        if let Some((document, scope)) = self.fields.paid_live_document(searcher, node_id, meter)?
            && Some(scope) != exclude.filter(|s| *s != Scope::Shared)
            && let Some(words) = self.fields.stored_words(&document)
        {
            self.docs += 1;
            for word in words {
                meter.work(1)?;
                let (word, _) = word?;
                self.tokens += 1;
                if let Some(holders) = self.terms.get_mut(word) {
                    if holders.last != self.docs {
                        holders.docs += 1;
                        holders.last = self.docs;
                    }
                    continue;
                }
                self.make_room(word.len() as u64, meter)?;
                let first = Holders {
                    docs: 1,
                    last: self.docs,
                };
                self.terms.insert(word.to_owned(), first);
            }
        }
        // The document is gone, what it added to the counts stays.
        meter.settle(held, self.table + self.text - counts)?;
        Ok(())
    }

    /// Reserve what one more term of `len` bytes takes: its text by the
    /// portion, so a word is not a change of the budget each, and the larger
    /// table beside the one it replaces when that is full.
    fn make_room<M: Meter>(&mut self, len: u64, meter: &mut M) -> Result<(), M::Stop> {
        const PORTION: u64 = 4 << 10;
        if self.room < len {
            let more = len.max(PORTION);
            meter.scratch(more)?;
            self.text += more;
            self.room += more;
        }
        self.room -= len;
        if self.terms.len() == self.terms.capacity() {
            let larger = map_bytes::<(String, Holders)>(self.terms.len() + 1);
            let held = meter.held();
            meter.scratch(larger)?;
            self.terms.reserve(1);
            meter.settle(held, larger - self.table)?;
            self.table = larger;
        }
        Ok(())
    }
}

/// What a search's corpus starts from before the pending documents change it.
enum Base<'a> {
    /// The index's exact live-document statistics.
    Exact(&'a Corpus),
    /// Tantivy's own counts, for an index that does not keep exact ones.
    Index(&'a Searcher),
    /// Nothing: the index answers for no node.
    Nothing,
}

/// The corpus a search scores against: the base, less the superseded
/// documents the index holds, plus the pending ones.
struct CorpusStatistics<'a> {
    base: Base<'a>,
    /// The index's searcher, for fields other than the body.
    searcher: &'a Searcher,
    body: Field,
    /// The documents read and those replacing some of them.
    added: [&'a Corpus; 2],
    removed: &'a TakenOut,
    /// The documents of the scope the search leaves out, counted apart.
    excluded: Option<&'a Corpus>,
}

impl CorpusStatistics<'_> {
    fn added(&self, count: impl Fn(&Corpus) -> u64) -> u64 {
        self.added.into_iter().map(count).sum()
    }

    fn combine(&self, base: u64, added: u64, removed: u64) -> tantivy::Result<u64> {
        CorpusChange::apply(base, added, removed).ok_or_else(|| {
            tantivy::TantivyError::InternalError(
                "corpus statistics went below zero: the superseded documents are not \
                 in the counted corpus"
                    .to_string(),
            )
        })
    }
}

impl Bm25StatisticsProvider for CorpusStatistics<'_> {
    fn total_num_tokens(&self, field: Field) -> tantivy::Result<u64> {
        if field != self.body {
            return self.searcher.total_num_tokens(field);
        }
        let base = match self.base {
            Base::Exact(corpus) => corpus.tokens,
            Base::Index(searcher) => searcher.total_num_tokens(field)?,
            Base::Nothing => 0,
        };
        let excluded = self.excluded.map_or(0, |c| c.tokens);
        let added = self.added(|corpus| corpus.tokens);
        self.combine(base, added, self.removed.tokens + excluded)
    }

    fn total_num_docs(&self) -> tantivy::Result<u64> {
        let base = match self.base {
            Base::Exact(corpus) => corpus.docs,
            Base::Index(searcher) => Bm25StatisticsProvider::total_num_docs(searcher)?,
            Base::Nothing => 0,
        };
        let excluded = self.excluded.map_or(0, |c| c.docs);
        let added = self.added(|corpus| corpus.docs);
        self.combine(base, added, self.removed.docs + excluded)
    }

    fn doc_freq(&self, term: &Term) -> tantivy::Result<u64> {
        if term.field() != self.body {
            return self.searcher.doc_freq(term);
        }
        let value = term.value();
        let Some(text) = value.as_str() else {
            return self.searcher.doc_freq(term);
        };
        let count = |corpus: &Corpus| corpus.df.count(text);
        let base = match self.base {
            Base::Exact(corpus) => count(corpus),
            Base::Index(searcher) => searcher.doc_freq(term)?,
            Base::Nothing => 0,
        };
        let excluded = self.excluded.map_or(0, count);
        self.combine(base, self.added(count), self.removed.count(text) + excluded)
    }
}
