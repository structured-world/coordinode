//! A word of a query that stands for many words of the index: those starting
//! with a prefix, or those within a few edits of a fuzzy word.
//!
//! Tantivy's own queries for them look the words up and read all their
//! postings inside one call that makes a scorer, where no meter reaches. An
//! [`Expansion`] is looked up in a segment by [`ExpandedQuery::look_up`],
//! which reports every step to a meter, before the segment's scorer is made
//! of what was found.

use core::cell::RefCell;
use core::fmt;
use std::sync::Arc;

use coordinode_core::budget::Meter;
use parking_lot::Mutex;
use tantivy::index::InvertedIndexReader;
use tantivy::postings::{BlockSegmentPostings, TermInfo};
use tantivy::query::{
    AllQuery, BitSetDocSet, BooleanQuery, BoostQuery, ConstScorer, EmptyQuery, EnableScoring,
    Explanation, Occur, PhraseQuery, Query, QueryParser, QueryParserError, Scorer, TermQuery,
    Weight,
};
use tantivy::query_grammar::{self, Delimiter, UserInputAst, UserInputLeaf, UserInputLiteral};
use tantivy::schema::{Field, IndexRecordOption};
use tantivy::{BitSet, DocId, DocSet as _, Score, SegmentReader, TantivyError, Term};
use tantivy_fst::Automaton;

use super::near::Near;
use super::{TextSearchError, prefix_successor, query_syntax};

/// Which words of the index a word of a query stands for.
#[derive(Debug, Clone)]
enum Words {
    /// Every word starting with this.
    StartingWith(String),
    /// Every word a few edits from one.
    Near(Near),
}

/// The documents holding any of the words one word of a query stands for,
/// each scoring the same. No number of words cuts it short.
#[derive(Clone)]
pub(super) struct Expansion {
    field: Field,
    words: Words,
    score: Score,
    /// The matches in the segment looked up last, until its scorer takes
    /// them. Shared by the clones of one query, which one search runs.
    found: Arc<Mutex<Option<BitSet>>>,
}

impl fmt::Debug for Expansion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Expansion")
            .field("field", &self.field)
            .field("words", &self.words)
            .field("score", &self.score)
            .finish_non_exhaustive()
    }
}

impl Expansion {
    /// The words of `field` starting with `prefix`.
    pub(super) fn starting_with(field: Field, prefix: &str, score: Score) -> Self {
        Self::of(field, Words::StartingWith(prefix.to_owned()), score)
    }

    /// The words of `field` at most `edits` edits from `word`.
    pub(super) fn near(field: Field, word: &str, edits: u8, score: Score) -> Self {
        Self::of(field, Words::Near(Near::new(word, edits)), score)
    }

    /// Whether `word` is one of the words it stands for.
    pub(super) fn stands_for(&self, word: &str) -> bool {
        match &self.words {
            Words::StartingWith(prefix) => word.starts_with(prefix.as_str()),
            Words::Near(near) => near.accepts(word),
        }
    }

    fn of(field: Field, words: Words, score: Score) -> Self {
        Self {
            field,
            words,
            score,
            found: Arc::new(Mutex::new(None)),
        }
    }
}

impl Query for Expansion {
    fn weight(&self, _: EnableScoring<'_>) -> tantivy::Result<Box<dyn Weight>> {
        Ok(Box::new(ExpansionWeight {
            score: self.score,
            found: Arc::clone(&self.found),
        }))
    }
}

struct ExpansionWeight {
    score: Score,
    found: Arc<Mutex<Option<BitSet>>>,
}

impl Weight for ExpansionWeight {
    fn scorer(&self, _: &SegmentReader, boost: Score) -> tantivy::Result<Box<dyn Scorer>> {
        let found = self.found.lock().take().ok_or_else(|| {
            TantivyError::InternalError(
                "a segment was scored before its words were looked up".into(),
            )
        })?;
        let found = BitSetDocSet::from(found);
        Ok(Box::new(ConstScorer::new(found, boost * self.score)))
    }

    fn explain(&self, reader: &SegmentReader, doc: DocId) -> tantivy::Result<Explanation> {
        let mut scorer = self.scorer(reader, 1.0)?;
        if scorer.doc() <= doc && scorer.seek(doc) == doc {
            return Ok(Explanation::new("Expansion", scorer.score()));
        }
        Err(TantivyError::InvalidArgument(format!(
            "document {doc} does not match"
        )))
    }
}

/// How a text in the library's syntax is read, with what its own parser does
/// not do: a `word*` stands for the words starting with it, and, when `fuzzy`,
/// every other single word outside quotes for the words one edit away; and
/// `NOT` means what it does in the text query language (see
/// [`query_syntax`]): it excludes from the group it stands in, where the
/// parser's query of it matches nothing, and a text that begins with it and
/// only excludes matches every other document. The matches and scores are
/// else those of the parser's own query.
///
/// The parser's query hides what a weight applies to and whether a word was
/// quoted, so the query is put together here from the parts of the text, each
/// weight multiplied into the parts it applies to.
pub(super) struct Reading<'a, M: Meter> {
    pub(super) parser: &'a QueryParser,
    pub(super) field: Field,
    pub(super) fuzzy: bool,
    /// Told of every part, for a text of many.
    pub(super) meter: &'a mut M,
}

/// One part of a text put together.
struct Part {
    /// `None` when it holds no word, or excludes and asks for nothing.
    query: Option<Box<dyn Query>>,
    /// What a group of exclusions alone excludes. Such a group matches
    /// nothing by itself: what it excludes is left out of the group around it.
    excluded: Vec<Box<dyn Query>>,
    /// Nothing in it asks for a document, as in `NOT a`: the parser refuses
    /// a whole text like that.
    excludes_only: bool,
    /// It has no parts at all, not even excluded ones or ones without a word.
    /// The parser lets a text like that match nothing.
    empty: bool,
}

impl<M: Meter> Reading<'_, M>
where
    TextSearchError: From<M::Stop>,
{
    /// The query of `text`, its score multiplied by `weight`.
    ///
    /// # Errors
    ///
    /// What the parser refuses, or the stop of the meter.
    pub(super) fn query(
        mut self,
        text: &str,
        weight: Score,
    ) -> Result<Box<dyn Query>, TextSearchError> {
        let parts = query_grammar::parse_query(text)
            .map_err(|_| QueryParserError::SyntaxError(text.to_owned()))?;
        let whole = self.put_together(parts, weight)?;
        // `-a` alone is refused as the parser refuses it; the parts of
        // `NOT a` are the same, so the text tells them apart.
        if whole.excludes_only && !whole.empty && !begins_with_not(text) {
            return Err(QueryParserError::AllButQueryForbidden.into());
        }
        Ok(match whole.query {
            Some(query) => query,
            None if whole.excluded.is_empty() => Box::new(EmptyQuery),
            None => {
                let excluded = Box::new(BooleanQuery::union(whole.excluded));
                query_syntax::all_but(excluded, (weight != 1.0).then_some(weight))
            }
        })
    }

    fn put_together(
        &mut self,
        parts: UserInputAst,
        weight: Score,
    ) -> Result<Part, TextSearchError> {
        match parts {
            UserInputAst::Boost(parts, by) => {
                let by = by.into_inner() as Score;
                let mut part = self.put_together(*parts, weight * by)?;
                // The parser drops a weight of one, and sees an empty part
                // only without a weight around it.
                part.empty &= (by - 1.0).abs() < Score::EPSILON;
                Ok(part)
            }
            UserInputAst::Leaf(leaf) => {
                self.meter.work(1)?;
                let query = self.leaf(leaf, weight)?;
                let empty = query.is_none();
                Ok(Part {
                    query,
                    excluded: Vec::new(),
                    excludes_only: empty,
                    empty,
                })
            }
            UserInputAst::Clause(parts) => {
                let empty = parts.is_empty();
                let mut excludes_only = true;
                let mut clauses: Vec<(Occur, Box<dyn Query>)> = Vec::with_capacity(parts.len());
                for (occur, part) in parts {
                    let occur = occur.unwrap_or(Occur::Should);
                    let part = self.put_together(part, weight)?;
                    excludes_only &= occur == Occur::MustNot || part.excludes_only;
                    clauses.extend(part.query.map(|query| (occur, query)));
                    if part.excluded.is_empty() {
                        continue;
                    }
                    match occur {
                        Occur::Must | Occur::Should => {
                            let excluded = part.excluded.into_iter();
                            clauses.extend(excluded.map(|query| (Occur::MustNot, query)));
                        }
                        // To exclude what excludes is to ask for it.
                        Occur::MustNot => {
                            let any = BooleanQuery::union(part.excluded);
                            clauses.push((Occur::Must, Box::new(any)));
                        }
                    }
                }
                let mut part = Part {
                    query: None,
                    excluded: Vec::new(),
                    excludes_only,
                    empty,
                };
                if clauses.iter().all(|(occur, _)| *occur == Occur::MustNot) {
                    part.excluded = clauses.into_iter().map(|(_, query)| query).collect();
                } else {
                    part.query = Some(Box::new(BooleanQuery::new(clauses)));
                }
                Ok(part)
            }
        }
    }

    /// The query of one word, phrase or other single condition; `None` when
    /// the analyzer leaves no word of it. An unquoted part the analyzer reads
    /// as several words is a phrase of them, looked up as they are.
    fn leaf(
        &self,
        leaf: Box<UserInputLeaf>,
        weight: Score,
    ) -> Result<Option<Box<dyn Query>>, QueryParserError> {
        let bare = match &*leaf {
            UserInputLeaf::Literal(literal) => literal.delimiter == Delimiter::None,
            _ => false,
        };
        if let UserInputLeaf::Literal(literal) = &*leaf
            && let Some(stem) = prefix_stem(literal)
        {
            // The index holds its words lowercase.
            let stem = stem.to_lowercase();
            return Ok(Some(Box::new(Expansion::starting_with(
                self.field, &stem, weight,
            ))));
        }
        let query = self
            .parser
            .build_query_from_user_input_ast(UserInputAst::Leaf(leaf))?;
        if query.is::<EmptyQuery>() {
            return Ok(None);
        }
        if self.fuzzy
            && bare
            && let Some(query) = query.downcast_ref::<TermQuery>()
            && query.term().field() == self.field
            && let Some(word) = query.term().value().as_str()
        {
            return Ok(Some(Box::new(Expansion::near(self.field, word, 1, weight))));
        }
        if weight == 1.0 {
            return Ok(Some(query));
        }
        Ok(Some(Box::new(BoostQuery::new(query, weight))))
    }
}

/// Whether the first word of `text`, in any groups, is the operator `NOT`.
fn begins_with_not(text: &str) -> bool {
    text.trim_start_matches(|c: char| c.is_whitespace() || c == '(')
        .strip_prefix("NOT")
        .is_some_and(|rest| rest.starts_with(char::is_whitespace))
}

/// The beginning `literal` asks for, when it is an unquoted `word*` of the
/// field searched.
fn prefix_stem(literal: &UserInputLiteral) -> Option<&str> {
    let stem = literal.phrase.strip_suffix('*')?;
    let plain = literal.delimiter == Delimiter::None
        && literal.field_name.is_none()
        && !stem.is_empty()
        && stem.chars().all(|c| c.is_alphanumeric() || c == '_');
    plain.then_some(stem)
}

/// What a query asks for a word by.
pub(super) enum Asked<'q> {
    /// This very word.
    Term(&'q Term),
    /// Any of the words this one stands for.
    Expansion(&'q Expansion),
}

/// Tell `visit` of every word of `query` but those it excludes.
pub(super) fn asked<'q>(query: &'q dyn Query, visit: &mut dyn FnMut(Asked<'q>)) {
    if let Some(group) = query.downcast_ref::<BooleanQuery>() {
        for (occur, clause) in group.clauses() {
            if *occur != Occur::MustNot {
                asked(&**clause, visit);
            }
        }
    } else if let Some(expansion) = query.downcast_ref::<Expansion>() {
        visit(Asked::Expansion(expansion));
    } else {
        query.query_terms(&mut |term, _| visit(Asked::Term(term)));
    }
}

/// What has to be looked up in a segment, or paid for, before a query's
/// scorer over it is made.
pub(super) struct ExpandedQuery<'q> {
    expansions: Vec<&'q Expansion>,
    /// What running the query takes beside those bitsets and what it finds.
    takes: u64,
    /// The clauses that show nothing of themselves: each may hold a bitset
    /// of the segment while its scorer runs.
    opaque: u64,
    /// What the meter was told of the bitsets: those of the segment that
    /// needs the most. A segment's are gone before the next one's are made.
    paid: u64,
}

impl<'q> ExpandedQuery<'q> {
    /// What any search takes: the reader of a dictionary and of its postings.
    const SEARCH: u64 = 8 << 10;
    /// A group of clauses: the window of documents their union is taken in.
    const GROUP: u64 = 20 << 10;
    /// A word: the table its weight is made with, and the buffers of its
    /// postings twice, since the library moves them.
    const TERM: u64 = 6 << 10;
    /// A word of a phrase, which reads the positions of its postings too.
    const PHRASE_TERM: u64 = 10 << 10;
    /// A word that stands for many: its weight and its scorer.
    const EXPANSION: u64 = 512;

    pub(super) fn of(query: &'q dyn Query) -> Self {
        let mut expanded = Self {
            expansions: Vec::new(),
            takes: Self::SEARCH,
            opaque: 0,
            paid: 0,
        };
        expanded.take(query);
        expanded
    }

    /// Pay for the weights and the scorers of the query before the first of
    /// them is made. The scorers of a segment are gone before the next one's.
    pub(super) fn pay<M: Meter>(&self, meter: &mut M) -> Result<(), M::Stop> {
        meter.scratch(self.takes)
    }

    fn take(&mut self, query: &'q dyn Query) {
        if let Some(group) = query.downcast_ref::<BooleanQuery>() {
            self.takes += Self::GROUP;
            for (_, clause) in group.clauses() {
                self.take(&**clause);
            }
        } else if let Some(expansion) = query.downcast_ref::<Expansion>() {
            self.takes += Self::EXPANSION;
            self.expansions.push(expansion);
        } else if query.is::<TermQuery>() || query.is::<PhraseQuery>() || query.is::<BoostQuery>() {
            query.query_terms(&mut |_, positions| {
                self.takes += if positions {
                    Self::PHRASE_TERM
                } else {
                    Self::TERM
                };
            });
            // What is weighed may be a range or a set.
            self.opaque += u64::from(query.is::<BoostQuery>());
        } else if !(query.is::<AllQuery>() || query.is::<EmptyQuery>()) {
            // Of a set, the documents alone: its terms may be as many as the
            // nodes a search leaves out.
            self.takes += Self::TERM;
            self.opaque += 1;
        }
    }

    /// Find the matches of every expansion in the segment of `reader`, for
    /// the scorer made over it next. Each step through the words, each word
    /// found and each of its postings is work reported to `meter`; the
    /// bitsets are charged before they are made, those of the largest segment
    /// for all: the scorer of the segment before must be gone by now.
    pub(super) fn look_up<M: Meter>(
        &mut self,
        reader: &SegmentReader,
        meter: &mut M,
    ) -> Result<(), TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let bitset = u64::from(reader.max_doc()).div_ceil(64) * 8;
        let needed = (self.expansions.len() as u64 + self.opaque) * bitset;
        if needed > self.paid {
            meter.scratch(needed - self.paid)?;
            self.paid = needed;
        }
        // What a scorer that found nothing to match did not take.
        for expansion in &self.expansions {
            *expansion.found.lock() = None;
        }
        for expansion in &self.expansions {
            let mut marked = Marked {
                docs: BitSet::with_max_value(reader.max_doc()),
                index: &*reader.inverted_index(expansion.field)?,
                postings: None,
            };
            match &expansion.words {
                Words::StartingWith(prefix) => marked.starting_with(prefix, meter)?,
                Words::Near(near) => marked.near(near, meter)?,
            }
            *expansion.found.lock() = Some(marked.docs);
        }
        Ok(())
    }
}

/// The documents of a segment holding any of the words found so far.
struct Marked<'r> {
    docs: BitSet,
    index: &'r InvertedIndexReader,
    /// The postings read last, whose buffers the next ones take over.
    postings: Option<BlockSegmentPostings>,
}

impl Marked<'_> {
    /// Mark the documents of the words starting with `prefix`.
    fn starting_with<M: Meter>(
        &mut self,
        prefix: &str,
        meter: &mut M,
    ) -> Result<(), TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let mut words = self.index.terms().range().ge(prefix);
        if let Some(to) = prefix_successor(prefix.as_bytes()) {
            words = words.lt(to);
        }
        let mut words = words.into_stream().map_err(TantivyError::from)?;
        while words.advance() {
            self.mark(words.value(), meter)?;
        }
        Ok(())
    }

    /// Mark the documents of the words `near` accepts.
    fn near<M: Meter>(&mut self, near: &Near, meter: &mut M) -> Result<(), TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let steps = RefCell::new(Steps {
            meter,
            stopped: None,
        });
        let watched = Watched {
            near,
            steps: &steps,
        };
        let words = self.index.terms().search(watched);
        let mut words = words.into_stream().map_err(TantivyError::from)?;
        loop {
            let found = words.advance();
            let mut steps = steps.borrow_mut();
            if let Some(stop) = steps.stopped.take() {
                return Err(stop.into());
            }
            if !found {
                return Ok(());
            }
            self.mark(words.value(), &mut *steps.meter)?;
        }
    }

    /// Mark the documents of one word.
    fn mark<M: Meter>(&mut self, word: &TermInfo, meter: &mut M) -> Result<(), TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        meter.work(1)?;
        let postings = match &mut self.postings {
            Some(postings) => {
                self.index
                    .reset_block_postings_from_terminfo(word, postings)
                    .map_err(TantivyError::from)?;
                postings
            }
            none => none.insert(
                self.index
                    .read_block_postings_from_terminfo(word, IndexRecordOption::Basic)
                    .map_err(TantivyError::from)?,
            ),
        };
        while !postings.docs().is_empty() {
            meter.work(postings.docs().len() as u64)?;
            for doc in postings.docs() {
                self.docs.insert(*doc);
            }
            postings.advance();
        }
        Ok(())
    }
}

/// The steps [`Near`] takes through a dictionary, each reported to the
/// meter until it stops them.
struct Steps<'m, M: Meter> {
    meter: &'m mut M,
    stopped: Option<M::Stop>,
}

/// [`Near`], its walk ending when its meter stops it: few words may match
/// among many looked at, all of them within one call of the dictionary.
struct Watched<'a, 'm, M: Meter> {
    near: &'a Near,
    steps: &'a RefCell<Steps<'m, M>>,
}

impl<M: Meter> Automaton for Watched<'_, '_, M> {
    type State = <Near as Automaton>::State;

    fn start(&self) -> Self::State {
        self.near.start()
    }

    fn is_match(&self, state: &Self::State) -> bool {
        self.near.is_match(state)
    }

    fn can_match(&self, state: &Self::State) -> bool {
        self.near.can_match(state) && self.steps.borrow().stopped.is_none()
    }

    fn accept(&self, state: &Self::State, byte: u8) -> Self::State {
        let mut steps = self.steps.borrow_mut();
        if steps.stopped.is_none() {
            steps.stopped = steps.meter.work(1).err();
        }
        self.near.accept(state, byte)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
