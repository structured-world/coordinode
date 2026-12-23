//! One commit of a text index with the statistics that belong to it.
//!
//! A search needs the documents, their corpus statistics and the scope tags
//! of one commit. The index changes all three under its write lock, so a
//! reader takes them together as an [`IndexView`] and searches that: the
//! index is free to move on meanwhile, and several searches of one view
//! answer from the same documents.

use tantivy::collector::TopDocs;
use tantivy::query::{BooleanQuery, Occur, Query, QueryParser, RangeQuery, TermQuery};
use tantivy::schema::document::Value as _;
use tantivy::schema::{Field, IndexRecordOption, OwnedValue};
use tantivy::tokenizer::PreTokenizedString;
use tantivy::{Index, Searcher, TantivyDocument, Term};

use super::corpus::Corpus;
use super::{
    Aside, LiveDocument, Scope, TextIndex, TextSearchError, decode_tokens, encode_tokens,
    extract_prefix_terms, prefix_successor, query_syntax, strip_leading_operators,
};

/// The fields a read takes from a document, with the change of what a type
/// implies its scope tags are read under.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadFields {
    pub(crate) node_id: Field,
    pub(crate) body: Field,
    pub(crate) tokens: Field,
    pub(crate) scope: Field,
    epoch: u64,
}

impl ReadFields {
    /// The scope field value of a document written in `scope` now.
    pub(crate) fn scope_tag(&self, scope: Scope) -> u64 {
        scope.tag(self.epoch)
    }

    /// The term matching the documents written in `scope` under the change
    /// the index follows.
    pub(crate) fn scope_term(&self, scope: Scope) -> Term {
        Term::from_field_u64(self.scope, self.scope_tag(scope))
    }

    /// `node_id`'s document of `body`, in `scope`, with the texts of its
    /// tokens.
    pub(crate) fn document(
        &self,
        node_id: u64,
        body: PreTokenizedString,
        scope: Scope,
    ) -> (TantivyDocument, Vec<String>) {
        let tokens: Vec<String> = body.tokens.iter().map(|t| t.text.clone()).collect();
        let mut doc = TantivyDocument::new();
        doc.add_field_value(self.node_id, &OwnedValue::U64(node_id));
        doc.add_field_value(self.body, &OwnedValue::PreTokStr(body));
        // No birth time: this index holds each node's current state as read
        // from the store, not the version some commit wrote, so the commit
        // that produced it is not known. A birth-filtered read of it is
        // refused (see `TextIndex::search_at`).
        doc.add_field_value(self.tokens, &OwnedValue::Bytes(encode_tokens(&tokens)));
        doc.add_field_value(self.scope, &OwnedValue::U64(self.scope_tag(scope)));
        (doc, tokens)
    }

    /// The tokens a stored document's body was indexed with, one per
    /// position; `None` for a document written without them.
    pub(crate) fn stored_tokens(&self, doc: &TantivyDocument) -> Option<Vec<String>> {
        decode_tokens(doc.get_first(self.tokens)?.as_bytes()?)
    }

    /// The scope a stored document was written in.
    pub(crate) fn stored_scope(&self, doc: &TantivyDocument) -> Scope {
        Scope::of_tag(
            doc.get_first(self.scope)
                .and_then(|v| v.as_u64())
                .unwrap_or(0),
            self.epoch,
        )
    }

    /// `node_id`'s live document as `searcher` sees it, by its tokens (`None`
    /// for a body stored as plain text) and its scope; `None` when there is
    /// none.
    pub(crate) fn live_tokens(
        &self,
        searcher: &Searcher,
        node_id: u64,
    ) -> Result<Option<LiveDocument>, TextSearchError> {
        let term = Term::from_field_u64(self.node_id, node_id);
        let query = TermQuery::new(term, IndexRecordOption::Basic);
        let found = searcher.search(&query, &TopDocs::with_limit(1).order_by_score())?;
        let Some((_, address)) = found.first() else {
            return Ok(None);
        };
        let doc: TantivyDocument = searcher.doc(*address)?;
        Ok(Some((self.stored_tokens(&doc), self.stored_scope(&doc))))
    }
}

/// One commit of a [`TextIndex`] with its statistics. Costs a few reference
/// counts whatever the index holds, and keeps the files of its commit in use
/// until it is dropped.
#[derive(Clone)]
pub(crate) struct IndexView {
    pub(crate) searcher: Searcher,
    pub(crate) fields: ReadFields,
    /// Exact statistics of the live documents, where the index keeps them.
    pub(crate) corpus: Option<Corpus>,
    /// What the documents of each scope but the shared one add to `corpus`.
    pub(crate) aside: Aside,
}

impl TextIndex {
    /// The fields a read of this index takes now.
    pub(crate) fn read_fields(&self) -> ReadFields {
        ReadFields {
            node_id: self.node_id_field,
            body: self.body_field,
            tokens: self.tokens_field,
            scope: self.scope_field,
            epoch: self.epoch,
        }
    }

    /// The last commit with its statistics.
    ///
    /// # Errors
    ///
    /// As [`TextIndex::searcher`].
    pub(crate) fn view(&self) -> Result<IndexView, TextSearchError> {
        Ok(IndexView {
            searcher: self.searcher()?,
            fields: self.read_fields(),
            corpus: self.corpus.clone(),
            aside: self.aside.clone(),
        })
    }
}

/// Build the query of `query_str` over `body` of `index`, handling `word*`
/// prefix syntax, each bare term widened to its edit-1 neighbourhood when
/// `fuzzy`.
///
/// tantivy's QueryParser doesn't natively support `word*` wildcard syntax.
/// The `word*` patterns are rewritten to range queries and combined with the
/// regular terms via BooleanQuery when mixed.
pub(crate) fn parse_query(
    index: &Index,
    body: Field,
    query_str: &str,
    boost: Option<f32>,
    fuzzy: bool,
) -> Result<Box<dyn Query>, TextSearchError> {
    let (prefix_terms, remainder) = extract_prefix_terms(query_str);

    // Case 1: no prefix terms, QueryParser does it all.
    if prefix_terms.is_empty() {
        let mut parser = QueryParser::for_index(index, vec![body]);
        if let Some(b) = boost {
            parser.set_field_boost(body, b);
        }
        if fuzzy {
            // Enable Levenshtein-1 fuzzy expansion for all terms.
            // tantivy's QueryParser does NOT support `term~N` syntax: fuzzy
            // must be enabled via set_field_fuzzy before parsing.
            parser.set_field_fuzzy(body, false, 1, true);
        }
        let q = parser.parse_query(query_str)?;
        return Ok(q);
    }

    // Build prefix sub-queries.
    let mut subqueries: Vec<(Occur, Box<dyn Query>)> = Vec::new();
    for prefix in &prefix_terms {
        subqueries.push((Occur::Must, Box::new(prefix_query(body, prefix))));
    }

    // Case 2: only prefix terms, no remainder.
    let remainder = remainder.trim();
    if remainder.is_empty() {
        return Ok(Box::new(BooleanQuery::new(subqueries)));
    }

    // Case 3: mixed. Parse the remainder via QueryParser, combine with prefix queries.
    // Strip leading/trailing boolean operators left over after prefix extraction.
    let clean = strip_leading_operators(remainder);
    if !clean.is_empty() {
        let mut parser = QueryParser::for_index(index, vec![body]);
        if let Some(b) = boost {
            parser.set_field_boost(body, b);
        }
        let remainder_query = parser.parse_query(&clean)?;
        subqueries.push((Occur::Must, remainder_query));
    }

    Ok(Box::new(BooleanQuery::new(subqueries)))
}

/// A `prefix*` query matching every indexed word of `body` that starts with
/// `prefix`: the words in `[prefix, next)`, where `next` is the first byte
/// string after every word with that prefix.
///
/// A phrase-prefix query would stop after a fixed number of words per
/// segment, silently dropping matches and letting words written later
/// decide which earlier ones survive. The range has no such cutoff: it
/// streams the segment's term dictionary over the range and marks the
/// matching documents in one bitset of the segment's size, so its memory
/// does not grow with the number of words and its work is the postings of
/// the matching words. Every match scores the same, as a single-word
/// prefix did before.
fn prefix_query(body: Field, prefix: &str) -> RangeQuery {
    use std::ops::Bound;
    let start = Term::from_field_text(body, prefix);
    let end = match prefix_successor(prefix.as_bytes()) {
        Some(next) => {
            let mut end = Term::from_field_text(body, "");
            end.append_bytes(&next);
            Bound::Excluded(end)
        }
        None => Bound::Unbounded,
    };
    RangeQuery::new(Bound::Included(start), end)
}

/// The query of a language search over `body`: `query_str` in the text query
/// language (see the `query_syntax` module), each word and phrase analyzed by
/// `language`'s pipeline; `None` when it leaves nothing to search for.
///
/// # Errors
///
/// [`TextSearchError::QuerySyntax`] for a malformed query.
pub(crate) fn language_query(
    body: Field,
    query_str: &str,
    language: &str,
) -> Result<Option<Box<dyn Query>>, TextSearchError> {
    let prefix = |stem: &str| -> Box<dyn Query> { Box::new(prefix_query(body, stem)) };
    Ok(query_syntax::build(query_str, body, language, &prefix)?)
}
