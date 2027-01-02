//! One commit of a text index with the statistics that belong to it.
//!
//! A search needs the documents, their corpus statistics and the scope tags
//! of one commit. The index changes all three under its write lock, so a
//! reader takes them together as an [`IndexView`] and searches that: the
//! index is free to move on meanwhile, and several searches of one view
//! answer from the same documents.

use coordinode_core::budget::Meter;
use tantivy::collector::TopDocs;
use tantivy::query::{Query, QueryParser, TermQuery};
use tantivy::schema::document::Value as _;
use tantivy::schema::{Field, IndexRecordOption, OwnedValue};
use tantivy::tokenizer::PreTokenizedString;
use tantivy::{
    DocAddress, DocId, Index, Searcher, SegmentReader, TantivyDocument, TantivyError, Term,
};

use super::corpus::Corpus;
use super::expansion::Reading;
use super::paid::{STORE_BLOCK, STORED_DOCUMENT};
use super::stored_words::{self, StoredWords};
use super::{
    Aside, LiveDocument, STORED_BYTES_FIELD, Scope, TextIndex, TextSearchError, query_syntax,
};

/// The fields a read takes from a document, with the change of what a type
/// implies its scope tags are read under.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ReadFields {
    pub(crate) node_id: Field,
    pub(crate) body: Field,
    pub(crate) tokens: Field,
    pub(crate) scope: Field,
    /// The column of what a document takes as stored.
    stored_bytes: Field,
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
        let encoded = stored_words::encode(&body.tokens);
        let mut doc = TantivyDocument::new();
        doc.add_u64(self.stored_bytes, (body.text.len() + encoded.len()) as u64);
        doc.add_field_value(self.node_id, &OwnedValue::U64(node_id));
        doc.add_field_value(self.body, &OwnedValue::PreTokStr(body));
        // No birth time: this index holds each node's current state as read
        // from the store, not the version some commit wrote, so the commit
        // that produced it is not known. A birth-filtered read of it is
        // refused (see `TextIndex::search_at`).
        doc.add_field_value(self.tokens, &OwnedValue::Bytes(encoded));
        doc.add_field_value(self.scope, &OwnedValue::U64(self.scope_tag(scope)));
        (doc, tokens)
    }

    /// The tokens a stored document's body was indexed with, one per
    /// position; `None` for a document written without them.
    pub(crate) fn stored_tokens(
        &self,
        doc: &TantivyDocument,
    ) -> Result<Option<Vec<String>>, TextSearchError> {
        let Some(words) = self.stored_words(doc) else {
            return Ok(None);
        };
        let mut tokens = Vec::with_capacity(words.clone().count());
        for word in words {
            tokens.push(word?.0.to_owned());
        }
        Ok(Some(tokens))
    }

    /// The words a stored document's body was indexed with and where in it
    /// they stand; `None` for a document written without them.
    pub(super) fn stored_words<'d>(&self, doc: &'d TantivyDocument) -> Option<StoredWords<'d>> {
        let stored = doc.get_first(self.tokens)?.as_bytes()?;
        Some(StoredWords::of(stored))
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
        let Some(address) = self.live_document(searcher, node_id)? else {
            return Ok(None);
        };
        let doc: TantivyDocument = searcher.doc(address)?;
        Ok(Some((self.stored_tokens(&doc)?, self.stored_scope(&doc))))
    }

    /// Where `node_id`'s live document is, as `searcher` sees it.
    fn live_document(
        &self,
        searcher: &Searcher,
        node_id: u64,
    ) -> Result<Option<DocAddress>, TextSearchError> {
        let term = Term::from_field_u64(self.node_id, node_id);
        let query = TermQuery::new(term, IndexRecordOption::Basic);
        let found = searcher.search(&query, &TopDocs::with_limit(1).order_by_score())?;
        Ok(found.first().map(|(_, address)| *address))
    }

    /// `node_id`'s live document as `searcher` sees it, for a search, and its
    /// scope: read as [`Self::stored_document`] reads it.
    pub(super) fn paid_live_document<M: Meter>(
        &self,
        searcher: &Searcher,
        node_id: u64,
        meter: &mut M,
    ) -> Result<Option<(TantivyDocument, Scope)>, TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let Some(address) = self.live_document(searcher, node_id)? else {
            return Ok(None);
        };
        let doc = self.stored_document(searcher, address, meter)?;
        let scope = self.stored_scope(&doc);
        Ok(Some((doc, scope)))
    }

    /// The document at `address`, what reading it takes and what walking its
    /// text once takes paid to `meter` before it is read. It is read past
    /// the cache of the index, which would keep it.
    pub(super) fn stored_document<M: Meter>(
        &self,
        searcher: &Searcher,
        address: DocAddress,
        meter: &mut M,
    ) -> Result<TantivyDocument, TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        // Its text and tokens once as they are read, then three times in the
        // list both are put into as it doubles. That is gone when the text is
        // walked: a word of it, in the two buffers it is lowercased between.
        const COPIES: u64 = 5;
        let reader = searcher.segment_reader(address.segment_ord);
        let (own, block) = stored_size(reader, address.doc_id, meter)?;
        meter.scratch(block + COPIES * own)?;
        let store = reader.get_store_reader(0).map_err(TantivyError::from)?;
        Ok(store.get(address.doc_id)?)
    }
}

/// What `doc` takes as stored, and the most the block it is stored in does.
///
/// # Errors
///
/// A document that does not say what it takes: it is not read to find out.
fn stored_size<M: Meter>(
    reader: &SegmentReader,
    doc: DocId,
    meter: &mut M,
) -> Result<(u64, u64), TextSearchError>
where
    TextSearchError: From<M::Stop>,
{
    /// The least a document takes besides its text and words: how many
    /// fields it has, and of the text its field, its type and its length.
    const LEAST: u64 = 7;
    let sizes = reader.fast_fields().u64(STORED_BYTES_FIELD)?;
    let size = |doc| {
        sizes.first(doc).ok_or_else(|| {
            TextSearchError::IndexCorrupted(format!("document {doc} has no stored size"))
        })
    };
    // A block ends with the document that fills it, however large: under one
    // block before `doc`, and the documents from it to that one.
    let (mut block, mut filled) = (STORE_BLOCK, 0);
    for doc in doc..reader.max_doc() {
        meter.work(1)?;
        let size = size(doc)?;
        block += size + STORED_DOCUMENT;
        filled += size + LEAST;
        if filled > STORE_BLOCK {
            break;
        }
    }
    Ok((size(doc)? + STORED_DOCUMENT, block))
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
            stored_bytes: self.stored_bytes_field,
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

/// Pay for reading a query of `text` and for the query made of it, before
/// either: the parts of the text in lists that double and are copied once
/// more where they are grouped, then the query and a copy of it. A text of
/// single letters takes the most for a byte: 160 were measured to split it,
/// and the parts of a query are larger than those of its text.
fn reserve_reading<M: Meter>(text: &str, meter: &mut M) -> Result<(), M::Stop> {
    const ANY: u64 = 2 << 10;
    const BYTE: u64 = 256;
    meter.scratch(ANY + BYTE * text.len() as u64)
}

/// The query of `query_str` over `body` of `index` in the library's syntax,
/// with `word*` for the words starting with `word`, and each other word
/// outside quotes widened to its edit-1 neighbourhood when `fuzzy`; its score
/// multiplied by `boost`.
///
/// # Errors
///
/// [`TextSearchError::QueryParse`] for a query the library refuses, or the
/// stop of `meter`.
pub(crate) fn parse_query<M: Meter>(
    index: &Index,
    body: Field,
    query_str: &str,
    boost: Option<f32>,
    fuzzy: bool,
    meter: &mut M,
) -> Result<Box<dyn Query>, TextSearchError>
where
    TextSearchError: From<M::Stop>,
{
    reserve_reading(query_str, meter)?;
    let reading = Reading {
        parser: &QueryParser::for_index(index, vec![body]),
        field: body,
        fuzzy,
        meter,
    };
    reading.query(query_str, boost.unwrap_or(1.0))
}

/// The query of a language search over `body`: `query_str` in the text query
/// language (see the `query_syntax` module), each word and phrase analyzed by
/// `language`'s pipeline; `None` when it leaves nothing to search for.
///
/// # Errors
///
/// [`TextSearchError::QuerySyntax`] for a malformed query, or the stop of
/// `meter`.
pub(crate) fn language_query<M: Meter>(
    body: Field,
    query_str: &str,
    language: &str,
    meter: &mut M,
) -> Result<Option<Box<dyn Query>>, TextSearchError>
where
    TextSearchError: From<M::Stop>,
{
    reserve_reading(query_str, meter)?;
    query_syntax::build(query_str, body, language, meter)
}
