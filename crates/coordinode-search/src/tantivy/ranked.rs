//! The matches of a query, ranked by the statistics of the view that asks.
//!
//! Tantivy's own top collector skips a block of postings by the score of the
//! one posting that was the block's best at its segment's mean field length.
//! At the mean of another corpus a different posting can be the best, so that
//! skip loses matches. Here every match is scored, except in a block of a
//! single word's postings whose bound, proved for the asked mean, is below
//! the worst match kept. The order, highest score first and lowest node id
//! among equals, decides what a cut list keeps.

use core::cmp::Ordering;
use std::collections::BinaryHeap;

use coordinode_core::budget::Meter;
use tantivy::columnar::Column;
use tantivy::fieldnorm::FieldNormReader;
use tantivy::query::{Bm25StatisticsProvider, Bm25Weight, EnableScoring, Query, TermQuery};
use tantivy::schema::document::Value as _;
use tantivy::schema::{Field, IndexRecordOption};
use tantivy::{
    DocAddress, DocId, DocSet as _, Score, Searcher, SegmentOrdinal, SegmentReader, TERMINATED,
    TantivyDocument, Term,
};

use super::pending::Matches;
use super::{COMMIT_TS_FIELD, TextSearchError};

/// The order of a ranking over `(score, node id)`: the higher score first,
/// among equal scores the lower node id. Every list of matches is cut and
/// merged in this one order.
pub fn best_first(a: (Score, u64), b: (Score, u64)) -> Ordering {
    b.0.total_cmp(&a.0).then(a.1.cmp(&b.1))
}

/// A match in the order of [`best_first`]: the lesser ranks before.
#[derive(Debug, Clone, Copy)]
pub(super) struct Ranked {
    pub(super) score: Score,
    pub(super) node_id: u64,
    pub(super) address: DocAddress,
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> Ordering {
        best_first((self.score, self.node_id), (other.score, other.node_id))
    }
}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Ranked {}

/// The matches kept so far.
enum Kept {
    /// The best `limit` of them, at least one, the worst on top.
    Best {
        limit: usize,
        matches: BinaryHeap<Ranked>,
    },
    /// All of them, in the order they were found.
    Every(Vec<Ranked>),
}

impl Kept {
    /// The score a further match has to reach; `None` while any is kept.
    fn threshold(&self) -> Option<Score> {
        match self {
            Self::Best { limit, matches } if matches.len() >= *limit => {
                matches.peek().map(|worst| worst.score)
            }
            _ => None,
        }
    }

    /// Keep `found` if it ranks among the best, the growth of the list
    /// charged to `meter` before it is made.
    fn offer<M: Meter>(&mut self, found: Ranked, meter: &mut M) -> Result<(), M::Stop> {
        match self {
            Self::Best { limit, matches } => {
                if matches.len() >= *limit {
                    if let Some(mut worst) = matches.peek_mut()
                        && found < *worst
                    {
                        *worst = found;
                    }
                    return Ok(());
                }
                if matches.len() == matches.capacity() {
                    // Below the limit here, so there is room for at least one.
                    let more = doubling(matches.capacity()).min(*limit - matches.len());
                    meter.scratch((more * core::mem::size_of::<Ranked>()) as u64)?;
                    matches.reserve_exact(more);
                }
                matches.push(found);
            }
            Self::Every(matches) => {
                if matches.len() == matches.capacity() {
                    let more = doubling(matches.capacity());
                    meter.scratch((more * core::mem::size_of::<Ranked>()) as u64)?;
                    matches.reserve_exact(more);
                }
                matches.push(found);
            }
        }
        Ok(())
    }

    /// The kept matches, best first.
    fn ranked(self) -> Vec<Ranked> {
        match self {
            Self::Best { matches, .. } => matches.into_sorted_vec(),
            Self::Every(mut matches) => {
                matches.sort_unstable();
                matches
            }
        }
    }
}

/// How many more matches a full list of `capacity` makes room for.
fn doubling(capacity: usize) -> usize {
    capacity.max(64)
}

/// Where a segment's node ids are read.
enum NodeIds {
    /// A column beside the documents.
    Column(Column<u64>),
    /// The stored documents, in an index created without the column.
    Stored,
}

/// One segment's documents as the view sees them.
struct SegmentView<'a> {
    searcher: &'a Searcher,
    reader: &'a SegmentReader,
    ordinal: SegmentOrdinal,
    node_id: Field,
    node_ids: NodeIds,
    /// The birth times and the last one the view sees.
    born: Option<(Column<u64>, u64)>,
}

impl SegmentView<'_> {
    fn sees(&self, doc: DocId) -> bool {
        if self
            .reader
            .alive_bitset()
            .is_some_and(|alive| !alive.is_alive(doc))
        {
            return false;
        }
        match &self.born {
            Some((births, last)) => births.first(doc).is_some_and(|birth| birth <= *last),
            None => true,
        }
    }

    /// Keep `doc`, which the view sees, if its `score` ranks. Its node id is
    /// read only when the score does not already leave it out.
    fn offer<M: Meter>(
        &self,
        doc: DocId,
        score: Score,
        kept: &mut Kept,
        meter: &mut M,
    ) -> Result<(), TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        if let Some(threshold) = kept.threshold()
            && score.total_cmp(&threshold) == Ordering::Less
        {
            return Ok(());
        }
        let address = DocAddress::new(self.ordinal, doc);
        let node_id = match &self.node_ids {
            NodeIds::Column(ids) => ids.first(doc),
            NodeIds::Stored => {
                meter.work(1)?;
                let stored: TantivyDocument = self.searcher.doc(address)?;
                stored.get_first(self.node_id).and_then(|v| v.as_u64())
            }
        };
        if let Some(node_id) = node_id {
            kept.offer(
                Ranked {
                    score,
                    node_id,
                    address,
                },
                meter,
            )?;
        }
        Ok(())
    }
}

/// What a query is asked over: the documents, and the corpus that scores
/// them.
pub(super) struct RankedView<'a> {
    pub(super) searcher: &'a Searcher,
    pub(super) statistics: &'a dyn Bm25StatisticsProvider,
    pub(super) node_id: Field,
    pub(super) body: Field,
    /// Leave out the documents born after this; `None` keeps every one.
    pub(super) born_by: Option<u64>,
}

impl RankedView<'_> {
    /// The `matches` of `query`, best first. Every document visited is
    /// reported to `meter`, so a deadline or a cancellation stops the walk
    /// inside a segment, and the list is charged as it grows.
    pub(super) fn matches<M: Meter>(
        &self,
        query: &dyn Query,
        matches: Matches,
        meter: &mut M,
    ) -> Result<Vec<Ranked>, TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let mut kept = match matches {
            Matches::Top(0) => return Ok(Vec::new()),
            Matches::Top(limit) => Kept::Best {
                limit,
                matches: BinaryHeap::new(),
            },
            Matches::All => Kept::Every(Vec::new()),
        };
        // Only a cut list has a score to stay below.
        let word = match kept {
            Kept::Best { .. } => query
                .downcast_ref::<TermQuery>()
                .map(TermQuery::term)
                .filter(|term| term.field() == self.body),
            Kept::Every(_) => None,
        };
        match word {
            Some(word) => self.walk_word(word, &mut kept, meter)?,
            None => self.walk(query, &mut kept, meter)?,
        }
        Ok(kept.ranked())
    }

    fn segments(&self) -> impl Iterator<Item = Result<SegmentView<'_>, TextSearchError>> {
        self.searcher
            .segment_readers()
            .iter()
            .enumerate()
            .map(|(ordinal, reader)| {
                let ordinal = SegmentOrdinal::try_from(ordinal).map_err(|_| {
                    TextSearchError::IndexCorrupted(format!(
                        "segment ordinal {ordinal} out of range"
                    ))
                })?;
                let entry = reader.schema().get_field_entry(self.node_id);
                let column = if entry.is_fast() {
                    reader.fast_fields().column_opt::<u64>(entry.name())?
                } else {
                    None
                };
                let born = match self.born_by {
                    Some(last) => Some((reader.fast_fields().u64(COMMIT_TS_FIELD)?, last)),
                    None => None,
                };
                Ok(SegmentView {
                    searcher: self.searcher,
                    reader,
                    ordinal,
                    node_id: self.node_id,
                    node_ids: column.map_or(NodeIds::Stored, NodeIds::Column),
                    born,
                })
            })
    }

    /// Score every match of `query`.
    fn walk<M: Meter>(
        &self,
        query: &dyn Query,
        kept: &mut Kept,
        meter: &mut M,
    ) -> Result<(), TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let weight = query.weight(EnableScoring::enabled_from_statistics_provider(
            self.statistics,
            self.searcher,
        ))?;
        for segment in self.segments() {
            let segment = segment?;
            // A scorer over a term range or an automaton (prefix, fuzzy)
            // holds a bitset of the whole segment while it runs.
            meter.scratch(u64::from(segment.reader.max_doc()).div_ceil(8))?;
            let mut scorer = weight.scorer(segment.reader, 1.0)?;
            let mut doc = scorer.doc();
            while doc != TERMINATED {
                meter.work(1)?;
                if segment.sees(doc) {
                    segment.offer(doc, scorer.score(), kept, meter)?;
                }
                doc = scorer.advance();
            }
        }
        Ok(())
    }

    /// Score the matches of the single word `word`, as a [`TermQuery`] does,
    /// leaving out the blocks no posting of which can rank. A block left out
    /// is still decoded, the postings offer no way past it; what is saved is
    /// scoring its documents. It counts as one unit of work.
    fn walk_word<M: Meter>(
        &self,
        word: &Term,
        kept: &mut Kept,
        meter: &mut M,
    ) -> Result<(), TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        let weight = Bm25Weight::for_terms(self.statistics, core::slice::from_ref(word))?;
        // As `for_terms` derives it.
        let mean = self.statistics.total_num_tokens(self.body)? as Score
            / self.statistics.total_num_docs()? as Score;
        for segment in self.segments() {
            let segment = segment?;
            let inverted = segment.reader.inverted_index(self.body)?;
            let Some(mut postings) = inverted
                .read_block_postings(word, IndexRecordOption::WithFreqs)
                .map_err(tantivy::TantivyError::from)?
            else {
                continue;
            };
            let lengths = segment.reader.get_fieldnorms_reader(self.body)?;
            // Made for the first block it can leave out: a short list has
            // none, and pays for no table of scores.
            let mut bound: Option<BlockBound> = None;
            while postings.block_len() > 0 {
                // The rest of a list, short of a block, carries no summary:
                // asking for its best scores every posting of it.
                if postings.block_len() == FULL_BLOCK
                    && let Some(threshold) = kept.threshold()
                {
                    let bound = bound.get_or_insert_with(|| {
                        let build_mean = build_mean(inverted.total_num_tokens(), &lengths);
                        BlockBound::new(build_mean, &weight, mean)
                    });
                    let best = postings.block_max_score(&lengths, &bound.at_build);
                    if bound.of(best) < f64::from(threshold) {
                        meter.work(1)?;
                        postings.advance();
                        continue;
                    }
                }
                for at in 0..postings.block_len() {
                    meter.work(1)?;
                    let doc = postings.doc(at);
                    if segment.sees(doc) {
                        let score = weight.score(lengths.fieldnorm_id(doc), postings.freq(at));
                        segment.offer(doc, score, kept, meter)?;
                    }
                }
                postings.advance();
            }
        }
        Ok(())
    }
}

/// The mean field length a segment's blocks were summed up at, as its writer
/// computes it: every document of the segment counts, deleted ones too.
fn build_mean(tokens: u64, lengths: &FieldNormReader) -> Score {
    tokens as Score / lengths.num_docs() as Score
}

/// Postings in a full block, the only kind written with the summary of its
/// best posting.
const FULL_BLOCK: usize = 128;

/// How far the rounded BM25 arithmetic can lie from the exact one, as a
/// factor: at most seven operations of the term-frequency part, the
/// multiplication by the term's weight, and one more for the arithmetic of
/// the bound itself, each off by one rounding of an `f32` either way.
const ROUNDING: f64 = {
    let unit = 1.0 / (1u64 << 24) as f64;
    let one = (1.0 + unit) / (1.0 - unit);
    let three = one * one * one;
    three * three * three
};

/// The highest score a posting of a block can have at one corpus's mean field
/// length, from the block's highest one at the mean its segment was built at.
///
/// A score is `weight / (1 + x)` with `x = k1 * (1 - b + b * length / mean) /
/// frequency`. The block's best at the build mean gives the least `x` there
/// of all its postings. From one mean to another the length's part of `x`
/// scales by their ratio and the rest stays, so no posting's `x` falls below
/// that least one times the ratio, or times one when the mean falls.
struct BlockBound {
    /// Scores at the build mean, in units of its own weight.
    at_build: Bm25Weight,
    build_weight: f64,
    weight: f64,
    ratio: f64,
}

impl BlockBound {
    fn new(build_mean: Score, weight: &Bm25Weight, mean: Score) -> Self {
        // Any positive weight serves: only the ratio to it is used.
        let at_build = Bm25Weight::for_one_term_without_explain(1, 1, build_mean);
        let usable = |mean: Score| mean.is_finite() && mean > 0.0;
        // Without two usable means nothing is known of the block, and the
        // bound is that of any posting of the term.
        let ratio = if usable(build_mean) && usable(mean) {
            (f64::from(build_mean) / f64::from(mean)).min(1.0)
        } else {
            0.0
        };
        Self {
            build_weight: f64::from(term_weight(&at_build)),
            at_build,
            weight: f64::from(term_weight(weight)),
            ratio,
        }
    }

    /// The bound of a block whose highest score by `at_build` is `best`. No
    /// score is above it; a block without a positive `best` holds no
    /// frequencies to bound by.
    fn of(&self, best: Score) -> f64 {
        if best <= 0.0 {
            return f64::INFINITY;
        }
        let highest = (f64::from(best) / self.build_weight * ROUNDING).min(1.0);
        let least_x = (1.0 - highest) / highest;
        (ROUNDING / (1.0 + self.ratio * least_x)).min(1.0) * self.weight * ROUNDING
    }
}

/// The factor `weight` multiplies the term-frequency part by, which is one
/// for so many occurrences in an empty field.
fn term_weight(weight: &Bm25Weight) -> Score {
    weight.score(0, u32::MAX)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests;
