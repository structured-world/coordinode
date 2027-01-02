use std::path::Path;

use coordinode_core::budget::{BatchedWork, BudgetStop, QueryBudget};
use tantivy::query::ConstScoreQuery;

use super::*;
use crate::tantivy::TextIndex;

/// Documents in a full block of postings, the unit a search leaves out.
const BLOCK: u64 = FULL_BLOCK as u64;

/// What a walk reports, never stopping it.
#[derive(Default)]
struct Reported {
    work: u64,
    scratch: u64,
}

impl Meter for Reported {
    type Stop = core::convert::Infallible;

    fn work(&mut self, units: u64) -> Result<(), Self::Stop> {
        self.work += units;
        Ok(())
    }

    fn scratch(&mut self, bytes: u64) -> Result<(), Self::Stop> {
        self.scratch += bytes;
        Ok(())
    }
}

/// `tf` times "hit" among `len` words.
fn text(tf: usize, len: usize) -> String {
    let words = std::iter::repeat_n("hit", tf).chain(std::iter::repeat_n("pad", len - tf));
    words.collect::<Vec<_>>().join(" ")
}

/// An index under `dir`, recreated from its source or opened as it stands.
fn index(dir: &Path, scratch: bool) -> TextIndex {
    let dir = dir.join("idx");
    let made = if scratch {
        TextIndex::create_scratch(&dir, 15_000_000, None, Default::default())
    } else {
        TextIndex::open_or_create(&dir, 15_000_000, None)
    };
    made.unwrap()
}

fn word(index: &TextIndex) -> TermQuery {
    TermQuery::new(
        Term::from_field_text(index.body_field, "hit"),
        IndexRecordOption::WithFreqs,
    )
}

/// The `(node id, score)` of each match, best first, and what the walk
/// reported.
fn ranking(index: &TextIndex, query: &dyn Query, matches: Matches) -> (Vec<(u64, f32)>, Reported) {
    let searcher = index.searcher().unwrap();
    let mut reported = Reported::default();
    let found = index
        .read_fields()
        .ranked_view(&searcher, &searcher, None)
        .matches(query, matches, &mut reported)
        .unwrap();
    let found = found.iter().map(|hit| (hit.node_id, hit.score)).collect();
    (found, reported)
}

/// The summary a block's writer keeps, scored at the build mean: the posting
/// of the highest rounded score there, a frequency past one byte saturated.
fn summed_up(at_build: &Bm25Weight, postings: &[(u8, u32)]) -> Score {
    let (norm, tf) = postings
        .iter()
        .copied()
        .max_by(|a, b| {
            at_build
                .score(a.0, a.1)
                .total_cmp(&at_build.score(b.0, b.1))
        })
        .unwrap();
    at_build.score(norm, if tf >= 255 { u32::MAX } else { tf })
}

/// No posting of a block scores above the block's bound, for every pair of
/// means and every pair of postings in a block, among them the pairs whose
/// order changes with the mean, a mean one step above 30 where two postings
/// of different exact scores round to one, and saturated frequencies.
#[test]
fn no_posting_scores_above_the_bound_of_its_block() {
    let means = [
        0.5f32,
        1.0,
        8.0,
        30.0,
        30.0f32.next_up(),
        64.0,
        407.5,
        100_000.0,
    ];
    let postings: Vec<(u8, u32)> = [1u32, 4, 20, 32, 407, 1_380, 60_000]
        .iter()
        .flat_map(|len| {
            let norm = FieldNormReader::fieldnorm_to_id(*len);
            [1u32, 2, 3, 40, 254, 255, 256, 50_000]
                .into_iter()
                .filter(move |tf| tf <= len)
                .map(move |tf| (norm, tf))
        })
        .collect();
    for build in means {
        for query in means {
            for (docs_with, docs) in [(1u64, 1u64), (3, 1_000), (1_000, 1_000)] {
                let weight = Bm25Weight::for_one_term_without_explain(docs_with, docs, query);
                let bound = BlockBound::new(build, &weight, query);
                for a in &postings {
                    for b in &postings {
                        let block = [*a, *b];
                        let highest = bound.of(summed_up(&bound.at_build, &block));
                        for (norm, tf) in block {
                            let score = f64::from(weight.score(norm, tf));
                            assert!(
                                score <= highest,
                                "{score} above {highest}: {block:?} built at {build}, asked at {query}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The two postings at one step above a mean of 30 do round to one factor
/// there: the case the bound has to survive is a real one.
#[test]
fn different_postings_round_to_one_score_above_a_mean_of_thirty() {
    let at = Bm25Weight::for_one_term_without_explain(1, 1, 30.0f32.next_up());
    let norm = FieldNormReader::fieldnorm_to_id;
    assert_eq!(at.score(norm(4), 1), at.score(norm(32), 3));
}

/// A mean that says nothing (no documents, no words) and a block without
/// frequencies leave no block out.
#[test]
fn a_block_nothing_is_known_of_is_never_left_out() {
    let weight = Bm25Weight::for_one_term_without_explain(1, 10, 8.0);
    let most = f64::from(term_weight(&weight));
    for build in [0.0, f32::NAN, f32::INFINITY] {
        let bound = BlockBound::new(build, &weight, 8.0);
        for best in [0.0, f32::NAN, 0.5] {
            assert!(bound.of(best) >= most, "{best} built at {build}");
        }
    }
    let bound = BlockBound::new(8.0, &weight, 8.0);
    assert_eq!(bound.of(0.0), f64::INFINITY);
}

/// Blocks none of whose postings can rank are not scored, in a segment whose
/// mean is the corpus's and in one whose mean is not, and the answer is that
/// of scoring everything. The postings past the last full block are scored,
/// each once. Bugs prevented: a bound so loose, or a query so wrapped, that
/// every block is scored after all; the rest of a list left out as a block
/// after scoring every posting of it to learn its best.
#[test]
fn blocks_that_cannot_rank_are_not_scored() {
    for (others, len, rest) in [
        (0u64, 0usize, 0u64),
        (200, 40, 0),
        (0, 0, 5),
        (200, 40, 127),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = index(dir.path(), true);
        let holding = 8 * BLOCK + rest;
        let mut docs = vec![(0, text(3, 3))];
        docs.extend((1..holding).map(|id| (id, text(1, 5))));
        let docs: Vec<(u64, &str)> = docs.iter().map(|(id, body)| (*id, &**body)).collect();
        idx.add_documents_batch(&docs).unwrap();
        let other = text(0, len);
        let more: Vec<(u64, &str)> = (0..others).map(|i| (10_000 + i, &*other)).collect();
        if !more.is_empty() {
            idx.add_documents_batch(&more).unwrap();
        }

        let (all, scored) = ranking(&idx, &word(&idx), Matches::All);
        assert_eq!(all.len() as u64, holding);
        assert_eq!(scored.work, holding);
        let (top, reported) = ranking(&idx, &word(&idx), Matches::Top(1));
        assert_eq!(top, all[..1]);
        // The first block, one unit for each of the seven others, the rest.
        assert_eq!(reported.work, BLOCK + 7 + rest);
    }
}

/// Every cut of the list is the head of the whole ranking, by single word
/// and by a query of several clauses, however the index was made.
#[test]
fn a_cut_list_is_the_head_of_the_whole_ranking() {
    for scratch in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = index(dir.path(), scratch);
        // Few distinct scores, so every cut falls among equals, and node ids
        // that run against the order of the documents.
        let docs: Vec<(u64, String)> = (0..5 * BLOCK)
            .map(|at| {
                let tf = 1 + (at * 7 % 3) as usize;
                (9_000 - at, text(tf, tf + (at * 5 % 4) as usize))
            })
            .collect();
        for part in docs.chunks(300) {
            let part: Vec<(u64, &str)> = part.iter().map(|(id, body)| (*id, &**body)).collect();
            idx.add_documents_batch(&part).unwrap();
        }
        let several = idx.build_query("hit OR pad", None).unwrap();
        for query in [&word(&idx) as &dyn Query, &*several] {
            let (all, _) = ranking(&idx, query, Matches::All);
            assert_eq!(all.len(), docs.len());
            assert!(
                all.is_sorted_by(|a, b| { best_first((a.1, a.0), (b.1, b.0)) == Ordering::Less })
            );
            for n in [0, 1, 2, 63, 64, 65, 128, 200, 639, 640, 1_000] {
                let (top, _) = ranking(&idx, query, Matches::Top(n));
                assert_eq!(top, all[..n.min(all.len())], "the best {n}");
            }
        }
    }
}

/// Every public search cuts equal scores by node id, whatever order the
/// index holds them in, and `search_at` cuts after leaving out the later
/// ones. Bug prevented: the cut kept the documents written first.
#[test]
fn every_search_cuts_equal_scores_by_node_id() {
    for scratch in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = index(dir.path(), scratch);
        let docs: Vec<(u64, &str)> = (100..100 + 2 * BLOCK).rev().map(|id| (id, "hit")).collect();
        idx.add_documents_batch_at_uniform(&docs, 10).unwrap();
        idx.add_document_at(1, "hit", 20).unwrap();

        let ids = |found: Vec<crate::tantivy::TextSearchResult>| -> Vec<u64> {
            found.iter().map(|hit| hit.node_id).collect()
        };
        assert_eq!(ids(idx.search("hit", 3).unwrap()), [1, 100, 101]);
        assert_eq!(
            ids(idx.search_boosted("hit", 3, 2.0).unwrap()),
            [1, 100, 101]
        );
        assert_eq!(ids(idx.search_at("hit", 3, 10).unwrap()), [100, 101, 102]);
        assert_eq!(ids(idx.search_at("hit", 3, 20).unwrap()), [1, 100, 101]);
        assert_eq!(ids(idx.search_at("hit", 3, 9).unwrap()), Vec::<u64>::new());
        let highlighted = idx.search_with_highlights("hit", 3).unwrap();
        let shown: Vec<(u64, &str)> = highlighted
            .iter()
            .map(|hit| (hit.node_id, &*hit.snippet_html))
            .collect();
        assert_eq!(
            shown,
            [(1, "<b>hit</b>"), (100, "<b>hit</b>"), (101, "<b>hit</b>")]
        );
    }
}

/// A match without a node id fails the search. Bug prevented: it was left out
/// of what was found with nothing told.
#[test]
fn a_match_without_a_node_id_is_an_error() {
    for others in [0u64, 1] {
        let dir = tempfile::tempdir().unwrap();
        let mut idx = index(dir.path(), false);
        idx.commit_writes(|index| {
            // Beside one that has it, the segment has the column.
            for id in 0..others {
                let doc = tantivy::doc!(index.node_id_field => id, index.body_field => "hit");
                index.writer.add_document(doc)?;
            }
            let doc = tantivy::doc!(index.body_field => "hit");
            index.writer.add_document(doc)?;
            Ok(())
        })
        .unwrap();
        let found = idx.search("hit", 10);
        assert!(
            matches!(&found, Err(TextSearchError::IndexCorrupted(why)) if why.contains("node id")),
            "{others} others: {found:?}"
        );
    }
}

/// A deleted document is no match, also when it would have been the best.
#[test]
fn a_deleted_document_does_not_rank() {
    let dir = tempfile::tempdir().unwrap();
    let mut idx = index(dir.path(), true);
    idx.add_documents_batch(&[(1, "hit hit hit"), (2, "hit pad"), (3, "hit pad")])
        .unwrap();
    idx.delete_document(1).unwrap();
    let (top, _) = ranking(&idx, &word(&idx), Matches::Top(1));
    assert_eq!(top[0].0, 2);
}

/// The list of a cut search is charged for what it keeps, not for what it
/// passes over, and that of every match as it grows.
#[test]
fn a_list_is_charged_for_what_it_holds() {
    let dir = tempfile::tempdir().unwrap();
    let mut idx = index(dir.path(), true);
    let docs: Vec<(u64, &str)> = (0..1_000).map(|id| (id, "hit")).collect();
    idx.add_documents_batch(&docs).unwrap();
    let one = core::mem::size_of::<Ranked>() as u64;
    // What running a query takes is paid before its list.
    let running = |query: &dyn Query| {
        let mut reported = Reported::default();
        let Ok(()) = ExpandedQuery::of(query).pay(&mut reported);
        assert!(reported.scratch > 0);
        reported.scratch
    };
    let of_word = running(&word(&idx));

    let (_, reported) = ranking(&idx, &word(&idx), Matches::Top(3));
    assert_eq!(reported.scratch, of_word + 3 * one);
    let (_, reported) = ranking(&idx, &word(&idx), Matches::Top(100));
    assert_eq!(reported.scratch, of_word + 100 * one);
    // 64, 128, .., 1024; a word's scorer holds nothing of the segment's size.
    let (_, reported) = ranking(&idx, &word(&idx), Matches::All);
    assert_eq!(reported.scratch, of_word + 1_024 * one);
    // One that may hold a bitset of the segment is charged for it.
    let opaque = ConstScoreQuery::new(Box::new(word(&idx)), 1.0);
    let (_, reported) = ranking(&idx, &opaque, Matches::All);
    let of_segment = 1_000u64.div_ceil(64) * 8;
    assert_eq!(
        reported.scratch,
        running(&opaque) + 1_024 * one + of_segment
    );
}

/// A cancelled query stops a cut search inside its segment, with its own
/// reason, on the path of a single word and on that of any other query.
#[test]
fn a_cut_search_stops_with_its_budget() {
    let dir = tempfile::tempdir().unwrap();
    let mut idx = index(dir.path(), true);
    let docs: Vec<(u64, &str)> = (0..5_000).map(|id| (id, "hit pad")).collect();
    idx.add_documents_batch(&docs).unwrap();
    let searcher = idx.searcher().unwrap();
    let several = idx.build_query("hit OR pad", None).unwrap();
    for query in [&word(&idx) as &dyn Query, &*several] {
        let budget = QueryBudget::new(64 << 20);
        budget.cancel();
        let mut batch = BatchedWork::new(&budget);
        let stopped = idx
            .read_fields()
            .ranked_view(&searcher, &searcher, None)
            .matches(query, Matches::Top(5), &mut batch);
        assert!(
            matches!(stopped, Err(TextSearchError::Budget(BudgetStop::Cancelled))),
            "{stopped:?}"
        );
        assert!(budget.work_done() < 5_000);
    }
}
