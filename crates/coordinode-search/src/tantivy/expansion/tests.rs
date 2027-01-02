use coordinode_core::budget::{BatchedWork, BudgetStop, QueryBudget, Unmetered};
use tantivy::Term;
use tantivy::query::FuzzyTermQuery;

use super::super::TextIndex;
use super::super::pending::Matches;
use super::super::view::language_query;
use super::*;

/// An index in `dir` of `docs`, all in one segment.
fn index<'d>(dir: &std::path::Path, docs: impl Iterator<Item = (u64, &'d str)>) -> TextIndex {
    let mut index = TextIndex::create_scratch(dir, 15_000_000, None, Default::default()).unwrap();
    index
        .add_documents_batch(&docs.collect::<Vec<_>>())
        .unwrap();
    index
}

/// The `(node id, score)` of every match, best first.
fn found<M: Meter>(
    index: &TextIndex,
    query: &dyn Query,
    meter: &mut M,
) -> Result<Vec<(u64, f32)>, TextSearchError>
where
    TextSearchError: From<M::Stop>,
{
    let searcher = index.searcher().unwrap();
    let ranked = index.read_fields().ranked_view(&searcher, &searcher, None);
    let found = ranked.matches(query, Matches::All, meter)?;
    Ok(found.iter().map(|hit| (hit.node_id, hit.score)).collect())
}

fn asked(index: &TextIndex, text: &str) -> Box<dyn Query> {
    language_query(index.body_field, text, "none", &mut Unmetered)
        .unwrap()
        .unwrap()
}

/// What a meter was told, stopping the work past `limit` units.
struct Told {
    work: u64,
    scratch: u64,
    limit: u64,
}

impl Told {
    fn stopping_past(limit: u64) -> Self {
        Self {
            work: 0,
            scratch: 0,
            limit,
        }
    }
}

impl Meter for Told {
    type Stop = BudgetStop;

    fn work(&mut self, units: u64) -> Result<(), BudgetStop> {
        self.work += units;
        if self.work > self.limit {
            return Err(BudgetStop::Cancelled);
        }
        Ok(())
    }

    fn scratch(&mut self, bytes: u64) -> Result<(), BudgetStop> {
        self.scratch += bytes;
        Ok(())
    }
}

/// `count` words of eight letters, no two alike, all starting with `start`.
fn words(start: &str, count: usize) -> String {
    let letters = b"abcdefghijklmnop";
    let word = |n: usize| -> String {
        let tail = (0..8 - start.len()).map(|at| letters[(n >> (4 * at)) & 15] as char);
        start.chars().chain(tail).collect()
    };
    (0..count).map(word).collect::<Vec<_>>().join(" ")
}

/// An expansion finds what the library's own query of the same words finds,
/// with the same scores, among words the prefix or the distance leaves out.
#[test]
fn an_expansion_matches_as_the_plain_query_does() {
    let dir = tempfile::tempdir().unwrap();
    let docs = [
        "graph",
        "grape",
        "graphs",
        "gaprh",
        "grphs",
        "raph",
        "gra",
        "gr",
        "h",
        "graph grape",
        "ґрати",
        "ґрунт",
        "",
    ];
    let index = index(dir.path(), (1..).zip(docs));
    let searcher = index.searcher().unwrap();
    for distance in 0..=2 {
        let term = Term::from_field_text(index.body_field, "graph");
        let plain = FuzzyTermQuery::new(term, distance, true);
        let collector = tantivy::collector::TopDocs::with_limit(100).order_by_score();
        let top = searcher.search(&plain, &collector).unwrap();
        let expansion = Expansion::near(index.body_field, "graph", distance, 1.0);
        let hits = found(&index, &expansion, &mut Unmetered).unwrap();
        assert_eq!(hits.len(), top.len(), "distance {distance}");
        assert!(hits.iter().all(|(_, score)| *score == 1.0), "{hits:?}");
        assert!(top.iter().all(|(score, _)| *score == 1.0), "{top:?}");
    }
    let starting = |stem: &str| -> Vec<u64> {
        let hits = found(&index, &*asked(&index, stem), &mut Unmetered).unwrap();
        hits.iter().map(|(id, _)| *id).collect()
    };
    assert_eq!(starting("gra*"), [1, 2, 3, 7, 10]);
    assert_eq!(starting("graph*"), [1, 3, 10]);
    assert_eq!(starting("ґр*"), [11, 12]);
    assert_eq!(starting("x*"), Vec::<u64>::new());
}

/// Every segment is looked up for itself, a deleted document is no match, and
/// an exclusion leaves out what the words it stands for match.
#[test]
fn every_segment_is_looked_up() {
    let dir = tempfile::tempdir().unwrap();
    let mut index = index(dir.path(), [(1, "graph"), (2, "other")].into_iter());
    index
        .add_documents_batch(&[(3, "grape"), (4, "lone")])
        .unwrap();
    index.add_documents_batch(&[(5, "graphs")]).unwrap();
    index.delete_document(3).unwrap();
    let ids = |text: &str| -> Vec<u64> {
        let hits = found(&index, &*asked(&index, text), &mut Unmetered).unwrap();
        hits.iter().map(|(id, _)| *id).collect()
    };
    assert_eq!(ids("gra*"), [1, 5]);
    assert_eq!(ids("graph~1"), [1, 5]);
    assert_eq!(ids("NOT gra*"), [2, 4]);
    assert_eq!(ids("graph~1 AND graphs*"), [5]);
}

/// A weight given to a word that stands for many multiplies its score, and
/// the word is still looked up under the meter.
#[test]
fn a_weighed_expansion_is_seen_and_scored() {
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), [(1, "graph"), (2, "other")].into_iter());
    for text in ["gra*^2.5", "grapj~1^2.5"] {
        let query = asked(&index, text);
        let expanded = ExpandedQuery::of(&*query);
        assert_eq!(
            (expanded.expansions.len(), expanded.opaque),
            (1, 0),
            "{text}"
        );
        let hits = found(&index, &*query, &mut Unmetered).unwrap();
        assert_eq!(hits, [(1, 2.5)], "{text}");
    }
}

/// Thousands of words of one document are thousands of units of work, not
/// the one of the single document they are found in.
#[test]
fn every_word_found_is_work() {
    let dir = tempfile::tempdir().unwrap();
    let many = words("abc", 4_000);
    let index = index(dir.path(), [(1, many.as_str())].into_iter());
    let mut told = Told::stopping_past(u64::MAX);
    let hits = found(&index, &*asked(&index, "abc*"), &mut told).unwrap();
    assert_eq!(hits, [(1, 1.0)]);
    // Each word and its one posting, then the document.
    assert_eq!(told.work, 2 * 4_000 + 1);
}

/// A cancellation stops the look-up among the words, before all of them are
/// read: for a prefix, and for a fuzzy word whose dictionary holds many words
/// to walk through and none that matches.
#[test]
fn a_look_up_stops_among_the_words() {
    let dir = tempfile::tempdir().unwrap();
    let many = words("", 20_000);
    let index = index(dir.path(), [(1, many.as_str())].into_iter());
    for text in ["a*", "zzzzaaaa~2", "aaaazzzz~2"] {
        let query = asked(&index, text);
        let mut all = Told::stopping_past(u64::MAX);
        found(&index, &*query, &mut all).unwrap();
        assert!(all.work > 200, "{text} took {} steps", all.work);

        let mut told = Told::stopping_past(100);
        let stopped = found(&index, &*query, &mut told);
        assert!(
            matches!(stopped, Err(TextSearchError::Budget(BudgetStop::Cancelled))),
            "{text}: {stopped:?}"
        );
        // One word's posting at most is reported at once past the limit.
        assert_eq!(told.work, 101, "{text}");
    }

    let budget = QueryBudget::new(64 << 20);
    budget.cancel();
    let mut batch = BatchedWork::new(&budget);
    let stopped = found(&index, &*asked(&index, "a*"), &mut batch);
    assert!(
        matches!(stopped, Err(TextSearchError::Budget(BudgetStop::Cancelled))),
        "{stopped:?}"
    );
}

/// Every expansion of a query is charged for the bitset it holds, and none
/// is made that the limit has no room for.
#[test]
fn every_bitset_is_charged_before_it_is_made() {
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), (0..6_400).map(|id| (id, "other")));
    let query = asked(&index, "gra* ape~1 zoo*");
    let mut told = Told::stopping_past(u64::MAX);
    assert_eq!(found(&index, &*query, &mut told).unwrap(), []);
    let running = ExpandedQuery::of(&*query).takes;
    assert_eq!(told.scratch, running + 3 * 800);

    let budget = QueryBudget::new(running + 2 * 800);
    let mut batch = BatchedWork::new(&budget);
    let refused = found(&index, &*query, &mut batch);
    assert!(
        matches!(
            refused,
            Err(TextSearchError::Budget(BudgetStop::Memory { .. }))
        ),
        "{refused:?}"
    );
}

/// The bitsets of one segment are gone before the next segment's are made:
/// however many segments a word is looked up in, there is room for it where
/// the largest of them has room. Two words of one segment need two at once.
#[test]
fn bitsets_are_charged_for_one_segment_at_a_time() {
    let dir = tempfile::tempdir().unwrap();
    let mut index = index(dir.path(), (0..640).map(|id| (id, "other")));
    for (from, to) in [(1_000, 7_400), (10_000, 16_400), (20_000, 20_640)] {
        let more: Vec<(u64, &str)> = (from..to).map(|id| (id, "other")).collect();
        index.add_documents_batch(&more).unwrap();
    }
    let mut sizes: Vec<u32> = index
        .searcher()
        .unwrap()
        .segment_readers()
        .iter()
        .map(SegmentReader::max_doc)
        .collect();
    sizes.sort_unstable();
    assert_eq!(sizes, [640, 640, 6_400, 6_400]);

    for (text, bitsets) in [("gra*", 1), ("gra*^2", 1), ("gra* AND zoo~1", 2)] {
        let query = asked(&index, text);
        let mut told = Told::stopping_past(u64::MAX);
        assert_eq!(found(&index, &*query, &mut told).unwrap(), [], "{text}");
        let all = ExpandedQuery::of(&*query).takes + bitsets * 800;
        assert_eq!(told.scratch, all, "{text}");

        let enough = QueryBudget::new(all);
        let hits = found(&index, &*query, &mut BatchedWork::new(&enough)).unwrap();
        assert_eq!(hits, [], "{text}");
        let short = QueryBudget::new(all - 1);
        let refused = found(&index, &*query, &mut BatchedWork::new(&short));
        assert!(
            matches!(
                refused,
                Err(TextSearchError::Budget(BudgetStop::Memory { .. }))
            ),
            "{text}: {refused:?}"
        );
    }
}

/// The query the library itself reads in `text`, every word fuzzy.
fn library_query(index: &TextIndex, text: &str) -> Result<Box<dyn Query>, QueryParserError> {
    let searcher = index.searcher().unwrap();
    let mut parser = QueryParser::for_index(searcher.index(), vec![index.body_field]);
    parser.set_field_fuzzy(index.body_field, false, 1, true);
    parser.parse_query(text)
}

/// The same through the look-up under a meter.
fn expanded_query(index: &TextIndex, text: &str) -> Result<Box<dyn Query>, TextSearchError> {
    let searcher = index.searcher().unwrap();
    let body = index.body_field;
    super::super::view::parse_query(searcher.index(), body, text, None, true, &mut Unmetered)
}

/// The fuzzy words of a query in the library's syntax are looked up under the
/// meter too, in any nesting of its groups and under any weight, with the
/// matches and the scores the library gives. Bug prevented: a weighed word
/// was hidden from the meter by the clause that weighs it.
#[test]
fn a_parsed_fuzzy_query_is_expanded() {
    let dir = tempfile::tempdir().unwrap();
    let docs = [(1, "graph lone"), (2, "grape"), (3, "other")];
    let index = index(dir.path(), docs.into_iter());
    let searcher = index.searcher().unwrap();
    for (text, words, expected) in [
        ("grapj", 1, vec![(1, 1.0), (2, 1.0)]),
        ("grapj^2", 1, vec![(1, 2.0), (2, 2.0)]),
        ("grapj OR othe", 2, vec![(1, 1.0), (2, 1.0), (3, 1.0)]),
        ("grapj^3 othe^0.5", 2, vec![(1, 3.0), (2, 3.0), (3, 0.5)]),
        ("(grapj AND lome) OR othe", 3, vec![(1, 2.0), (3, 1.0)]),
        ("(grapj^3 AND lome)^2 OR othe", 3, vec![(1, 8.0), (3, 1.0)]),
        ("grap AND NOT lone", 2, vec![(2, 1.0)]),
        ("grap^3 AND NOT lone^5", 2, vec![(2, 3.0)]),
    ] {
        let query = expanded_query(&index, text).unwrap();
        let expanded = ExpandedQuery::of(&*query);
        assert_eq!(
            (expanded.expansions.len(), expanded.opaque),
            (words, 0),
            "{text}: {query:?}"
        );
        let mut hits = found(&index, &*query, &mut Unmetered).unwrap();
        hits.sort_by_key(|(id, _)| *id);
        assert_eq!(hits, expected, "{text}");

        let collector = tantivy::collector::TopDocs::with_limit(100).order_by_score();
        // The library reads `AND NOT` as a required group that excludes, which
        // matches nothing; the same exclusion written `AND -` it applies.
        let plain = library_query(&index, &text.replace("AND NOT ", "AND -")).unwrap();
        let top = searcher.search(&*plain, &collector).unwrap();
        let mut theirs: Vec<f32> = top.iter().map(|(score, _)| *score).collect();
        let mut ours: Vec<f32> = hits.iter().map(|(_, score)| *score).collect();
        theirs.sort_by(f32::total_cmp);
        ours.sort_by(f32::total_cmp);
        assert_eq!(ours, theirs, "{text}");
    }
}

/// A weighed word that few or no words match is stopped among the words of
/// the dictionary, as one without a weight is.
#[test]
fn a_weighed_word_stops_among_the_words() {
    let dir = tempfile::tempdir().unwrap();
    let many = words("", 20_000);
    let index = index(dir.path(), [(1, many.as_str())].into_iter());
    for text in ["zzzzaaaa", "zzzzaaaa^2", "(aaaazzzz^2 lone)^3"] {
        let query = expanded_query(&index, text).unwrap();
        let mut all = Told::stopping_past(u64::MAX);
        assert_eq!(found(&index, &*query, &mut all).unwrap(), [], "{text}");
        assert!(all.work > 20, "{text} took {} steps", all.work);

        let mut told = Told::stopping_past(10);
        let stopped = found(&index, &*query, &mut told);
        assert!(
            matches!(stopped, Err(TextSearchError::Budget(BudgetStop::Cancelled))),
            "{text}: {stopped:?}"
        );
        assert_eq!(told.work, 11, "{text}");
    }
}

/// A clause that is no fuzzy word keeps its own query under a weight, and a
/// text without a word in it matches nothing.
#[test]
fn what_is_not_fuzzy_keeps_its_own_query() {
    let dir = tempfile::tempdir().unwrap();
    let docs = [(1, "graph lone"), (2, "lone graph")];
    let index = index(dir.path(), docs.into_iter());
    let score = |text: &str| -> f32 {
        let query = expanded_query(&index, text).unwrap();
        let hits = found(&index, &*query, &mut Unmetered).unwrap();
        assert_eq!(hits.len(), 1, "{text}");
        assert_eq!(hits[0].0, 1, "{text}");
        hits[0].1
    };
    let plain = score("\"graph lone\"");
    assert_eq!(score("\"graph lone\"^2"), plain * 2.0);
    // One part the analyzer makes two words of is their phrase.
    assert_eq!(score("graph-lone^2"), plain * 2.0);

    // The analyzer leaves no word of it.
    for text in ["...", ""] {
        let query = expanded_query(&index, text).unwrap();
        assert!(query.is::<EmptyQuery>(), "{text}: {query:?}");
        assert_eq!(found(&index, &*query, &mut Unmetered).unwrap(), []);
    }
}

/// A text in which nothing asks for a document is refused where the library
/// refuses it and matches nothing where the library lets it, whatever stands
/// around the parts without a word.
#[test]
fn what_asks_for_nothing_is_refused_as_the_library_does() {
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), [(1, "graph"), (2, "lone")].into_iter());
    let mut refused = 0;
    for text in [
        "",
        "()",
        "...",
        "...^1",
        "...^2",
        "(...)",
        "(...)^2",
        "... ...",
        "-...",
        "-graph",
        "-graph -lone",
        "(-graph) (-lone)",
        "... -graph",
        "lone -graph",
        "lone (-graph)",
        "lone ...",
        "lone^2 (... -graph)",
    ] {
        match (expanded_query(&index, text), library_query(&index, text)) {
            (Ok(ours), Ok(theirs)) => {
                let searcher = index.searcher().unwrap();
                let count = searcher
                    .search(&*theirs, &tantivy::collector::Count)
                    .unwrap();
                let hits = found(&index, &*ours, &mut Unmetered).unwrap();
                assert_eq!(hits.len(), count, "{text}: {ours:?} {theirs:?}");
            }
            (Err(TextSearchError::QueryParse(ours)), Err(theirs)) => {
                assert_eq!(ours, theirs, "{text}");
                refused += 1;
            }
            (ours, theirs) => panic!("{text}: {ours:?} and {theirs:?}"),
        }
    }
    assert!(refused > 0, "nothing here is refused");
}

/// The words beside a prefix are as fuzzy as without one, looked up under
/// the same meter, and the operators between them mean what they say. Bugs
/// prevented: a prefix in the text made the rest of it exact, and joined it
/// to the prefix by AND whatever operator stood there.
#[test]
fn words_beside_a_prefix_stay_fuzzy() {
    let dir = tempfile::tempdir().unwrap();
    let docs = [(1, "database graph"), (2, "database lone"), (3, "graph")];
    let index = index(dir.path(), docs.into_iter());
    let ids = |text: &str, fuzzy: bool| -> Vec<u64> {
        let searcher = index.searcher().unwrap();
        let index_of = searcher.index();
        let query = super::super::view::parse_query(
            index_of,
            index.body_field,
            text,
            None,
            fuzzy,
            &mut Unmetered,
        )
        .unwrap();
        let hits = found(&index, &*query, &mut Unmetered).unwrap();
        let mut ids: Vec<u64> = hits.iter().map(|(id, _)| *id).collect();
        ids.sort_unstable();
        ids
    };
    let none: &[u64] = &[];
    for (text, fuzzy, exact) in [
        ("data* AND grapj", &[1][..], none),
        ("grapj AND data*", &[1], none),
        ("data* OR grapj", &[1, 2, 3], &[1, 2]),
        ("data* grapj^2", &[1, 2, 3], &[1, 2]),
        ("data* AND NOT grapj", &[2], &[1, 2]),
        ("grapj AND NOT data*", &[3], none),
        ("+data* -grapj", &[2], &[1, 2]),
        ("(data* AND lome) OR (grapj AND NOT data*)", &[2, 3], none),
        ("Data*^2 AND graph", &[1], &[1]),
        ("data* AND graph", &[1], &[1]),
    ] {
        assert_eq!(ids(text, true), fuzzy, "{text}, fuzzy");
        assert_eq!(ids(text, false), exact, "{text}, exact");
    }
    // The prefix itself is no fuzzy word.
    assert_eq!(ids("dita* AND grapj", true), Vec::<u64>::new());

    let query = expanded_query(&index, "data* AND grapj").unwrap();
    let expanded = ExpandedQuery::of(&*query);
    assert_eq!((expanded.expansions.len(), expanded.opaque), (2, 0));
    let mut all = Told::stopping_past(u64::MAX);
    found(&index, &*query, &mut all).unwrap();
    // A step into the dictionary is one of the fuzzy word: the prefix is
    // looked up in one, and has two postings.
    let mut told = Told::stopping_past(4);
    let stopped = found(&index, &*query, &mut told);
    assert!(all.work > 4, "{} steps", all.work);
    assert!(
        matches!(stopped, Err(TextSearchError::Budget(BudgetStop::Cancelled))),
        "{stopped:?}"
    );
}

/// A required exclusion leaves its documents out of the group that requires
/// it, at any depth, adds nothing to a score, and is looked up as any word.
/// Bug prevented: `a AND NOT b` matched nothing.
#[test]
fn a_required_exclusion_excludes() {
    let dir = tempfile::tempdir().unwrap();
    let docs = [
        (1, "database graph"),
        (2, "database lone"),
        (3, "graph"),
        (4, "database"),
    ];
    let index = index(dir.path(), docs.into_iter());
    for (text, words, expected) in [
        ("data* AND NOT grapj", 2, &[(2, 1.0), (4, 1.0)][..]),
        ("NOT grapj AND data*", 2, &[(2, 1.0), (4, 1.0)]),
        ("data*^3 AND NOT grapj^7", 2, &[(2, 3.0), (4, 3.0)]),
        ("data* AND (NOT grapj)^7", 2, &[(2, 1.0), (4, 1.0)]),
        ("data* AND NOT grapj AND NOT lome", 3, &[(4, 1.0)]),
        ("data* AND (NOT grapj AND NOT lome)", 3, &[(4, 1.0)]),
        ("data* AND NOT (grapj OR lome)", 3, &[(4, 1.0)]),
        (
            "data* AND NOT (databasj AND lome)",
            3,
            &[(1, 1.0), (4, 1.0)],
        ),
        // The exclusion stays inside its own group.
        (
            "(data* AND NOT lome) OR lome",
            3,
            &[(1, 1.0), (2, 1.0), (4, 1.0)],
        ),
        (
            "(data* AND NOT grapj) OR grapj^2",
            3,
            &[(1, 2.0), (2, 1.0), (3, 2.0), (4, 1.0)],
        ),
        // To exclude an exclusion is to ask for what it excludes.
        ("data* AND NOT (NOT lome)", 2, &[(2, 2.0)]),
        // One that excludes a word the index does not hold.
        ("lome AND NOT zzzz", 2, &[(2, 1.0)]),
        // One without a word excludes nothing.
        ("lome AND NOT ...", 1, &[(2, 1.0)]),
    ] {
        let query = expanded_query(&index, text).unwrap();
        let expanded = ExpandedQuery::of(&*query);
        assert_eq!(
            (expanded.expansions.len(), expanded.opaque),
            (words, 0),
            "{text}: {query:?}"
        );
        let mut hits = found(&index, &*query, &mut Unmetered).unwrap();
        hits.sort_by_key(|(id, _)| *id);
        assert_eq!(hits, expected, "{text}: {query:?}");
    }
}

/// `NOT` means the same in a fuzzy text and in an exact one, whatever stands
/// beside it: a text that only excludes with it matches every other document,
/// and one that excludes in a group excludes from that group. Bugs prevented:
/// `NOT gra*` was refused as fuzzy and answered as exact, and `a OR NOT b`
/// excluded nothing in a fuzzy text.
#[test]
fn not_means_the_same_fuzzy_and_exact() {
    let dir = tempfile::tempdir().unwrap();
    let docs = [
        (1, "database graph"),
        (2, "database lone"),
        (3, "graph"),
        (4, "database"),
    ];
    let index = index(dir.path(), docs.into_iter());
    let ids = |query: &dyn Query| -> Vec<u64> {
        let hits = found(&index, query, &mut Unmetered).unwrap();
        let mut ids: Vec<u64> = hits.iter().map(|(id, _)| *id).collect();
        ids.sort_unstable();
        ids
    };
    for (text, expected) in [
        ("NOT gra*", &[2, 4][..]),
        ("(NOT gra*)", &[2, 4]),
        ("NOT graph", &[2, 4]),
        ("NOT gra* AND NOT lon*", &[4]),
        ("(NOT gra*) AND (NOT lone)", &[4]),
        ("NOT (gra* OR lone)", &[4]),
        ("NOT (data* AND gra*)", &[2, 3, 4]),
        ("NOT (NOT gra*)", &[1, 3]),
        ("NOT zzz*", &[1, 2, 3, 4]),
        ("data* AND NOT gra*", &[2, 4]),
        ("data* OR NOT gra*", &[2, 4]),
        ("data* NOT gra*", &[2, 4]),
        ("lone OR (data* AND NOT gra*)", &[2, 4]),
    ] {
        let fuzzy = expanded_query(&index, text).unwrap();
        assert_eq!(ids(&*fuzzy), expected, "{text}, fuzzy: {fuzzy:?}");
        let exact = asked(&index, text);
        assert_eq!(ids(&*exact), expected, "{text}, exact: {exact:?}");
        // Whatever stands for many words is looked up under the meter.
        for query in [&fuzzy, &exact] {
            assert_eq!(ExpandedQuery::of(&**query).opaque, 0, "{text}: {query:?}");
        }
    }
    // The words of a fuzzy text are widened in an exclusion too.
    let fuzzy = expanded_query(&index, "NOT grapj AND NOT lome").unwrap();
    assert_eq!(ids(&*fuzzy), [4]);
    // Every document a complement matches scores alike.
    let hits = found(
        &index,
        &*expanded_query(&index, "NOT gra*").unwrap(),
        &mut Unmetered,
    );
    assert_eq!(hits.unwrap(), [(2, 1.0), (4, 1.0)]);
}

/// A word in quotes is looked up as it is written, fuzzy or not, weighed or
/// not, and a star in quotes is no prefix. Bug prevented: a quoted word was
/// widened as a bare one, since the query made of it is the same.
#[test]
fn a_quoted_word_is_not_widened() {
    let dir = tempfile::tempdir().unwrap();
    let docs = [(1, "database graph"), (2, "database lone"), (3, "graph")];
    let index = index(dir.path(), docs.into_iter());
    for (text, expected) in [
        ("grapj", &[1, 3][..]),
        ("\"grapj\"", &[]),
        ("'grapj'", &[]),
        ("\"grapj\"^2", &[]),
        ("\"graph\"", &[1, 3]),
        ("'graph'", &[1, 3]),
        ("\"data*\"", &[]),
        ("lome OR \"grapj\"", &[2]),
        ("grapj AND NOT \"databasj\"", &[1, 3]),
        ("grapj AND NOT databasj", &[3]),
    ] {
        let query = expanded_query(&index, text).unwrap();
        let hits = found(&index, &*query, &mut Unmetered).unwrap();
        let mut ids: Vec<u64> = hits.iter().map(|(id, _)| *id).collect();
        ids.sort_unstable();
        assert_eq!(ids, expected, "{text}: {query:?}");
    }
}

/// A text whose only prefix is left out with a minus asks for nothing, as one
/// whose only word is.
#[test]
fn a_prefix_left_out_alone_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), [(1, "graph")].into_iter());
    for text in ["-gra*", "(-gra*)", "-gra* -lone", "-gra* AND NOT lone"] {
        let refused = expanded_query(&index, text);
        assert!(
            matches!(
                refused,
                Err(TextSearchError::QueryParse(
                    QueryParserError::AllButQueryForbidden
                ))
            ),
            "{text}: {refused:?}"
        );
    }
}

/// What the library's parser refuses is refused for the same reason, though
/// the query is put together from its parts.
#[test]
fn a_query_the_parser_refuses_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), [(1, "graph")].into_iter());
    let refusal = |text: &str| match expanded_query(&index, text) {
        Err(TextSearchError::QueryParse(refused)) => refused,
        other => panic!("{text}: {other:?}"),
    };
    assert_eq!(refusal("-graph^2"), QueryParserError::AllButQueryForbidden);
    assert_eq!(
        refusal("nosuch:graph^2"),
        QueryParserError::FieldDoesNotExist("nosuch".into())
    );
    assert_eq!(
        refusal("(graph^2"),
        QueryParserError::SyntaxError("(graph^2".into())
    );
}

/// A segment scored before its words were looked up is an error, not a
/// segment without matches.
#[test]
fn a_segment_not_looked_up_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), [(1, "graph")].into_iter());
    let query = Expansion::starting_with(index.body_field, "gra", 1.0);
    let searcher = index.searcher().unwrap();
    let refused = searcher.search(&query, &tantivy::collector::Count);
    assert!(
        matches!(&refused, Err(TantivyError::InternalError(why)) if why.contains("looked up")),
        "{refused:?}"
    );
}
