//! What a search for many words really allocates, from reading its query to
//! its last segment, against what the query is charged at that very moment.
//!
//! Each test runs alone in its process, as nextest runs it.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use coordinode_core::budget::{BatchedWork, BudgetStop, QueryBudget};
use coordinode_search::tantivy::TextSearchError;
use coordinode_search::tantivy::multi_lang::{
    MultiLangConfig, MultiLanguageTextIndex, TextIndexView, TextRequest,
};
use coordinode_search::tantivy::pending::{Matches, PendingDocuments};
use coordinode_test_fixtures::alloc_peak::held_against;

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// What a search may hold beside its charge, however many words it has.
const FIXED: u64 = 16 << 10;
const PLENTY: u64 = 4 << 30;

/// An index of `documents` documents of one word.
fn index(dir: &std::path::Path, documents: u64) -> MultiLanguageTextIndex {
    let config = MultiLangConfig::with_default_language("none");
    let mut index =
        MultiLanguageTextIndex::create_scratch(dir, 15_000_000, config, Default::default())
            .unwrap();
    let texts: Vec<(u64, &str)> = (0..documents).map(|id| (id, "lone")).collect();
    index.inner_mut().add_documents_batch(&texts).unwrap();
    index
}

/// `count` words, no two alike, that no word of the index is near.
fn words(count: usize) -> Vec<String> {
    (0..count).map(|n| format!("zzzz{n:04}")).collect()
}

fn fuzzy(query: &str) -> TextRequest<'_> {
    TextRequest::Fuzzy {
        query,
        snippets: false,
    }
}

fn terms(query: &str) -> TextRequest<'_> {
    TextRequest::Terms {
        query,
        language: None,
        snippets: false,
    }
}

/// How many documents `request` finds under `limit`, and the most it was
/// charged. At no moment may it hold more than it is charged and [`FIXED`].
fn search(
    view: &TextIndexView,
    request: TextRequest<'_>,
    limit: u64,
    what: &str,
) -> (Result<usize, TextSearchError>, u64) {
    let budget = Arc::new(QueryBudget::new(limit));
    let read = Arc::clone(&budget);
    let reserved = Arc::new(move || read.memory_used());
    let (found, held) = held_against(reserved, || {
        let mut meter = BatchedWork::new(&budget);
        let none = PendingDocuments::none();
        view.find(request, Matches::All, &none, None, &mut meter)
            .map(|hits| hits.len())
    });
    eprintln!(
        "{what}, limit {limit}: peak {}, furthest over the charge (event, held, charged): {:?}",
        held.transient, held.over
    );
    assert!(held.transient > 0, "the allocator records nothing");
    if let Some((event, bytes, reserved)) = held.over {
        assert!(
            bytes as u64 <= reserved + FIXED,
            "{what}, limit {limit}: {bytes} bytes held of {reserved} charged at event {event}"
        );
    }
    (found, budget.memory_peak())
}

fn assert_out_of_memory(refused: &Result<usize, TextSearchError>, what: &str) {
    assert!(
        matches!(
            refused,
            Err(TextSearchError::Budget(BudgetStop::Memory { .. }))
        ),
        "{what}: {refused:?}"
    );
}

/// Many words that no word of the index is near take the bitset each is
/// charged for, and no table of their own. Bug prevented: a table of 100 KiB
/// was made for every word before anything was charged, so a tight limit held
/// nothing back.
#[test]
fn many_fuzzy_words_take_what_they_are_charged() {
    const WORDS: usize = 100;
    // Few enough for one segment: a search holds the bitsets of one at a time.
    const DOCUMENTS: u64 = 16_000;
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), DOCUMENTS);
    let view = index.view().unwrap();
    let query = words(WORDS).join(" ");

    let (found, enough) = search(&view, fuzzy(&query), PLENTY, "plenty");
    assert_eq!(found.unwrap(), 0);
    let bitsets = WORDS as u64 * DOCUMENTS / 8;
    assert!(enough > bitsets, "{enough} charged, {bitsets} of bitsets");
    let (found, peak) = search(&view, fuzzy(&query), enough, "enough");
    assert_eq!(found.unwrap(), 0);
    assert_eq!(peak, enough);
    let (refused, _) = search(&view, fuzzy(&query), enough - 1, "short");
    assert_out_of_memory(&refused, "short");
}

/// Reading a query and making its weights and scorers is paid for as it
/// grows, where the index is too small for a bitset to matter. Bug prevented:
/// only the bitsets were charged, so a long query of a small index was read
/// whole under any limit.
#[test]
fn a_long_query_of_a_small_index_is_paid_before_it_is_made() {
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), 10);
    let view = index.view().unwrap();
    // Letters of two bytes, each a word: the most parts for a byte.
    let letters: Vec<String> = ('\u{c0}'..'\u{800}')
        .filter(|letter| letter.is_alphabetic())
        .map(String::from)
        .collect();
    assert!(letters.len() > 1_000, "{} letters", letters.len());
    let mut last = 0;
    for count in [10, 100, 1_000, 4_000] {
        let many = words(count);
        let spaced = many.join(" ");
        let prefixes = many.join("* ") + "*";
        let phrase = format!("\"{spaced}\"");
        let weighed = many.join("^2 ") + "^2";
        let all = many.join(" AND ");
        for (what, request) in [
            ("fuzzy", fuzzy(&spaced)),
            ("fuzzy, all", fuzzy(&all)),
            ("fuzzy, weighed", fuzzy(&weighed)),
            ("fuzzy, prefixes", fuzzy(&prefixes)),
            ("fuzzy, phrase", fuzzy(&phrase)),
            ("terms", terms(&spaced)),
            ("terms, prefixes", terms(&prefixes)),
            ("terms, phrase", terms(&phrase)),
        ] {
            let (found, peak) = search(&view, request, PLENTY, &format!("{count} {what}"));
            assert_eq!(found.unwrap(), 0, "{count} {what}");
            if what == "fuzzy" {
                assert!(peak > last, "{count} words are charged {peak}");
                last = peak;
            }
        }
    }
    let letters = letters.join(" ");
    for (what, request) in [
        ("letters, fuzzy", fuzzy(&letters)),
        ("letters", terms(&letters)),
    ] {
        assert_eq!(search(&view, request, PLENTY, what).0.unwrap(), 0, "{what}");
    }

    let query = words(4_000).join(" ");
    for (what, limit) in [
        ("no room to read it", 64 << 10),
        ("no room to run it", last - 1),
    ] {
        let (refused, _) = search(&view, fuzzy(&query), limit, what);
        assert_out_of_memory(&refused, what);
    }
    let (found, peak) = search(&view, fuzzy(&query), last, "enough");
    assert_eq!(found.unwrap(), 0);
    assert_eq!(peak, last);
}

/// Words the index holds take their weights and the buffers of their
/// postings, all of them at once, under the charge.
#[test]
fn words_that_are_found_take_what_they_are_charged() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("none");
    let mut index =
        MultiLanguageTextIndex::create_scratch(dir.path(), 15_000_000, config, Default::default())
            .unwrap();
    let text = words(1_000).join(" ");
    let texts: Vec<(u64, &str)> = (0..200).map(|id| (id, text.as_str())).collect();
    index.inner_mut().add_documents_batch(&texts).unwrap();
    let view = index.view().unwrap();
    let all = words(1_000).join(" AND ");
    let phrase = format!("\"{text}\"");
    for (what, request) in [
        ("any", terms(&text)),
        ("all", terms(&all)),
        ("phrase", terms(&phrase)),
        ("quoted by the library", fuzzy(&phrase)),
        ("fuzzy", fuzzy(&text)),
    ] {
        let (found, _) = search(&view, request, PLENTY, what);
        assert_eq!(found.unwrap(), 200, "{what}");
    }
}

/// A cancelled search stops while its query is put together, before what
/// running it takes is charged.
#[test]
fn a_cancelled_search_stops_while_its_query_is_made() {
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), 10);
    let view = index.view().unwrap();
    let query = words(4_000).join(" ");
    let find = |request: TextRequest<'_>, budget: &QueryBudget| {
        let none = PendingDocuments::none();
        let mut meter = BatchedWork::new(budget);
        view.find(request, Matches::All, &none, None, &mut meter)
            .map(|hits| hits.len())
    };
    for (what, request) in [
        ("fuzzy", fuzzy as fn(&str) -> TextRequest<'_>),
        ("terms", terms),
    ] {
        let whole = QueryBudget::new(PLENTY);
        assert_eq!(find(request(&query), &whole).unwrap(), 0, "{what}");
        let cancelled = QueryBudget::new(PLENTY);
        cancelled.cancel();
        let stopped = find(request(&query), &cancelled);
        assert!(
            matches!(stopped, Err(TextSearchError::Budget(BudgetStop::Cancelled))),
            "{what}: {stopped:?}"
        );
        assert!(cancelled.work_done() < 4_000, "{what}: read to its end");
        assert!(cancelled.memory_peak() < whole.memory_peak(), "{what}");
    }
}
