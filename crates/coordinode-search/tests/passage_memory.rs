//! What showing passages of long documents really allocates, against what the
//! query is charged at that very moment, and where a search that shows them
//! can be stopped.
//!
//! Each test runs alone in its process, as nextest runs it.

#![allow(clippy::unwrap_used)]

use std::path::Path;
use std::sync::Arc;

use coordinode_core::budget::{BatchedWork, BudgetStop, Meter, QueryBudget};
use coordinode_search::tantivy::TextSearchError;
use coordinode_search::tantivy::multi_lang::{
    MultiLangConfig, MultiLanguageTextIndex, TextRequest,
};
use coordinode_search::tantivy::pending::{Matches, PendingDocuments};
use coordinode_test_fixtures::alloc_peak::held_against;

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// What a search may hold beside its charge, however long a document is.
const FIXED: u64 = 64 << 10;
const PLENTY: u64 = 4 << 30;
/// Words of a long document before the one searched for.
const WORDS: usize = 200_000;

fn long_text() -> String {
    "filler ".repeat(WORDS) + "graph"
}

/// The ways a document is written.
#[derive(Debug, Clone, Copy)]
enum Written {
    /// From the properties of its node, as the registry writes it.
    AsProperties,
    AsText,
    InALanguage,
}

fn index(dir: &Path, texts: &[(u64, &str)], written: Written) -> MultiLanguageTextIndex {
    let config = MultiLangConfig::with_default_language("none");
    let mut index =
        MultiLanguageTextIndex::create_scratch(dir, 15_000_000, config, Default::default())
            .unwrap();
    match written {
        Written::AsProperties => {
            let texts: Vec<_> = texts
                .iter()
                .map(|(id, text)| (*id, [("body".to_string(), (*text).to_string())].into()))
                .collect();
            index.replace_all(&texts).unwrap();
        }
        Written::AsText => index.inner_mut().add_documents_batch(texts).unwrap(),
        Written::InALanguage => {
            let texts: Vec<_> = texts
                .iter()
                .map(|(id, text)| (*id, *text, "none"))
                .collect();
            index
                .inner_mut()
                .add_documents_batch_with_language(&texts)
                .unwrap();
        }
    }
    index
}

/// The word as it is written, and as a fuzzy one.
fn requests(snippets: bool) -> [(&'static str, TextRequest<'static>); 2] {
    let terms = TextRequest::Terms {
        query: "graph",
        language: None,
        snippets,
    };
    let fuzzy = TextRequest::Fuzzy {
        query: "grapj",
        snippets,
    };
    [("terms", terms), ("fuzzy", fuzzy)]
}

/// A long document shown is paid for before it is read, wherever it stands
/// among the others its block of the store holds, and whichever way it was
/// written. Bug prevented: the document was charged for once it was made, and
/// the block it is in never.
#[test]
fn a_long_document_is_paid_before_it_is_read() {
    for written in [Written::AsProperties, Written::AsText, Written::InALanguage] {
        eprintln!("{written:?}");
        paid_before_it_is_read(written);
    }
}

fn paid_before_it_is_read(written: Written) {
    let text = long_text();
    let dir = tempfile::tempdir().unwrap();
    // The first is short, and in one block with the long one after it.
    let texts = [(1, "graph"), (2, text.as_str()), (3, "graph")];
    let index = index(dir.path(), &texts, written);
    let view = index.view().unwrap();
    let none = PendingDocuments::none();
    let search = |request, limit: u64| {
        let budget = Arc::new(QueryBudget::new(limit));
        let read = Arc::clone(&budget);
        let (found, held) = held_against(Arc::new(move || read.memory_used()), || {
            let mut meter = BatchedWork::new(&budget);
            view.find(request, Matches::Top(3), &none, None, &mut meter)
        });
        eprintln!(
            "limit {limit}: peak {}, charged {}, furthest over: {:?}",
            held.transient,
            budget.memory_peak(),
            held.over
        );
        assert!(held.transient > 0, "the allocator records nothing");
        if let Some((event, bytes, reserved)) = held.over {
            assert!(
                bytes as u64 <= reserved + FIXED,
                "{bytes} bytes held of {reserved} charged at event {event}"
            );
        }
        (found, held.transient as u64, budget.memory_peak())
    };
    let shown = |found: Result<Vec<_>, TextSearchError>| -> Vec<(u64, bool)> {
        let hits: Vec<coordinode_search::tantivy::HighlightedResult> = found.unwrap();
        let mut hits: Vec<_> = hits
            .iter()
            .map(|hit| (hit.node_id, hit.snippet_html.ends_with("<b>graph</b>")))
            .collect();
        hits.sort_unstable();
        hits
    };
    for (what, request) in requests(true) {
        let (found, held, peak) = search(request, PLENTY);
        assert_eq!(shown(found), [(1, true), (2, true), (3, true)], "{what}");
        assert!(held > text.len() as u64, "{what}: {held} held");
        let (found, _, _) = search(request, peak);
        assert_eq!(shown(found).len(), 3, "{what}");

        // Room for everything but the long document.
        let (refused, held, _) = search(request, text.len() as u64);
        assert!(
            matches!(
                refused,
                Err(TextSearchError::Budget(BudgetStop::Memory { .. }))
            ),
            "{what}: {refused:?}"
        );
        assert!(
            held < text.len() as u64 / 2,
            "{what}: {held} held when it was refused"
        );
    }
}

/// An index opened as it stands tells which document matches without reading
/// it, and shows it only once it is paid for. Bug prevented: the node id was
/// read from the stored document, whole and uncharged, though no passage was
/// asked for.
#[test]
fn a_reopened_index_finds_a_long_document_without_reading_it() {
    const NODE: u64 = 7;
    let text = long_text();
    let dir = tempfile::tempdir().unwrap();
    let open = || {
        let config = MultiLangConfig::with_default_language("none");
        MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap()
    };
    let mut written = open();
    written
        .add_node(NODE, &[("body".to_string(), text.clone())].into())
        .unwrap();
    drop(written);

    let index = open();
    let view = index.view().unwrap();
    let none = PendingDocuments::none();
    let limit = text.len() as u64 / 2;
    let search = |request| {
        let budget = Arc::new(QueryBudget::new(limit));
        let read = Arc::clone(&budget);
        let (found, held) = held_against(Arc::new(move || read.memory_used()), || {
            let mut meter = BatchedWork::new(&budget);
            view.find(request, Matches::Top(1), &none, None, &mut meter)
        });
        eprintln!("peak {}, over {:?}", held.transient, held.over);
        assert!(held.transient > 0, "the allocator records nothing");
        assert!(
            (held.transient as u64) < limit,
            "{} held of a text of {}",
            held.transient,
            text.len()
        );
        found
    };
    for ((what, plain), (_, shown)) in requests(false).into_iter().zip(requests(true)) {
        let hits = search(plain).unwrap();
        let found: Vec<_> = hits
            .iter()
            .map(|hit| (hit.node_id, &*hit.snippet_html))
            .collect();
        assert_eq!(found, [(NODE, "")], "{what}");
        let refused = search(shown);
        assert!(
            matches!(
                refused,
                Err(TextSearchError::Budget(BudgetStop::Memory { .. }))
            ),
            "{what}: {refused:?}"
        );
    }
}

/// Documents are shown one at a time: many need the room of the longest and
/// of their passages.
#[test]
fn many_documents_are_shown_in_the_room_of_one() {
    const SHOWN: u64 = 8;
    let text = "filler ".repeat(WORDS / 10) + "graph";
    let peak = |documents: u64| {
        let dir = tempfile::tempdir().unwrap();
        let texts: Vec<(u64, &str)> = (0..documents).map(|id| (id, text.as_str())).collect();
        let index = index(dir.path(), &texts, Written::AsProperties);
        let view = index.view().unwrap();
        requests(true).map(|(what, request)| {
            let budget = QueryBudget::new(PLENTY);
            let mut meter = BatchedWork::new(&budget);
            let none = PendingDocuments::none();
            let hits = view
                .find(request, Matches::All, &none, None, &mut meter)
                .unwrap();
            assert_eq!(hits.len() as u64, documents, "{what}");
            // Its result is all a search leaves charged.
            let result: usize = hits.capacity() * core::mem::size_of_val(&hits[0])
                + hits
                    .iter()
                    .map(|hit| hit.snippet_html.capacity())
                    .sum::<usize>();
            assert_eq!(budget.memory_used(), result as u64, "{what}");
            budget.memory_peak()
        })
    };
    for (one, many) in peak(1).into_iter().zip(peak(SHOWN)) {
        assert!(
            many < 2 * one,
            "{many} for {SHOWN} documents, {one} for one"
        );
    }
}

/// Counts the work it is told and stops it past `limit`.
struct Counting {
    work: u64,
    limit: u64,
}

impl Meter for Counting {
    type Stop = BudgetStop;

    fn work(&mut self, units: u64) -> Result<(), BudgetStop> {
        self.work += units;
        if self.work > self.limit {
            return Err(BudgetStop::Cancelled);
        }
        Ok(())
    }

    fn scratch(&mut self, _bytes: u64) -> Result<(), BudgetStop> {
        Ok(())
    }
}

/// A search is stopped among the words of the one document it shows. Bug
/// prevented: a document was one unit of work, however long, and the words of
/// its passage were looked for with no way to stop.
#[test]
fn a_cancelled_search_stops_within_a_long_document() {
    let text = long_text();
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), &[(1, &text)], Written::AsProperties);
    let view = index.view().unwrap();
    let none = PendingDocuments::none();
    let search = |request, limit| {
        let mut told = Counting { work: 0, limit };
        let found = view
            .find(request, Matches::Top(1), &none, None, &mut told)
            .map(|hits| hits.len());
        (found, told.work)
    };
    for ((what, shown), (_, plain)) in requests(true).into_iter().zip(requests(false)) {
        let (found, without) = search(plain, u64::MAX);
        assert_eq!(found.unwrap(), 1, "{what}");
        let (found, all) = search(shown, u64::MAX);
        assert_eq!(found.unwrap(), 1, "{what}");
        assert!(
            all - without >= WORDS as u64,
            "{what}: {all} units with a passage, {without} without"
        );
        let half = without + (all - without) / 2;
        let (stopped, told) = search(shown, half);
        assert!(
            matches!(stopped, Err(TextSearchError::Budget(BudgetStop::Cancelled))),
            "{what}: {stopped:?}"
        );
        assert_eq!(told, half + 1, "{what}: stopped at the next word");
    }
}
