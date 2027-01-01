//! What making documents of texts read for a search really allocates, against
//! what the query is charged at that very moment. Every allocation of the
//! work is recorded with the charge read beside it, so memory taken first
//! and charged after shows even when the charge catches up.
//!
//! Each test runs alone in its process, as nextest runs it.

#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use coordinode_core::budget::{BudgetStop, QueryBudget};
use coordinode_search::tantivy::TextSearchError;
use coordinode_search::tantivy::multi_lang::{MultiLangConfig, MultiLanguageTextIndex};
use coordinode_test_fixtures::alloc_peak::held_against;

#[global_allocator]
static ALLOCATOR: tracking_allocator::Allocator<std::alloc::System> =
    tracking_allocator::Allocator::system();

/// Handles and names of a build, the same for any text: what is allocated
/// before its first charge and freed after its last.
const HANDLES: u64 = 16 << 10;

/// A text and the language its node names.
type Read<'a> = (&'a str, Option<&'a str>);

/// [`try_make`] of texts whose language is detected. Whether they were made.
fn make(what: &str, texts: &[String], limit: u64) -> bool {
    let detected = MultiLangConfig::with_default_language("english");
    let texts: Vec<Read<'_>> = texts.iter().map(|text| (text.as_str(), None)).collect();
    try_make(what, detected, &texts, limit).is_ok()
}

/// Make documents of `texts` within `limit`, drop them, and check that at no
/// allocation the work held more than was charged. The error is what the
/// refused reservation asked for, which tells where it was made.
fn try_make(
    what: &str,
    config: MultiLangConfig,
    texts: &[Read<'_>],
    limit: u64,
) -> Result<(), u64> {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("idx");
    let index =
        MultiLanguageTextIndex::create_scratch(&path, 15_000_000, config, Default::default())
            .unwrap();
    let view = index.view().unwrap();
    let budget = Arc::new(QueryBudget::new(limit));
    let charge = budget.hold_for_query(0).unwrap();
    let read = Arc::clone(&budget);
    let reserved = Arc::new(move || read.memory_used());
    let (made, held) = held_against(reserved, || {
        let texts = texts
            .iter()
            .zip(1..)
            .map(|(&(text, language), id)| (id, text, language));
        // Dropped in here, so all of it counts.
        view.documents("body", texts, charge).map(drop)
    });
    // What the check measured, apart from the handles it allows for.
    eprintln!(
        "{what}, limit {limit}: peak {}, furthest over the charge (event, held, charged): {:?}",
        held.transient, held.over
    );
    if let Some((event, held, reserved)) = held.over {
        assert!(
            held as u64 <= reserved + HANDLES,
            "{what}, limit {limit}: {held} bytes held of {reserved} charged at event {event}"
        );
    }
    assert!(held.transient > 0, "the allocator records nothing");
    assert_eq!(budget.memory_used(), 0, "{what}: something stayed charged");
    match made {
        Ok(()) => Ok(()),
        Err(TextSearchError::Budget(BudgetStop::Memory { requested, .. })) => Err(requested),
        Err(e) => unreachable!("{what}, limit {limit}: {e}"),
    }
}

/// `n` distinct words of `prefix` and a number.
fn words(prefix: &str, n: usize) -> String {
    let words: Vec<String> = (0..n).map(|i| format!("{prefix}{i:02}")).collect();
    words.join(" ")
}

/// 100 distinct words of three bytes: their counts take many times the text.
#[test]
fn short_distinct_words_are_charged_before_they_are_held() {
    let text = words("w", 100);
    assert_eq!(text.len(), 399);
    assert!(make("short words", &[text], 1 << 30));
}

/// A long text of short words is mostly its list of tokens, made before the
/// document is. Bug prevented: the first text was tokenized whole before
/// anything was charged for it.
#[test]
fn a_long_text_is_charged_while_it_is_tokenized() {
    let text = words("", 20_000);
    let len = text.len() as u64;
    let text = [(text.as_str(), None)];
    let english =
        || MultiLangConfig::with_default_language("english").with_field_analyzer("body", "english");
    assert_eq!(try_make("a long text", english(), &text, 1 << 30), Ok(()));
    // Room for a writer and half a MiB. The tokenizer asks for three times
    // the text before the first token, and the document for the whole list of
    // tokens after the last: less than either is a block of tokens between.
    let refused = try_make("a long text", english(), &text, 10 << 20);
    assert!(
        matches!(refused, Err(requested) if requested < 2 * len),
        "a text of {len} bytes: {refused:?}"
    );
}

/// Detecting the language of a long text takes many times the text, charged
/// at once before it begins.
#[test]
fn detecting_the_language_of_a_long_text_is_charged_before_it_is_done() {
    let text = words("", 20_000);
    let len = text.len() as u64;
    let text = [(text.as_str(), None)];
    let detected = || MultiLangConfig::with_default_language("english");
    assert_eq!(try_make("detected", detected(), &text, 1 << 30), Ok(()));
    let refused = try_make("detected", detected(), &text, 10 << 20);
    // Less what was charged ahead. The document would ask for more.
    assert!(
        matches!(refused, Err(requested) if (32 * len..=64 * len).contains(&requested)),
        "a text of {len} bytes: {refused:?}"
    );
}

/// The language a node names is whatever its property holds: a long one is
/// read where the caller keeps it, known or not. Bug prevented: the name was
/// copied, and once more in lower case, with nothing charged for either.
#[test]
fn a_long_name_of_a_language_is_not_copied() {
    let config = || MultiLangConfig::with_default_language("english");
    // Past what is charged for the writer ahead of its use.
    let long = "english".repeat(1 << 22);
    for name in ["ENGLISH", &long] {
        let what = format!("a name of {} bytes", name.len());
        let read = [("running late", Some(name))];
        assert_eq!(try_make(&what, config(), &read, 1 << 30), Ok(()));
    }
}

/// One word as long as its text: every buffer of a token is one of the text.
#[test]
fn one_long_word_is_charged_before_it_is_held() {
    // The third is the longest the index keeps, the last one it drops.
    for len in [1 << 10, 60_000, 65_530, 1 << 20] {
        assert!(make("one word", &["a".repeat(len)], 1 << 30));
    }
}

/// Lowercase and escaped text is longer than the text: both are charged as
/// what they become.
#[test]
fn text_that_grows_is_charged_as_it_becomes() {
    assert!(make("lowercase", &["Ⱥ".repeat(50_000)], 1 << 30));
    assert!(make("escaped", &["\u{1} \"a\" ".repeat(10_000)], 1 << 30));
    let russian = "Графовая база данных для аналитики ".repeat(500);
    assert!(make("not ASCII", &[russian], 1 << 30));
}

/// Many documents, of the same words and of new ones, whatever the limit
/// refuses them at.
#[test]
fn many_documents_are_charged_before_they_are_held() {
    let same: Vec<String> = (0..3_000).map(|_| "rust graph".to_owned()).collect();
    assert!(make("the same words", &same, 1 << 30));
    let new: Vec<String> = (0..200).map(|i| words(&format!("d{i}x"), 40)).collect();
    let mut limit = 1 << 20;
    while !make("new words", &new, limit) {
        limit += 1 << 20;
        assert!(limit < 1 << 30, "never enough");
    }
    // Ten hold the writer, so the documents were refused too.
    assert!(limit > 10 << 20, "only the writer was refused");
}
