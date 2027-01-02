use coordinode_core::budget::Unmetered;
use tantivy::TantivyDocument;
use tantivy::snippet::SnippetGenerator;

use super::super::TextIndex;
use super::*;

/// An index in `dir` of `texts`, numbered from zero.
fn index(dir: &std::path::Path, texts: &[String]) -> TextIndex {
    let mut index = TextIndex::create_scratch(dir, 15_000_000, None, Default::default()).unwrap();
    let texts: Vec<(u64, &str)> = (0..).zip(texts.iter().map(String::as_str)).collect();
    index.add_documents_batch(&texts).unwrap();
    index
}

/// A passage is the one the library cuts, marked alike, wherever the words
/// asked for stand: at the ends of a text, on both sides of where a run ends,
/// more of them in a later run, the rarer one alone, beside letters HTML
/// escapes, and in a word longer than a passage.
#[test]
fn a_passage_is_the_one_the_library_cuts() {
    let filler = |words: usize| "filler ".repeat(words);
    let mut texts = vec![
        String::new(),
        "graph".to_string(),
        "nothing to mark".to_string(),
        "  graph with space around  ".to_string(),
        "Graph, GRAPH; a <graph> & \"raft\" isn't 'graph'".to_string(),
        format!("graph {}raft graph", filler(40)),
        format!("{}raft graph raft {}", filler(30), filler(30)),
        format!("graph {}graph", filler(60)),
        format!("raft {}graph", filler(60)),
        format!("{} graph {}", "x".repeat(400), "y".repeat(400)),
        "граф raft ґраф graph €".repeat(20),
        "graph-raft graph_raft".to_string(),
    ];
    // A word on every side of the place where a run ends.
    texts.extend((130..170).map(|at| format!("{} graph raft", "a ".repeat(at / 2))));
    texts.extend((140..156).map(|at| format!("{} graph", "b".repeat(at))));
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), &texts);
    let searcher = index.searcher().unwrap();
    let body = index.body_field;
    let mut analyzer = searcher.index().tokenizer_for_field(body).unwrap();
    let mut marks = 0;
    for asked in ["graph", "graph raft", "\"raft graph\"", "zzz", "граф zzz"] {
        let query = super::super::view::parse_query(
            searcher.index(),
            body,
            asked,
            None,
            false,
            &mut Unmetered,
        )
        .unwrap();
        let library = SnippetGenerator::create(&searcher, &*query, body).unwrap();
        for text in &texts {
            let mut marked = Marked::of_query(&searcher, body, &*query, &mut Unmetered).unwrap();
            let ours = of_analyzed(&mut marked, &mut analyzer, text, &mut Unmetered).unwrap();
            let mut doc = TantivyDocument::new();
            doc.add_text(body, text);
            let theirs = library.snippet_from_doc(&doc).to_html();
            assert_eq!(ours, theirs, "{asked:?} in {text:?}");
            marks += ours.matches("<b>").count();
        }
    }
    assert!(marks > texts.len(), "{marks} words marked");
}

/// A word is marked by what asks for it: a prefix marks the words starting
/// with it, a fuzzy word those within one edit, one in quotes itself alone,
/// and an excluded one nothing. Bug prevented: every word of the text was
/// taken for a fuzzy one, so what a prefix found was not marked and what a
/// quoted word did not find was.
#[test]
fn a_word_is_marked_by_what_asks_for_it() {
    let text = "a database graph and graphs, not a raft";
    let dir = tempfile::tempdir().unwrap();
    let index = index(dir.path(), &[text.to_string(), "nothing".to_string()]);
    let searcher = index.searcher().unwrap();
    let body = index.body_field;
    let mut analyzer = searcher.index().tokenizer_for_field(body).unwrap();
    for (asked, fuzzy, expected) in [
        (
            "Graph",
            true,
            "a database <b>graph</b> and <b>graphs</b>, not a raft",
        ),
        (
            "Graph",
            false,
            "a database <b>graph</b> and graphs, not a raft",
        ),
        (
            "grapj",
            true,
            "a database <b>graph</b> and graphs, not a raft",
        ),
        ("grapj", false, ""),
        ("\"grapj\"", true, ""),
        (
            "\"graph\"",
            true,
            "a database <b>graph</b> and graphs, not a raft",
        ),
        (
            "data*",
            true,
            "a <b>database</b> graph and graphs, not a raft",
        ),
        (
            "data*",
            false,
            "a <b>database</b> graph and graphs, not a raft",
        ),
        (
            "data* OR \"grapj\"",
            true,
            "a <b>database</b> graph and graphs, not a raft",
        ),
        (
            "data* OR rafy",
            true,
            "a <b>database</b> graph and graphs, not a <b>raft</b>",
        ),
        (
            "raft OR (zzz* AND NOT graph)",
            true,
            "a database graph and graphs, not a <b>raft</b>",
        ),
        ("NOT zzz*", true, ""),
    ] {
        let query = super::super::view::parse_query(
            searcher.index(),
            body,
            asked,
            None,
            fuzzy,
            &mut Unmetered,
        )
        .unwrap();
        let mut marked = Marked::of_query(&searcher, body, &*query, &mut Unmetered).unwrap();
        let passage = of_analyzed(&mut marked, &mut analyzer, text, &mut Unmetered).unwrap();
        assert_eq!(passage, expected, "{asked}, fuzzy {fuzzy}");
    }
}

/// The words a text was indexed with are marked where they stand in it, as
/// one searches for them: a stem marks the whole word it was made of. The
/// runs are cut as the library cuts them, spaces around the text left out.
#[test]
fn a_stored_word_is_marked_where_it_stands() {
    use super::super::tokenize::tokenize_text;
    use tantivy::tokenizer::Token;

    let dir = tempfile::tempdir().unwrap();
    let mut index =
        TextIndex::create_scratch(dir.path(), 15_000_000, None, Default::default()).unwrap();
    let text = "  Книга про Rust, & ще одна КНИГА  ";
    index
        .add_document_with_language(1, text, "ukrainian")
        .unwrap();
    let searcher = index.searcher().unwrap();
    let body = index.body_field;
    let query = |asked| {
        super::super::view::language_query(body, asked, "ukrainian", &mut Unmetered)
            .unwrap()
            .unwrap()
    };
    let passage = |asked, tokens: &[Token], text: &str| {
        let query = query(asked);
        let mut marked = Marked::of_query(&searcher, body, &*query, &mut Unmetered).unwrap();
        let stored = super::super::stored_words::encode(tokens);
        of_stored(&mut marked, StoredWords::of(&stored), text, &mut Unmetered)
    };
    let tokens = tokenize_text(text, "ukrainian");
    assert_eq!(
        passage("книга", &tokens, text).unwrap(),
        "<b>Книга</b> про Rust, &amp; ще одна <b>КНИГА</b>"
    );
    assert_eq!(passage("рецепт", &tokens, text).unwrap(), "");

    // A part of a word given after the word, and before it in the text.
    let token = |place: Range<usize>, text: &str| Token {
        offset_from: place.start,
        offset_to: place.end,
        text: text.to_string(),
        ..Token::default()
    };
    let parts = [token(2..8, "zz"), token(4..8, "rust"), token(0..3, "rust")];
    assert_eq!(
        passage("rust", &parts, "abcdefgh").unwrap(),
        "<b>abc</b>d<b>efgh</b>"
    );

    // Past the text, and within a letter of it.
    for place in [0..100, 0..3] {
        let astray = passage("книга", &[token(place.clone(), "книг")], "книга");
        assert!(
            matches!(astray, Err(TextSearchError::IndexCorrupted(_))),
            "{place:?}: {astray:?}"
        );
    }
}
