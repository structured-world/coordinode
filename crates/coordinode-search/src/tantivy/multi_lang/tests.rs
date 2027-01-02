use super::*;
use coordinode_core::budget::{BudgetStop, QueryBudget, Unmetered};

/// An empty charge of a query with more memory than any test needs.
fn ample() -> QueryCharge {
    Arc::new(QueryBudget::new(1 << 30))
        .hold_for_query(0)
        .unwrap()
}

/// One search of the index as it stands, on a view of its own.
impl MultiLanguageTextIndex {
    fn pending(
        &self,
        superseded: Option<&[u64]>,
        documents: &[(u64, HashMap<String, String>)],
    ) -> Result<PendingDocuments, TextSearchError> {
        let view = self.view()?;
        let language = view.language_property("body");
        let texts = documents
            .iter()
            .map(|(id, props)| (*id, &props["body"], language.and_then(|l| props.get(l))));
        let read = view.documents("body", texts, ample())?;
        Ok(PendingDocuments::reading(superseded.map(Arc::from), read))
    }

    fn find<M: Meter>(
        &self,
        request: TextRequest<'_>,
        matches: Matches,
        pending: &PendingDocuments,
        exclude: Option<Scope>,
        meter: &mut M,
    ) -> Result<Vec<HighlightedResult>, TextSearchError>
    where
        TextSearchError: From<M::Stop>,
    {
        self.view()?.find(request, matches, pending, exclude, meter)
    }
}

fn props(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

#[test]
fn basic_single_language() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    idx.add_node(1, &props(&[("body", "the runners are running fast")]))
        .unwrap();

    // Default search uses English stemming
    let results = idx.search("run", 10).unwrap();
    assert!(
        !results.is_empty(),
        "English stemmed search should match 'runners/running'"
    );
}

#[test]
fn explicit_per_field_analyzer() {
    // Level 1: explicit per-field overrides default and auto-detect
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english")
        .with_field_analyzer("title_ru", "russian")
        .with_field_analyzer("title_en", "english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    idx.add_node(
        1,
        &props(&[
            ("title_en", "the runners are running"),
            ("title_ru", "бегущий человек быстро бежал по дороге"),
        ]),
    )
    .unwrap();

    // English field searchable with English stems
    let en = idx.search_with_language("run", 10, "english").unwrap();
    assert!(!en.is_empty(), "English field should be searchable");

    // Russian field searchable with Russian stems
    let ru = idx.search_with_language("бежать", 10, "russian").unwrap();
    assert!(!ru.is_empty(), "Russian field should be searchable");
}

#[test]
fn per_node_language_override() {
    // Level 2: _language property overrides default
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    // Node with Russian override
    idx.add_node(
        1,
        &props(&[
            ("body", "бегущий человек быстро бежал по дороге"),
            ("_language", "russian"),
        ]),
    )
    .unwrap();

    // Should be searchable with Russian stems (despite English default)
    let results = idx.search_with_language("бежать", 10, "russian").unwrap();
    assert!(
        !results.is_empty(),
        "_language override should apply Russian tokenizer"
    );
}

#[test]
fn auto_detect_fallback() {
    // Level 3: auto-detect when no explicit or override
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    // Long enough text for reliable detection
    idx.add_node(
        1,
        &props(&[(
            "body",
            "бегущий человек быстро бежал по дороге к реке через лес",
        )]),
    )
    .unwrap();

    // Auto-detect should identify Russian and use Russian stemming
    let results = idx.search_with_language("бежать", 10, "russian").unwrap();
    assert!(
        !results.is_empty(),
        "auto-detect should identify Russian for long Russian text"
    );
}

#[test]
fn default_language_fallback() {
    // Level 4: default when detection fails (short text)
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("none");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    // Very short text — detection may fail, falls back to "none"
    idx.add_node(1, &props(&[("body", "ok")])).unwrap();

    let results = idx.search_with_language("ok", 10, "none").unwrap();
    assert!(!results.is_empty(), "short text should use default 'none'");
}

#[test]
fn none_language_for_identifiers() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english")
        .with_field_analyzer("key", "none")
        .with_field_analyzer("description", "auto_detect");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    idx.add_node(
        1,
        &props(&[
            ("key", "ERR_CONNECTION_REFUSED"),
            (
                "description",
                "Connection to the remote server was refused by the operating system",
            ),
        ]),
    )
    .unwrap();

    // "none" field: exact match (case-insensitive)
    let key_results = idx
        .search_with_language("err_connection_refused", 10, "none")
        .unwrap();
    assert!(
        !key_results.is_empty(),
        "'none' analyzer should match exact identifier"
    );

    // "auto_detect" field: stemmed match
    let desc_results = idx
        .search_with_language("connection", 10, "english")
        .unwrap();
    assert!(
        !desc_results.is_empty(),
        "auto-detected field should be searchable"
    );
}

#[test]
fn mixed_language_documents() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    // English doc (auto-detected)
    idx.add_node(
        1,
        &props(&[(
            "body",
            "the runners are running through the beautiful forest in spring",
        )]),
    )
    .unwrap();

    // Russian doc with override
    idx.add_node(
        2,
        &props(&[
            ("body", "бегущий человек быстро бежал по дороге к реке"),
            ("_language", "russian"),
        ]),
    )
    .unwrap();

    assert_eq!(idx.num_docs().unwrap(), 2);

    // Each doc searchable in its language
    let en = idx.search_with_language("run", 10, "english").unwrap();
    assert!(en.iter().any(|r| r.node_id == 1), "English doc findable");

    let ru = idx.search_with_language("бежать", 10, "russian").unwrap();
    assert!(ru.iter().any(|r| r.node_id == 2), "Russian doc findable");
}

#[test]
fn batch_add_nodes() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    idx.add_nodes_batch(&[
        (
            1,
            props(&[(
                "body",
                "the runners are running through the beautiful forest in spring",
            )]),
        ),
        (
            2,
            props(&[
                ("body", "бегущий человек быстро бежал по дороге к реке"),
                ("_language", "russian"),
            ]),
        ),
    ])
    .unwrap();

    assert_eq!(idx.num_docs().unwrap(), 2);
}

#[test]
fn delete_from_multilang() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    idx.add_node(
        1,
        &props(&[(
            "body",
            "the runners are running through the beautiful forest in spring",
        )]),
    )
    .unwrap();
    assert_eq!(idx.num_docs().unwrap(), 1);

    idx.delete_document(1).unwrap();
    assert_eq!(idx.num_docs().unwrap(), 0);
}

#[test]
fn custom_override_property() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english").with_override_property("lang");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    idx.add_node(
        1,
        &props(&[
            ("body", "бегущий человек быстро бежал по дороге к реке"),
            ("lang", "russian"), // custom property name
        ]),
    )
    .unwrap();

    let results = idx.search_with_language("бежать", 10, "russian").unwrap();
    assert!(!results.is_empty(), "custom override property should work");
}

#[test]
fn field_filter_respects_config() {
    // When field_analyzers is non-empty, only listed fields are indexed
    let dir = tempfile::tempdir().unwrap();
    let config =
        MultiLangConfig::with_default_language("english").with_field_analyzer("title", "english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    idx.add_node(
        1,
        &props(&[
            ("title", "graph database technology"),
            ("internal_notes", "secret information should not be indexed"),
        ]),
    )
    .unwrap();

    // Title is indexed
    let title = idx.search("graph", 10).unwrap();
    assert!(!title.is_empty(), "configured field should be indexed");

    // Internal notes should NOT be indexed (not in field_analyzers)
    let notes = idx.search("secret", 10).unwrap();
    assert!(notes.is_empty(), "unconfigured field should not be indexed");
}

#[test]
fn cascade_priority_explicit_over_override() {
    // Level 1 (explicit) takes priority over level 2 (_language override)
    let dir = tempfile::tempdir().unwrap();
    let config =
        MultiLangConfig::with_default_language("english").with_field_analyzer("title", "none"); // explicit: no stemming
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    idx.add_node(
        1,
        &props(&[
            ("title", "runners running"),
            ("_language", "english"), // override says English
        ]),
    )
    .unwrap();

    // Explicit "none" should win — no stemming applied
    // So "run" should NOT match "runners"
    let results = idx.search_with_language("run", 10, "none").unwrap();
    let has_match = results.iter().any(|r| r.node_id == 1);
    // With "none", "runners" is indexed as "runners", not "run"
    // Searching for "run" with "none" tokenizer gives term "run"
    // which doesn't match "runners"
    assert!(
        !has_match,
        "explicit 'none' should override _language 'english'"
    );
}

/// Ukrainian default language — indexing + stemmed search via MultiLanguageTextIndex.
///
/// Uses `default_language = "ukrainian"`. Documents are added via `add_node` (the
/// normal path). Search uses `search_with_language("ukrainian")` which must apply the
/// same Snowball Ukrainian stemmer at query time, matching the indexed stems.
///
/// "книга" (book) → stem "книг".  Searching for "книга" should find node 1 because
/// the query is also stemmed to "книг" before lookup.
#[test]
fn ukrainian_default_language_stemmed_search() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("ukrainian");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    idx.add_node(1, &props(&[("body", "книга про історію міста")]))
        .unwrap();
    idx.add_node(2, &props(&[("body", "кішка сидить на дивані")]))
        .unwrap();

    // Query "книга" → stemmed to "книг" at query time → matches doc 1
    let results = idx.search_with_language("книга", 10, "ukrainian").unwrap();
    assert_eq!(
        results.len(),
        1,
        "Ukrainian stemmer: 'книга' should match indexed 'книга' (both stem to 'книг')"
    );
    assert_eq!(results[0].node_id, 1);

    // Unrelated query should not match
    let no_match = idx
        .search_with_language("автомобіль", 10, "ukrainian")
        .unwrap();
    assert!(no_match.is_empty(), "unrelated term should not match");
}

/// Ukrainian auto-detect: document with Ukrainian text, no explicit language set.
///
/// When `default_language = "english"` but the document text is Ukrainian, whatlang
/// auto-detection should kick in and index with the Ukrainian pipeline. Searching
/// with explicit `language="ukrainian"` must find it.
#[test]
fn ukrainian_auto_detect_indexes_with_ukrainian_stemmer() {
    let dir = tempfile::tempdir().unwrap();
    // Default is english — but Ukrainian text will be auto-detected
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    // Distinctly Ukrainian text — whatlang should detect Lang::Ukr
    idx.add_node(
        1,
        &props(&[("body", "Україна розташована у Східній Європі")]),
    )
    .unwrap();

    // Searching with Ukrainian stemmer should find the node
    let results = idx
        .search_with_language("Україна", 10, "ukrainian")
        .unwrap();
    assert!(
        !results.is_empty(),
        "auto-detected Ukrainian text should be findable via ukrainian search"
    );
}

/// search_with_highlights on Ukrainian default-language index returns results.
///
/// This exercises Path A of TextService (non-fuzzy, no explicit language):
/// MultiLanguageTextIndex.search_with_highlights → search_with_highlights_and_language
/// with `default_language = "ukrainian"`.
#[test]
fn ukrainian_search_with_highlights() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("ukrainian");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    idx.add_node(
        1,
        &props(&[("body", "бібліотека програмного забезпечення")]),
    )
    .unwrap();
    idx.add_node(2, &props(&[("body", "рецепти приготування їжі")]))
        .unwrap();

    // "бібліотек" is stem of "бібліотека" — Path A queries via search_with_highlights
    let results = idx.search_with_highlights("бібліотека", 10).unwrap();
    assert!(
        !results.is_empty(),
        "search_with_highlights on Ukrainian index should find 'бібліотека'"
    );
    assert_eq!(results[0].node_id, 1);

    // Unrelated query
    let no = idx.search_with_highlights("автомобіль", 10).unwrap();
    assert!(no.is_empty());
}

#[test]
fn empty_properties_skipped() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();

    // Empty properties — should not crash, should not add doc
    idx.add_node(1, &props(&[])).unwrap();
    assert_eq!(
        idx.num_docs().unwrap(),
        0,
        "empty node should not be indexed"
    );
}

/// One batch replaces the upserted documents and takes out the removed ones
/// together; a removal of a node the index does not hold changes nothing.
#[test]
fn a_batch_upserts_and_removes_in_one_commit() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();
    idx.add_nodes_batch(&[
        (1, props(&[("body", "old words")])),
        (2, props(&[("body", "doomed text")])),
    ])
    .unwrap();

    idx.apply_changes(&[(1, props(&[("body", "fresh words")]))], &[2, 99])
        .unwrap();

    assert_eq!(idx.num_docs().unwrap(), 1);
    assert!(idx.contains(1).unwrap());
    assert!(!idx.contains(2).unwrap(), "the removed node is gone");
    assert!(
        idx.search("old", 10).unwrap().is_empty(),
        "the old text is replaced"
    );
    assert_eq!(idx.search("fresh", 10).unwrap().len(), 1);
    assert!(idx.search("doomed", 10).unwrap().is_empty());
}

/// A batch whose removals name only nodes the index does not hold leaves
/// the index exactly as it was.
#[test]
fn removing_nodes_the_index_does_not_hold_changes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();
    idx.add_node(1, &props(&[("body", "kept")])).unwrap();

    idx.apply_changes(&[], &[7, 8]).unwrap();

    assert_eq!(idx.num_docs().unwrap(), 1);
    assert!(idx.contains(1).unwrap());
    assert!(!idx.contains(7).unwrap());
}

/// Replacing the whole index drops every document not listed, so a rebuild
/// from the store leaves nothing of a node deleted meanwhile.
#[test]
fn replace_all_drops_documents_not_listed() {
    let dir = tempfile::tempdir().unwrap();
    // This tests replacement, not detection of an ambiguous short fragment.
    let config =
        MultiLangConfig::with_default_language("english").with_field_analyzer("body", "english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();
    idx.add_nodes_batch(&[
        (1, props(&[("body", "stays here")])),
        (2, props(&[("body", "deleted meanwhile")])),
    ])
    .unwrap();

    idx.replace_all(&[(1, props(&[("body", "stays here")]))])
        .unwrap();

    assert_eq!(idx.num_docs().unwrap(), 1);
    assert!(!idx.contains(2).unwrap());
    assert!(idx.search("deleted", 10).unwrap().is_empty());
    assert_eq!(idx.search("stays", 10).unwrap().len(), 1);
}

/// Scores of `query` by node over the index alone.
fn scores(
    idx: &MultiLanguageTextIndex,
    query: &str,
    pending: &PendingDocuments,
) -> Vec<(u64, f32)> {
    let mut hits: Vec<(u64, f32)> = idx
        .find(terms(query), Matches::All, pending, None, &mut Unmetered)
        .unwrap()
        .into_iter()
        .map(|hit| (hit.node_id, hit.score))
        .collect();
    hits.sort_by_key(|(id, _)| *id);
    hits
}

/// An index of `docs` at `idx` under `dir`. Not at `dir` itself, which the
/// creation would remove first: for that moment the name of a temporary
/// directory is free, and another test process may take it.
fn fresh(dir: &std::path::Path, docs: &[(u64, &str)]) -> MultiLanguageTextIndex {
    let dir = dir.join("idx");
    let config = MultiLangConfig::with_default_language("english");
    let mut idx =
        MultiLanguageTextIndex::create_scratch(&dir, 15_000_000, config, Default::default())
            .unwrap();
    let docs: Vec<_> = docs
        .iter()
        .map(|(id, body)| (*id, props(&[("body", body)])))
        .collect();
    idx.add_nodes_batch(&docs).unwrap();
    idx
}

/// The current projection keeps no birth times, so a birth-filtered read
/// through its inner index is refused rather than answered as if every
/// document were born at zero.
#[test]
fn a_birth_filtered_read_of_the_current_projection_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let idx = fresh(dir.path(), &[(1, "graph database")]);
    assert!(matches!(
        idx.inner().search_at("graph", 10, u64::MAX),
        Err(TextSearchError::BirthTimesUnknown)
    ));
}

fn assert_same_scores(a: &[(u64, f32)], b: &[(u64, f32)]) {
    assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
    for ((ia, sa), (ib, sb)) in a.iter().zip(b) {
        assert_eq!(ia, ib, "{a:?} vs {b:?}");
        assert!((sa - sb).abs() < 1e-5, "{a:?} vs {b:?}");
    }
}

/// Scores count the documents the index holds, not the ones it replaced or
/// removed: an index that rewrote its documents ranks exactly as one built
/// from the final documents, although Tantivy still holds the old ones until
/// their segments merge.
#[test]
fn replaced_documents_leave_the_statistics() {
    let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut rewritten = fresh(
        dirs.0.path(),
        &[(1, "rust graph rust"), (2, "rust engine"), (3, "rust")],
    );
    rewritten
        .apply_changes(&[(1, props(&[("body", "python scripts")]))], &[3])
        .unwrap();
    rewritten
        .apply_changes(&[(4, props(&[("body", "graph rust database")]))], &[])
        .unwrap();
    let built = fresh(
        dirs.1.path(),
        &[
            (1, "python scripts"),
            (2, "rust engine"),
            (4, "graph rust database"),
        ],
    );

    for query in ["rust", "graph", "python"] {
        assert_same_scores(
            &scores(&rewritten, query, &PendingDocuments::none()),
            &scores(&built, query, &PendingDocuments::none()),
        );
    }
}

/// Merging the segments that held replaced and removed documents changes no
/// score, and neither does reopening the merged index: the statistics are
/// the final documents' through merge and restart alike.
#[test]
fn merged_and_reopened_segments_keep_the_final_statistics() {
    let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut rewritten = fresh(
        dirs.0.path(),
        &[(1, "rust graph rust"), (2, "rust engine"), (3, "rust")],
    );
    for round in 0..6 {
        let body = if round % 2 == 0 {
            "python scripts"
        } else {
            "rust graph"
        };
        rewritten
            .apply_changes(&[(1, props(&[("body", body)]))], &[])
            .unwrap();
    }
    rewritten.apply_changes(&[], &[3]).unwrap();
    rewritten
        .apply_changes(&[(4, props(&[("body", "graph rust database")]))], &[])
        .unwrap();
    let built = fresh(
        dirs.1.path(),
        &[
            (1, "rust graph"),
            (2, "rust engine"),
            (4, "graph rust database"),
        ],
    );
    let queries = ["rust", "graph", "python", "database"];
    let expected: Vec<_> = queries
        .iter()
        .map(|q| scores(&built, q, &PendingDocuments::none()))
        .collect();

    let segments = rewritten.inner().index.searchable_segment_ids().unwrap();
    assert!(segments.len() > 1, "the rewrites left several segments");
    rewritten
        .inner_mut()
        .writer
        .merge(&segments)
        .wait()
        .unwrap();
    rewritten.inner_mut().reader.reload().unwrap();
    assert_eq!(
        rewritten
            .inner()
            .index
            .searchable_segment_ids()
            .unwrap()
            .len(),
        1
    );
    for (query, expected) in queries.iter().zip(&expected) {
        assert_same_scores(
            &scores(&rewritten, query, &PendingDocuments::none()),
            expected,
        );
    }

    drop(rewritten);
    let config = MultiLangConfig::with_default_language("english");
    let path = dirs.0.path().join("idx");
    let reopened = MultiLanguageTextIndex::open_or_create(&path, 15_000_000, config).unwrap();
    for (query, expected) in queries.iter().zip(&expected) {
        assert_same_scores(
            &scores(&reopened, query, &PendingDocuments::none()),
            expected,
        );
    }
}

/// Every form of the documented query language matches what it says, and the
/// same on the index and on pending documents: fuzzy words within their
/// distance, exact phrases and slop, AND / OR / NOT with parentheses,
/// prefixes and boosts, each word analyzed as the documents were.
#[test]
fn the_query_language_matches_on_the_index_and_on_pending_documents() {
    let docs: [(u64, &str); 4] = [
        (1, "raft consensus algorithm for distributed systems"),
        (2, "paxos consensus in distributed databases"),
        (3, "zookeeper raft coordination"),
        (4, "consensus raft cooking"),
    ];
    let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let indexed = fresh(dirs.0.path(), &docs);
    let empty = fresh(dirs.1.path(), &[]);
    let pending = empty
        .pending(
            Some(&[]),
            &docs
                .iter()
                .map(|(id, body)| (*id, props(&[("body", body)])))
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let check = |query: &str, expected: &[u64]| {
        let mut on_index = found(&indexed, query, &PendingDocuments::none());
        on_index.sort_unstable();
        let mut on_pending = found(&empty, query, &pending);
        on_pending.sort_unstable();
        assert_eq!(on_index, expected, "{query} over the index");
        assert_eq!(on_pending, expected, "{query} over pending documents");
    };
    check("konsensus~2", &[1, 2, 4]);
    check("consensos~1", &[1, 2, 4]);
    check("kansensos~1", &[]);
    check("\"raft consensus\"", &[1]);
    check("\"consensus raft\"", &[4]);
    check("\"raft algorithm\"~1", &[1]);
    check("\"raft algorithm\"", &[]);
    check("raft AND (consensus OR paxos) NOT zookeeper", &[1, 4]);
    check("paxos OR zookeeper", &[2, 3]);
    check("distribut*", &[1, 2]);
    check("NOT raft", &[2]);
    // Stemmed as the documents were: "systems" was stored as "system".
    check("system", &[1]);
    // A boost reorders, it does not filter.
    check("paxos^3 OR raft", &[1, 2, 3, 4]);
    let score_of = |query: &str, node: u64| {
        scores(&indexed, query, &PendingDocuments::none())
            .into_iter()
            .find(|(id, _)| *id == node)
            .map(|(_, score)| score)
            .unwrap()
    };
    let plain = score_of("paxos OR raft", 2);
    let boosted = score_of("paxos^10 OR raft", 2);
    assert!(
        (boosted - 10.0 * plain).abs() < 1e-3 * boosted,
        "{plain} x10 vs {boosted}"
    );
}

/// A malformed query is refused, not searched as words.
#[test]
fn a_malformed_query_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let idx = fresh(dir.path(), &[(1, "raft consensus")]);
    assert!(matches!(
        idx.find(
            terms("(raft"),
            Matches::All,
            &PendingDocuments::none(),
            None,
            &mut Unmetered
        ),
        Err(TextSearchError::QuerySyntax(_))
    ));
}

/// A search with pending documents ranks as the index holding the final
/// documents would: the superseded ones leave the statistics and the pending
/// ones join them.
#[test]
fn pending_documents_score_as_the_final_corpus() {
    let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let behind = fresh(
        dirs.0.path(),
        &[(1, "rust graph"), (2, "rust engine"), (3, "java beans")],
    );
    let pending = behind
        .pending(
            Some(&[1, 3, 5]),
            &[
                (1, props(&[("body", "python scripts")])),
                (5, props(&[("body", "rust rust database")])),
            ],
        )
        .unwrap();
    let built = fresh(
        dirs.1.path(),
        &[
            (1, "python scripts"),
            (2, "rust engine"),
            (5, "rust rust database"),
        ],
    );

    for query in ["rust", "python", "database", "java"] {
        assert_same_scores(
            &scores(&behind, query, &pending),
            &scores(&built, query, &PendingDocuments::none()),
        );
    }
}

/// Documents replacing others rank as the index holding the final ones would,
/// wherever the replaced one was: in the index alone (2), in the index and
/// among those read (1), among those read alone (5); one replaced by nothing
/// is gone (3). Without the index's own documents the same holds of those
/// read. Bug prevented: a node counted once as read and again as replaced.
#[test]
fn replacing_documents_score_as_the_final_corpus() {
    let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let behind = fresh(
        dirs.0.path(),
        &[
            (1, "rust graph"),
            (2, "rust engine"),
            (3, "java beans"),
            (4, "rust java"),
        ],
    );
    let documents = |docs: &[(u64, &str)]| {
        let view = behind.view().unwrap();
        let texts = docs.iter().map(|(id, text)| (*id, *text, None));
        view.documents("body", texts, ample()).unwrap()
    };
    let own: Arc<[u64]> = [1, 2, 3, 5].into();
    let replacement = [(1, "python graph"), (2, "graph graph"), (5, "rust")];

    let read = documents(&[(1, "java scripts"), (5, "java database")]);
    let some = PendingDocuments::reading(Some([1, 5].into()), read)
        .replacing(Arc::clone(&own), documents(&replacement));
    let read = documents(&[(1, "java scripts"), (4, "rust java"), (5, "java database")]);
    let every = PendingDocuments::reading(None, read).replacing(own, documents(&replacement));

    let mut last = replacement.to_vec();
    last.push((4, "rust java"));
    let built = fresh(dirs.1.path(), &last);
    for query in ["rust", "graph", "python", "java", "scripts", "beans"] {
        let expected = scores(&built, query, &PendingDocuments::none());
        assert_same_scores(&scores(&behind, query, &some), &expected);
        assert_same_scores(&scores(&behind, query, &every), &expected);
    }
}

/// The memory documents hold stays charged to the query for as long as any
/// clone of them is there, and grows with their text. None hold nothing, nor
/// do empty texts or those of a property the index leaves out: no writer is
/// made for them, so a query with no memory left has them too.
#[test]
fn read_documents_charge_the_memory_they_hold() {
    let dir = tempfile::tempdir().unwrap();
    let idx = fresh(dir.path(), &[]);
    let budget = Arc::new(QueryBudget::new(1 << 30));
    let held = |body: &str| {
        let doc = core::iter::once((1, body, None));
        let charge = budget.hold_for_query(0).unwrap();
        let made = idx.view().unwrap().documents("body", doc, charge);
        let made = made.unwrap();
        let held = budget.memory_used();
        let clone = made.clone();
        drop(made);
        assert_eq!(budget.memory_used(), held, "a clone holds the same");
        drop(clone);
        assert_eq!(budget.memory_used(), 0);
        held
    };
    // Three bytes a word: the counts of the words take more than the text.
    let words: Vec<String> = (0..100).map(|n| format!("w{n:02}")).collect();
    let text = words.join(" ");
    assert_eq!(text.len(), 399);
    assert!(held("graph") > 0);
    let entries = (100 * (size_of::<(String, u64)>() + 3)) as u64;
    assert!(held(&text) > held("graph") + entries);

    let nothing = Arc::new(QueryBudget::new(0));
    let view = idx.view().unwrap();
    let empty: [&[(u64, &str)]; 2] = [&[], &[(1, ""), (2, "")]];
    for texts in empty {
        let charge = nothing.hold_for_query(0).unwrap();
        let texts = texts.iter().map(|(id, text)| (*id, *text, None));
        let made = view.documents("body", texts, charge);
        made.unwrap();
    }
    let charge = nothing.hold_for_query(0).unwrap();
    let language = core::iter::once((1, "english", None));
    let made = view.documents("_language", language, charge);
    made.unwrap();
}

/// Which property may name the language of a field's text, and which
/// properties are text: an analyzer named for the field leaves nothing to the
/// node, and the naming property is text only where an analyzer names it.
#[test]
fn an_analyzer_named_for_a_field_leaves_no_language_to_the_node() {
    let mut config = MultiLangConfig::with_default_language("english");
    config.language_override_property = "lang".into();
    assert_eq!(config.language_property("body"), Some("lang"));
    assert!(config.indexes("body") && !config.indexes("lang"));

    let analyzers = [
        ("body", "auto_detect"),
        ("title", "german"),
        ("lang", "none"),
    ];
    config.field_analyzers = props(&analyzers);
    assert_eq!(config.language_property("body"), Some("lang"));
    assert_eq!(config.language_property("title"), None);
    assert_eq!(config.language_property("lang"), None);
    assert!(config.indexes("lang") && !config.indexes("note"));
}

/// Documents that do not fit the query's memory are refused as such,
/// whichever step of making them needed more, and leave nothing charged; the
/// charge never passes the limit, and a limit it fits is enough.
#[test]
fn read_documents_are_refused_before_they_pass_the_limit() {
    let dir = tempfile::tempdir().unwrap();
    let idx = fresh(dir.path(), &[]);
    let docs: Vec<_> = (0..40)
        .map(|id| {
            let words: Vec<String> = (0..500).map(|n| format!("w{id}x{n}")).collect();
            (id, words.join(" "))
        })
        .collect();
    let make = |limit: u64| {
        let budget = Arc::new(QueryBudget::new(limit));
        let charge = budget.hold_for_query(0).unwrap();
        let view = idx.view().unwrap();
        let texts = docs.iter().map(|(id, text)| (*id, text, None));
        let made = view.documents("body", texts, charge);
        let held = budget.memory_used();
        assert!(held <= limit);
        if made.is_err() {
            assert_eq!(held, 0, "a refusal returns everything");
        }
        made
    };
    let mut refused = 0;
    // From where the writer alone is refused.
    let mut limit = (9 << 20) + (256 << 10);
    while let Err(e) = make(limit) {
        assert!(
            matches!(e, TextSearchError::Budget(BudgetStop::Memory { .. })),
            "{limit}: {e}"
        );
        refused += 1;
        limit += 512 << 10;
        assert!(limit < 256 << 20, "never enough");
    }
    assert!(refused > 5, "refused at one step only: {refused}");
}

fn terms(query: &str) -> TextRequest<'_> {
    TextRequest::Terms {
        query,
        language: None,
        snippets: false,
    }
}

fn found(idx: &MultiLanguageTextIndex, query: &str, pending: &PendingDocuments) -> Vec<u64> {
    let mut ids: Vec<u64> = idx
        .find(terms(query), Matches::All, pending, None, &mut Unmetered)
        .unwrap()
        .into_iter()
        .map(|hit| hit.node_id)
        .collect();
    ids.sort_unstable();
    ids
}

/// A node written since the index's position is answered from its current
/// document: the stale indexed text no longer matches, the new one does, and
/// a node removed since matches nothing; the index answers for every other
/// node.
#[test]
fn pending_documents_stand_in_for_the_index_own() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();
    idx.add_nodes_batch(&[
        (1, props(&[("body", "stale words about graphs")])),
        (2, props(&[("body", "removed words about graphs")])),
        (3, props(&[("body", "untouched words about graphs")])),
    ])
    .unwrap();

    // Node 1 now holds other text, node 2 was deleted, node 4 is new.
    let pending = idx
        .pending(
            Some(&[1, 2, 4]),
            &[
                (1, props(&[("body", "fresh words about vectors")])),
                (4, props(&[("body", "brand new graphs")])),
            ],
        )
        .unwrap();

    assert_eq!(found(&idx, "graphs", &pending), [3, 4]);
    assert_eq!(found(&idx, "vectors", &pending), [1]);
    assert_eq!(found(&idx, "stale", &pending), Vec::<u64>::new());
    assert_eq!(found(&idx, "removed", &pending), Vec::<u64>::new());
    // Nothing pending: the index alone, stale text included.
    assert_eq!(found(&idx, "graphs", &PendingDocuments::none()), [1, 2, 3]);
}

/// When which nodes changed is not known, the index answers for none of them
/// and the pending documents are the whole answer.
#[test]
fn unknown_superseded_nodes_leave_the_index_out() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();
    idx.add_node(1, &props(&[("body", "graphs in the index")]))
        .unwrap();

    let pending = idx
        .pending(None, &[(5, props(&[("body", "graphs in the store")]))])
        .unwrap();

    assert_eq!(found(&idx, "graphs", &pending), [5]);
}

/// A pending document is scored with the index's corpus statistics, so the
/// same text ranks the same whether the index or the pending segment holds
/// it, and the merged list is in one score order.
#[test]
fn pending_documents_score_on_the_index_scale() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();
    idx.add_nodes_batch(&[
        (1, props(&[("body", "rust graph engine")])),
        (2, props(&[("body", "python scripts")])),
        (3, props(&[("body", "java beans")])),
    ])
    .unwrap();

    let pending = idx
        .pending(Some(&[9]), &[(9, props(&[("body", "rust graph engine")]))])
        .unwrap();
    let hits = idx
        .find(terms("rust"), Matches::All, &pending, None, &mut Unmetered)
        .unwrap();

    assert_eq!(hits.len(), 2);
    assert!(
        (hits[0].score - hits[1].score).abs() < 1e-6,
        "identical text scores alike in the index and the pending segment: {hits:?}"
    );
}

/// A search for every match reports each document it scores, so a
/// cancelled query stops inside the segment rather than after scoring it
/// whole, and a search under no stop answers every match.
#[test]
fn a_search_for_every_match_stops_with_its_budget() {
    use coordinode_core::budget::{BatchedWork, BudgetStop, QueryBudget};
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();
    let docs: Vec<_> = (1..=2_000u64)
        .map(|i| (i, props(&[("body", "graph engine")])))
        .collect();
    idx.add_nodes_batch(&docs).unwrap();

    let budget = QueryBudget::new(64 << 20);
    budget.cancel();
    let mut batch = BatchedWork::new(&budget);
    let stopped = idx.find(
        terms("graph"),
        Matches::All,
        &PendingDocuments::none(),
        None,
        &mut batch,
    );
    assert!(
        matches!(stopped, Err(TextSearchError::Budget(BudgetStop::Cancelled))),
        "{stopped:?}"
    );
    assert!(
        budget.work_done() < 2_000,
        "stopped inside the segment: {} documents",
        budget.work_done()
    );

    assert_eq!(found(&idx, "graph", &PendingDocuments::none()).len(), 2_000);
}

/// `Matches::Top` keeps the best `n` of the merged list; `Matches::All`
/// keeps every match, as a membership filter needs.
#[test]
fn matches_bound_the_merged_list() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();
    idx.add_nodes_batch(&[
        (1, props(&[("body", "graph")])),
        (2, props(&[("body", "graph graph graph")])),
    ])
    .unwrap();
    let pending = idx
        .pending(Some(&[3]), &[(3, props(&[("body", "graph graph")]))])
        .unwrap();

    let top = idx
        .find(
            terms("graph"),
            Matches::Top(2),
            &pending,
            None,
            &mut Unmetered,
        )
        .unwrap();
    assert_eq!(top.len(), 2);
    assert!(top[0].score >= top[1].score, "best first: {top:?}");
    assert_eq!(found(&idx, "graph", &pending), [1, 2, 3]);
}

/// Node ids of the three hits [`best_past_a_skippable_block`] tells apart.
const SHORT: u64 = 1_001;
const FREQUENT: u64 = 1_002;
const EARLIER: u64 = 1_003;

/// `tf` times the word searched for, padded to `len` words.
fn hit(tf: usize, len: usize) -> String {
    let words = std::iter::repeat_n("hit", tf).chain(std::iter::repeat_n("pad", len - tf));
    words.collect::<Vec<_>>().join(" ")
}

/// Node ids with their scores, best first.
type Scored = Vec<(u64, f32)>;

/// The best match of a corpus whose mean field length is `corpus_mean`, held
/// by a segment built at `build_mean`, by a search for the best one and by
/// one for every match.
///
/// The segment holds two full postings blocks of the searched word. The first
/// has [`EARLIER`] (2 hits in 20 words), the second [`SHORT`] (1 in 4) and
/// [`FREQUENT`] (3 in 32); every other hit scores below these at either mean.
/// `beside` and `after` are (documents, words in each) without the word, in
/// that segment and in a second one: they set the means and nothing else.
fn best_past_a_skippable_block(
    build_mean: f32,
    beside: (u64, usize),
    corpus_mean: f32,
    after: (u64, usize),
) -> (Scored, Scored) {
    /// Documents in a full postings block, the unit a search skips.
    const BLOCK: u64 = 128;
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("none");
    let mut idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();
    let without = |first: u64, (count, len): (u64, usize)| {
        (first..first + count).map(move |id| (id, props(&[("body", &hit(0, len))])))
    };
    let mut target: Vec<(u64, HashMap<String, String>)> = (0..2 * BLOCK)
        .map(|at| {
            let (id, body) = match at {
                0 => (EARLIER, hit(2, 20)),
                BLOCK => (SHORT, hit(1, 4)),
                at if at == BLOCK + 1 => (FREQUENT, hit(3, 32)),
                at => (at, hit(1, 32)),
            };
            (id, props(&[("body", &body)]))
        })
        .collect();
    target.extend(without(10_000, beside));
    idx.add_nodes_batch(&target).unwrap();
    idx.add_nodes_batch(&without(20_000, after).collect::<Vec<_>>())
        .unwrap();

    // The case is about a segment whose mean is not the corpus's.
    let inner = idx.inner();
    let searcher = inner.searcher().unwrap();
    let sizes: Vec<(u64, u64)> = searcher
        .segment_readers()
        .iter()
        .map(|segment| {
            let postings = segment.inverted_index(inner.body_field).unwrap();
            (postings.total_num_tokens(), u64::from(segment.max_doc()))
        })
        .collect();
    let mean = |tokens: u64, docs: u64| tokens as f32 / docs as f32;
    assert_eq!(sizes.len(), 2, "one segment per batch");
    assert!(sizes.iter().any(|(t, d)| mean(*t, *d) == build_mean));
    let (tokens, docs) = sizes.iter().fold((0u64, 0u64), |(t, d), (tokens, docs)| {
        (t + tokens, d + docs)
    });
    assert_eq!(mean(tokens, docs), corpus_mean);

    let best = |matches| -> Vec<(u64, f32)> {
        idx.find(
            terms("hit"),
            matches,
            &PendingDocuments::none(),
            None,
            &mut Unmetered,
        )
        .unwrap()
        .into_iter()
        .take(1)
        .map(|hit| (hit.node_id, hit.score))
        .collect()
    };
    (best(Matches::Top(1)), best(Matches::All))
}

/// The hit a block was summed up by when its segment was built is not its
/// best one once the corpus's documents are longer: a search for the best
/// match still finds the block's now better hit.
#[test]
fn the_best_match_survives_a_corpus_of_longer_documents() {
    // 1128 documents of 9024 words, then 48 of 1380.
    let (top, all) = best_past_a_skippable_block(8.0, (872, 1), 64.0, (48, 1380));
    assert_eq!(all[0].0, FREQUENT);
    assert_eq!(top, all);
}

/// The same with the corpus's documents shorter than the segment's.
#[test]
fn the_best_match_survives_a_corpus_of_shorter_documents() {
    // 280 documents of 17920 words, then 2240 of one.
    let (top, all) = best_past_a_skippable_block(64.0, (24, 407), 8.0, (2240, 1));
    assert_eq!(all[0].0, SHORT);
    assert_eq!(top, all);
}

/// Matches of one score rank by node id, whatever order the index holds them
/// in, also where the list is cut.
#[test]
fn equal_scores_rank_by_node_id_where_the_list_is_cut() {
    let dir = tempfile::tempdir().unwrap();
    let idx = fresh(dir.path(), &[(9, "graph"), (3, "graph"), (5, "graph")]);
    let ids = |matches| -> Vec<u64> {
        idx.find(
            terms("graph"),
            matches,
            &PendingDocuments::none(),
            None,
            &mut Unmetered,
        )
        .unwrap()
        .into_iter()
        .map(|hit| hit.node_id)
        .collect()
    };
    assert_eq!(ids(Matches::All), [3, 5, 9]);
    assert_eq!(ids(Matches::Top(2)), [3, 5]);
}

/// The mean field length alone reorders two matches: the same hits, as many
/// documents and as many of them matching, asked before and after the other
/// documents are rewritten to another length. At both means the best match
/// alone is the head of the whole ranking.
#[test]
fn the_mean_length_alone_reorders_the_same_matches() {
    // (words beside the hits, then other documents, their length before and
    // after), the best at the first mean and at the second.
    for (beside, others, before, after, first, second) in [
        // A mean of 8, then of 64.
        ((872u64, 1usize), 48u64, 8usize, 1_380usize, SHORT, FREQUENT),
        // A mean of 64, then of 8.
        ((24, 407), 2_240, 64, 1, FREQUENT, SHORT),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let config = MultiLangConfig::with_default_language("none");
        let mut idx = MultiLanguageTextIndex::create_scratch(
            &dir.path().join("idx"),
            15_000_000,
            config,
            Default::default(),
        )
        .unwrap();
        let without = |from: u64, count: u64, len: usize| -> Vec<(u64, HashMap<String, String>)> {
            (from..from + count)
                .map(|id| (id, props(&[("body", &hit(0, len))])))
                .collect()
        };
        let mut hits: Vec<(u64, HashMap<String, String>)> = (0..256)
            .map(|at| {
                let (id, body) = match at {
                    0 => (EARLIER, hit(2, 20)),
                    128 => (SHORT, hit(1, 4)),
                    129 => (FREQUENT, hit(3, 32)),
                    at => (at, hit(1, 32)),
                };
                (id, props(&[("body", &body)]))
            })
            .collect();
        hits.extend(without(10_000, beside.0, beside.1));
        idx.add_nodes_batch(&hits).unwrap();

        let ranked = |idx: &MultiLanguageTextIndex, matches| -> Vec<(u64, f32)> {
            idx.find(
                terms("hit"),
                matches,
                &PendingDocuments::none(),
                None,
                &mut Unmetered,
            )
            .unwrap()
            .into_iter()
            .map(|hit| (hit.node_id, hit.score))
            .collect()
        };
        for (len, best) in [(before, first), (after, second)] {
            idx.add_nodes_batch(&without(20_000, others, len)).unwrap();
            let all = ranked(&idx, Matches::All);
            assert_eq!(all.len(), 256);
            assert_eq!(all[0].0, best, "others of {len} words");
            for n in [1, 2, 3, 100] {
                assert_eq!(ranked(&idx, Matches::Top(n)), all[..n], "the best {n}");
            }
        }
    }
}

/// Equal scores rank by node id across the index and the pending documents,
/// in the whole list and where it is cut on either side.
#[test]
fn equal_scores_rank_by_node_id_across_the_pending_documents() {
    let dir = tempfile::tempdir().unwrap();
    let idx = fresh(dir.path(), &[(9, "graph"), (3, "graph"), (7, "graph")]);
    let pending = idx
        .pending(
            Some(&[8, 2, 5]),
            &[
                (8, props(&[("body", "graph")])),
                (5, props(&[("body", "graph")])),
                (2, props(&[("body", "graph")])),
            ],
        )
        .unwrap();
    let ids = |matches| -> Vec<u64> {
        idx.find(terms("graph"), matches, &pending, None, &mut Unmetered)
            .unwrap()
            .into_iter()
            .map(|hit| hit.node_id)
            .collect()
    };
    let all = [2, 3, 5, 7, 8, 9];
    assert_eq!(ids(Matches::All), all);
    for n in 0..=all.len() {
        assert_eq!(ids(Matches::Top(n)), all[..n], "the best {n}");
    }
}

/// Snippets of a pending document come from its current text.
#[test]
fn pending_documents_carry_snippets() {
    let dir = tempfile::tempdir().unwrap();
    let config = MultiLangConfig::with_default_language("english");
    let idx = MultiLanguageTextIndex::open_or_create(dir.path(), 15_000_000, config).unwrap();
    let pending = idx
        .pending(Some(&[1]), &[(1, props(&[("body", "a fresh graph")]))])
        .unwrap();

    let hits = idx
        .find(
            TextRequest::Terms {
                query: "graph",
                language: None,
                snippets: true,
            },
            Matches::Top(10),
            &pending,
            None,
            &mut Unmetered,
        )
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert!(
        hits[0].snippet_html.contains("<b>graph</b>"),
        "{:?}",
        hits[0].snippet_html
    );
}

/// A write that fails leaves the statistics describing only what readers
/// see: searched with the failed document as a pending one, the index ranks
/// as one built from the committed and the pending documents, rather than
/// counting the failed document twice.
#[test]
fn a_failed_write_leaves_no_trace_in_the_statistics() {
    let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let path = dirs.0.path().join("idx");
    let mut idx = MultiLanguageTextIndex::create_scratch(
        &path,
        15_000_000,
        MultiLangConfig::with_default_language("english"),
        Default::default(),
    )
    .unwrap();
    idx.add_node(1, &props(&[("body", "graph engine")]))
        .unwrap();
    std::fs::remove_dir_all(&path).unwrap();
    assert!(idx.add_node(2, &props(&[("body", "graph lost")])).is_err());

    let pending = idx
        .pending(Some(&[2]), &[(2, props(&[("body", "graph lost")]))])
        .unwrap();
    let built = fresh(dirs.1.path(), &[(1, "graph engine"), (2, "graph lost")]);
    for query in ["graph", "lost", "engine"] {
        assert_same_scores(
            &scores(&idx, query, &pending),
            &scores(&built, query, &PendingDocuments::none()),
        );
    }
}

/// A write that fails on storage the index can no longer reach returns an
/// error every time it is retried, rather than panicking once the writer
/// was lost to the failed rollback of an earlier attempt.
#[test]
fn writes_to_a_lost_directory_keep_failing_without_a_panic() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("idx");
    let mut idx = MultiLanguageTextIndex::create_scratch(
        &path,
        15_000_000,
        MultiLangConfig::default(),
        Default::default(),
    )
    .unwrap();
    idx.add_node(1, &props(&[("body", "graph engine")]))
        .unwrap();
    std::fs::remove_dir_all(&path).unwrap();
    for attempt in 0..3 {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            idx.add_node(2, &props(&[("body", "lost write")]))
        }));
        assert!(outcome.is_ok(), "attempt {attempt} panicked");
        assert!(
            outcome.is_ok_and(|result| result.is_err()),
            "attempt {attempt} succeeded"
        );
    }
}

/// Scores of `query` by node, leaving `exclude`'s documents out.
fn scores_without(idx: &MultiLanguageTextIndex, query: &str, exclude: Scope) -> Vec<(u64, f32)> {
    let mut hits: Vec<(u64, f32)> = idx
        .find(
            terms(query),
            Matches::All,
            &PendingDocuments::none(),
            Some(exclude),
            &mut Unmetered,
        )
        .unwrap()
        .into_iter()
        .map(|hit| (hit.node_id, hit.score))
        .collect();
    hits.sort_by_key(|(id, _)| *id);
    hits
}

/// An index holding both interpretations of a change answers each exactly:
/// leaving the gained documents out ranks as an index of the facts in force
/// alone, leaving the retired ones out as an index of the change alone, so
/// neither side's documents leak into the other's matches or statistics.
#[test]
fn each_interpretation_ranks_as_its_own_index() {
    let dirs = (
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
        tempfile::tempdir().unwrap(),
    );
    let shared = [(1, "rust graph rust"), (2, "rust engine")];
    let retired = (3, "rust graph");
    let gained = (4, "graph graph store");
    let mut both = MultiLanguageTextIndex::create_scratch(
        &dirs.0.path().join("idx"),
        15_000_000,
        MultiLangConfig::with_default_language("english"),
        Default::default(),
    )
    .unwrap();
    let mut upserts: Vec<ScopedUpsert> = shared
        .iter()
        .map(|(id, body)| (*id, props(&[("body", body)]), Scope::Shared))
        .collect();
    upserts.push((retired.0, props(&[("body", retired.1)]), Scope::Retired));
    upserts.push((gained.0, props(&[("body", gained.1)]), Scope::Gained));
    both.apply_scoped_changes(&upserts, &[]).unwrap();

    let mut in_force = shared.to_vec();
    in_force.push(retired);
    let mut changed = shared.to_vec();
    changed.push(gained);
    let in_force = fresh(dirs.1.path(), &in_force);
    let changed = fresh(dirs.2.path(), &changed);
    for query in ["rust", "graph", "store", "rust graph"] {
        assert_same_scores(
            &scores_without(&both, query, Scope::Gained),
            &scores(&in_force, query, &PendingDocuments::none()),
        );
        assert_same_scores(
            &scores_without(&both, query, Scope::Retired),
            &scores(&changed, query, &PendingDocuments::none()),
        );
    }
}

/// Nodes a search reads from the store in place of their documents are
/// taken out of the corpus once: a superseded node whose document is in the
/// left-out scope is out of the corpus already, so the search still ranks as
/// an index of its interpretation with the current documents.
#[test]
fn a_superseded_node_of_the_left_out_scope_is_not_taken_out_twice() {
    let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let mut both = MultiLanguageTextIndex::create_scratch(
        &dirs.0.path().join("idx"),
        15_000_000,
        MultiLangConfig::with_default_language("english"),
        Default::default(),
    )
    .unwrap();
    both.apply_scoped_changes(
        &[
            (1, props(&[("body", "rust graph")]), Scope::Shared),
            (2, props(&[("body", "rust rust")]), Scope::Retired),
            (3, props(&[("body", "graph rust store")]), Scope::Gained),
        ],
        &[],
    )
    .unwrap();
    // Nodes 2 and 3 were written since: the facts in force now give node 2
    // new text and node 3 none.
    let pending = both
        .pending(Some(&[2, 3]), &[(2, props(&[("body", "graph store")]))])
        .unwrap();
    let in_force = fresh(dirs.1.path(), &[(1, "rust graph"), (2, "graph store")]);
    for query in ["rust", "graph", "store"] {
        let mut hits: Vec<(u64, f32)> = both
            .find(
                terms(query),
                Matches::All,
                &pending,
                Some(Scope::Gained),
                &mut Unmetered,
            )
            .unwrap()
            .into_iter()
            .map(|hit| (hit.node_id, hit.score))
            .collect();
        hits.sort_by_key(|(id, _)| *id);
        assert_same_scores(&hits, &scores(&in_force, query, &PendingDocuments::none()));
    }
}

/// Settling a change removes the dropped scope's documents in one commit
/// and ranks as an index of the rest, without reading or rewriting the kept
/// ones; those count as shared from then on, so the next change's scopes
/// never take them in. Both ways: put in force and withdrawn.
#[test]
fn a_settled_change_ranks_as_the_interpretation_it_keeps() {
    for (dropped, kept) in [
        (
            Scope::Retired,
            &[(1, "rust graph rust"), (4, "graph graph store")][..],
        ),
        (
            Scope::Gained,
            &[(1, "rust graph rust"), (3, "rust graph")][..],
        ),
    ] {
        let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut idx = MultiLanguageTextIndex::create_scratch(
            &dirs.0.path().join("idx"),
            15_000_000,
            MultiLangConfig::with_default_language("english"),
            Default::default(),
        )
        .unwrap();
        idx.apply_scoped_changes(
            &[
                (1, props(&[("body", "rust graph rust")]), Scope::Shared),
                (3, props(&[("body", "rust graph")]), Scope::Retired),
                (4, props(&[("body", "graph graph store")]), Scope::Gained),
            ],
            &[],
        )
        .unwrap();
        idx.settle(dropped).unwrap();
        assert!(idx.all_shared(), "{dropped:?}");
        let oracle = fresh(dirs.1.path(), kept);
        for query in ["rust", "graph", "store"] {
            assert_same_scores(
                &scores(&idx, query, &PendingDocuments::none()),
                &scores(&oracle, query, &PendingDocuments::none()),
            );
        }

        // The next change keeps a new document apart; leaving it out leaves
        // the documents the settled change kept in.
        idx.apply_scoped_changes(&[(9, props(&[("body", "graph")]), Scope::Gained)], &[])
            .unwrap();
        let ids: Vec<u64> = scores_without(&idx, "graph", Scope::Gained)
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        let mut expected: Vec<u64> = kept.iter().map(|(id, _)| *id).collect();
        expected.sort_unstable();
        assert_eq!(ids, expected, "{dropped:?}");
    }
}

/// The change a settled index follows next is committed with the settling,
/// so a reopen reads the kept documents as shared: none of them is taken
/// for the next change's own, and withdrawing that change removes its
/// documents alone. Before, a reopen started from the first change again
/// and read a kept document's tag as gained.
#[test]
fn a_reopened_index_reads_a_settled_change_as_settled() {
    let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let open = || {
        MultiLanguageTextIndex::open_or_create(
            dirs.0.path(),
            15_000_000,
            MultiLangConfig::with_default_language("english"),
        )
        .unwrap()
    };
    {
        let mut idx = open();
        idx.apply_scoped_changes(
            &[
                (1, props(&[("body", "rust graph rust")]), Scope::Shared),
                (3, props(&[("body", "rust graph")]), Scope::Retired),
                (4, props(&[("body", "graph graph store")]), Scope::Gained),
            ],
            &[],
        )
        .unwrap();
        idx.settle(Scope::Retired).unwrap();
    }
    let mut idx = open();
    assert!(
        idx.all_shared(),
        "the kept document is shared after a reopen"
    );
    assert!(idx.scope_members(Scope::Gained).unwrap().is_empty());
    let oracle = fresh(
        dirs.1.path(),
        &[(1, "rust graph rust"), (4, "graph graph store")],
    );
    for query in ["rust", "graph", "store"] {
        assert_same_scores(
            &scores(&idx, query, &PendingDocuments::none()),
            &scores(&oracle, query, &PendingDocuments::none()),
        );
    }

    // The next change keeps a document apart and is withdrawn: its own
    // document goes, the one the settled change kept stays.
    idx.apply_scoped_changes(&[(9, props(&[("body", "graph")]), Scope::Gained)], &[])
        .unwrap();
    assert_eq!(idx.scope_members(Scope::Gained).unwrap(), [9]);
    idx.settle(Scope::Gained).unwrap();
    let ids: Vec<u64> = scores(&idx, "graph", &PendingDocuments::none())
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(ids, [1, 4]);
}

/// Settling commits durably, and then the reader cannot be moved to that
/// commit at once. The commit stands: settling reports it done, reads
/// refuse until the owner catches the reader up and then answer the
/// settled documents and statistics, the next change and its
/// withdrawal never take in a document the settled one kept, and a reopen
/// finds the same. Before, a failed move after the commit put the old epoch
/// and the old statistics back over the committed documents.
#[test]
fn a_settled_commit_stands_when_the_reader_lags() {
    use core::sync::atomic::Ordering::SeqCst;
    let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let open = || {
        MultiLanguageTextIndex::open_or_create(
            dirs.0.path(),
            15_000_000,
            MultiLangConfig::with_default_language("english"),
        )
        .unwrap()
    };
    let oracle = fresh(
        dirs.1.path(),
        &[(1, "rust graph rust"), (4, "graph graph store")],
    );
    let found = |idx: &MultiLanguageTextIndex| -> Vec<u64> {
        scores(idx, "graph", &PendingDocuments::none())
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    };
    {
        let mut idx = open();
        idx.apply_scoped_changes(
            &[
                (1, props(&[("body", "rust graph rust")]), Scope::Shared),
                (3, props(&[("body", "rust graph")]), Scope::Retired),
                (4, props(&[("body", "graph graph store")]), Scope::Gained),
            ],
            &[],
        )
        .unwrap();
        idx.inner().hooks.fail_reloads.store(1, SeqCst);
        let settled = idx.settle(Scope::Retired);
        assert!(
            matches!(
                idx.find(
                    terms("rust"),
                    Matches::All,
                    &PendingDocuments::none(),
                    None,
                    &mut Unmetered
                ),
                Err(TextSearchError::ReaderBehind)
            ),
            "reads refuse until the owner catches the reader up"
        );
        idx.catch_up().unwrap();
        for query in ["rust", "graph", "store"] {
            assert_same_scores(
                &scores(&idx, query, &PendingDocuments::none()),
                &scores(&oracle, query, &PendingDocuments::none()),
            );
        }
        assert!(idx.all_shared(), "the settled statistics");
        assert!(idx.scope_members(Scope::Gained).unwrap().is_empty());
        assert!(settled.is_ok(), "the commit stood: {settled:?}");

        idx.apply_scoped_changes(&[(9, props(&[("body", "graph")]), Scope::Gained)], &[])
            .unwrap();
        assert_eq!(idx.scope_members(Scope::Gained).unwrap(), [9]);
        idx.settle(Scope::Gained).unwrap();
        assert_eq!(found(&idx), [1, 4]);
    }
    let idx = open();
    assert!(idx.all_shared());
    assert_eq!(found(&idx), [1, 4], "after a reopen");
}

/// A commit lands but reads back as unknown. Every later write refuses
/// before it stages anything, through the multi-language index and through
/// the inner index's own writes alike, and a reopen finds exactly what
/// landed and takes writes again. Before, only the multi-language index's
/// writes were refused, and the inner index's own committed past it.
#[test]
fn a_commit_of_unknown_outcome_refuses_every_later_write() {
    use core::sync::atomic::Ordering::SeqCst;
    let dir = tempfile::tempdir().unwrap();
    let open = || {
        MultiLanguageTextIndex::open_or_create(
            dir.path(),
            15_000_000,
            MultiLangConfig::with_default_language("english"),
        )
        .unwrap()
    };
    let found = |idx: &MultiLanguageTextIndex| -> Vec<u64> {
        scores(idx, "rust", &PendingDocuments::none())
            .into_iter()
            .map(|(id, _)| id)
            .collect()
    };
    {
        let mut idx = open();
        idx.apply_scoped_changes(&[(1, props(&[("body", "rust graph")]), Scope::Shared)], &[])
            .unwrap();
        idx.inner().hooks.lose_commit_readback.store(true, SeqCst);
        assert!(
            idx.apply_scoped_changes(&[(2, props(&[("body", "rust tools")]), Scope::Shared)], &[])
                .is_err(),
            "the outcome is unknown"
        );
        assert!(
            idx.apply_scoped_changes(&[(3, props(&[("body", "rust web")]), Scope::Shared)], &[])
                .is_err()
        );
        assert!(idx.inner_mut().add_document(4, "rust store").is_err());
        assert!(idx.inner_mut().add_documents_batch(&[(5, "rust")]).is_err());
        assert!(idx.inner_mut().delete_document(1).is_err());
    }
    let mut idx = open();
    assert_eq!(found(&idx), [1, 2], "what landed, and nothing after it");
    idx.apply_scoped_changes(&[(6, props(&[("body", "rust")]), Scope::Shared)], &[])
        .unwrap();
    assert_eq!(found(&idx), [1, 2, 6], "writes are taken again");
}

/// A commit lands, an addition, a removal or a settling, and reads back as
/// unknown. Until the index is opened again no read answers: not from the
/// reader's older commit, and not by moving the reader, which the owner's
/// catch-up does not do either, as it cannot tell the outcome. Writes stay
/// refused. A reopen reads the commit that landed, epoch and statistics
/// with it. Before, reads answered from the older commit.
#[test]
fn reads_refuse_while_a_commit_outcome_is_unknown() {
    use core::sync::atomic::Ordering::SeqCst;
    type Step = fn(&mut MultiLanguageTextIndex) -> Result<(), TextSearchError>;
    let steps: [(&str, Step, &[u64]); 3] = [
        (
            "an addition",
            |idx| {
                idx.apply_scoped_changes(
                    &[(2, props(&[("body", "rust tools")]), Scope::Shared)],
                    &[],
                )
            },
            &[1, 2, 3],
        ),
        ("a removal", |idx| idx.apply_scoped_changes(&[], &[1]), &[3]),
        ("a settling", |idx| idx.settle(Scope::Gained), &[1]),
    ];
    for (what, step, landed) in steps {
        let dir = tempfile::tempdir().unwrap();
        let open = || {
            MultiLanguageTextIndex::open_or_create(
                dir.path(),
                15_000_000,
                MultiLangConfig::with_default_language("english"),
            )
            .unwrap()
        };
        {
            let mut idx = open();
            idx.apply_scoped_changes(
                &[
                    (1, props(&[("body", "rust graph")]), Scope::Shared),
                    (3, props(&[("body", "rust web")]), Scope::Gained),
                ],
                &[],
            )
            .unwrap();
            idx.inner().hooks.lose_commit_readback.store(true, SeqCst);
            assert!(step(&mut idx).is_err(), "{what}: the outcome is unknown");
            let attempts = idx.inner().hooks.reload_attempts.load(SeqCst);
            let refused = |idx: &MultiLanguageTextIndex| {
                idx.find(
                    terms("rust"),
                    Matches::All,
                    &PendingDocuments::none(),
                    None,
                    &mut Unmetered,
                )
                .is_err()
                    && idx.num_docs().is_err()
                    && idx.contains(1).is_err()
            };
            assert!(refused(&idx), "{what}: reads refuse");
            let _ = idx.catch_up();
            assert!(refused(&idx), "{what}: a catch-up does not resolve it");
            assert_eq!(
                idx.inner().hooks.reload_attempts.load(SeqCst),
                attempts,
                "{what}: no read moved the reader"
            );
            assert!(
                idx.apply_scoped_changes(&[(5, props(&[("body", "rust")]), Scope::Shared)], &[])
                    .is_err(),
                "{what}: writes stay refused"
            );
        }
        let idx = open();
        let ids: Vec<u64> = scores(&idx, "rust", &PendingDocuments::none())
            .into_iter()
            .map(|(id, _)| id)
            .collect();
        assert_eq!(
            ids, landed,
            "{what}: the commit that landed, after a reopen"
        );
    }
}

/// A commit lands and the reader cannot follow it. A read neither answers
/// from the older commit nor moves the reader itself, which would put the
/// owner's repair inside a search: it refuses, however often it is asked.
/// Before, the first read moved the reader.
#[test]
fn a_read_never_moves_a_lagging_reader() {
    use core::sync::atomic::Ordering::SeqCst;
    let dir = tempfile::tempdir().unwrap();
    let mut idx = fresh(dir.path(), &[(1, "rust graph")]);
    idx.inner().hooks.fail_reloads.store(1, SeqCst);
    idx.apply_scoped_changes(&[(2, props(&[("body", "rust tools")]), Scope::Shared)], &[])
        .unwrap();
    let attempts = idx.inner().hooks.reload_attempts.load(SeqCst);
    for _ in 0..3 {
        assert!(
            idx.find(
                terms("rust"),
                Matches::All,
                &PendingDocuments::none(),
                None,
                &mut Unmetered
            )
            .is_err(),
            "a read of a lagging reader refuses"
        );
    }
    assert_eq!(
        idx.inner().hooks.reload_attempts.load(SeqCst),
        attempts,
        "no read moved the reader"
    );
}

/// A view answers from the commit it was taken at, however the index is
/// written after: the documents, their scores and the scope an
/// interpretation leaves out are that commit's, and so is a second search of
/// it. Bug prevented: two searches of one statement answering from different
/// versions of the documents.
#[test]
fn a_view_answers_from_its_own_commit() {
    let dir = tempfile::tempdir().unwrap();
    let mut idx = fresh(
        dir.path(),
        &[(1, "graph graph store"), (2, "graph engine"), (3, "store")],
    );
    idx.apply_scoped_changes(&[(4, props(&[("body", "graph")]), Scope::Gained)], &[])
        .unwrap();
    let of = |view: &TextIndexView, query: &str, exclude: Option<Scope>| {
        let mut hits: Vec<(u64, f32)> = view
            .find(
                terms(query),
                Matches::All,
                &PendingDocuments::none(),
                exclude,
                &mut Unmetered,
            )
            .unwrap()
            .into_iter()
            .map(|hit| (hit.node_id, hit.score))
            .collect();
        hits.sort_by_key(|(id, _)| *id);
        hits
    };
    let view = idx.view().unwrap();
    let before = ["graph", "store", "engine"]
        .map(|query| [None, Some(Scope::Gained)].map(|exclude| of(&view, query, exclude)));
    assert_eq!(before[0][0].len(), 3);
    assert_eq!(before[0][1].len(), 2);

    // A replaced document, a removed one, a new one, and the scope settled.
    idx.apply_scoped_changes(
        &[
            (1, props(&[("body", "hen")]), Scope::Shared),
            (5, props(&[("body", "graph store engine")]), Scope::Shared),
        ],
        &[2],
    )
    .unwrap();
    idx.settle(Scope::Gained).unwrap();
    let after = ["graph", "store", "engine"]
        .map(|query| [None, Some(Scope::Gained)].map(|exclude| of(&view, query, exclude)));
    assert_eq!(after, before, "the view did not move");

    let now = of(&idx.view().unwrap(), "graph", None);
    assert_eq!(now.iter().map(|(id, _)| *id).collect::<Vec<_>>(), [5]);
}

/// A document rewritten into another scope leaves its old scope's
/// statistics, so once every document is shared again the index says so,
/// and the scopes' members are the nodes written there.
#[test]
fn a_document_moved_between_scopes_is_counted_once() {
    let dir = tempfile::tempdir().unwrap();
    let mut idx = MultiLanguageTextIndex::create_scratch(
        &dir.path().join("idx"),
        15_000_000,
        MultiLangConfig::with_default_language("english"),
        Default::default(),
    )
    .unwrap();
    idx.apply_scoped_changes(
        &[
            (1, props(&[("body", "graph")]), Scope::Shared),
            (2, props(&[("body", "graph store")]), Scope::Gained),
            (3, props(&[("body", "old graph")]), Scope::Retired),
        ],
        &[],
    )
    .unwrap();
    assert_eq!(idx.scope_members(Scope::Gained).unwrap(), [2]);
    assert_eq!(idx.scope_members(Scope::Retired).unwrap(), [3]);
    assert!(!idx.all_shared(), "documents are still kept apart");

    // The change is put in force: the retired document goes, the gained one
    // becomes shared.
    idx.apply_scoped_changes(
        &[(2, props(&[("body", "graph store")]), Scope::Shared)],
        &[3],
    )
    .unwrap();
    assert!(idx.scope_members(Scope::Gained).unwrap().is_empty());
    assert!(idx.all_shared());
    let ids: Vec<u64> = scores_without(&idx, "graph", Scope::Gained)
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(ids, [1, 2]);
}

/// Counts the work of a search and cancels it past `left` units.
struct CancelledAfter {
    left: u64,
    done: u64,
}

impl Meter for CancelledAfter {
    type Stop = BudgetStop;

    fn work(&mut self, units: u64) -> Result<(), BudgetStop> {
        self.done += units;
        if self.done > self.left {
            return Err(BudgetStop::Cancelled);
        }
        Ok(())
    }

    fn scratch(&mut self, _bytes: u64) -> Result<(), BudgetStop> {
        Ok(())
    }
}

/// A search over one short text replacing a long indexed one is cancelled
/// while the words of the long one are taken out of the statistics, and one
/// left to finish ranks as the index of the final texts. Bug prevented: a
/// document was one unit of work however long, so nothing stopped the search
/// until all its words were copied, sorted and counted.
#[test]
fn taking_a_long_text_out_of_the_statistics_is_cancelled() {
    const WORDS: u64 = 20_000;
    let dirs = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    // Every word twice, and one the texts share, to be counted once each.
    let long: String = (0..WORDS / 2)
        .map(|word| format!("word{word} rust word{word} "))
        .collect();
    let behind = fresh(
        dirs.0.path(),
        &[(1, &long), (2, "rust graph"), (3, "word7 graph")],
    );
    let pending = behind
        .pending(Some(&[1]), &[(1, props(&[("body", "rust engine")]))])
        .unwrap();
    let search = |left: u64| {
        let mut meter = CancelledAfter { left, done: 0 };
        let found = behind.find(terms("rust"), Matches::All, &pending, None, &mut meter);
        (found, meter.done)
    };

    let (found, whole) = search(u64::MAX);
    assert_eq!(found.unwrap().len(), 2);
    assert!(whole >= WORDS, "the words of the text are work: {whole}");
    let (stopped, done) = search(WORDS / 2);
    assert!(
        matches!(stopped, Err(TextSearchError::Budget(BudgetStop::Cancelled))),
        "{stopped:?}"
    );
    assert_eq!(done, WORDS / 2 + 1, "stopped at the word it was told to");

    let built = fresh(
        dirs.1.path(),
        &[(1, "rust engine"), (2, "rust graph"), (3, "word7 graph")],
    );
    for query in ["rust", "graph", "word7", "word8", "engine"] {
        assert_same_scores(
            &scores(&behind, query, &pending),
            &scores(&built, query, &PendingDocuments::none()),
        );
    }
}
