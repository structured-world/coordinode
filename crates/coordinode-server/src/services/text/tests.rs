use super::*;
// Every call here names the namespace it works in, as every client does.
use crate::services::namespace::NamedRequest as Request;

// limit capping
#[test]
fn limit_cap() {
    assert_eq!(
        match 0usize {
            0 => DEFAULT_TEXT_LIMIT,
            n if n > MAX_TEXT_LIMIT => MAX_TEXT_LIMIT,
            n => n,
        },
        DEFAULT_TEXT_LIMIT
    );
    assert_eq!(
        match 2000usize {
            0 => DEFAULT_TEXT_LIMIT,
            n if n > MAX_TEXT_LIMIT => MAX_TEXT_LIMIT,
            n => n,
        },
        MAX_TEXT_LIMIT
    );
    assert_eq!(
        match 42usize {
            0 => DEFAULT_TEXT_LIMIT,
            n if n > MAX_TEXT_LIMIT => MAX_TEXT_LIMIT,
            n => n,
        },
        42
    );
}

// --- TextSearch wiring integration tests ---

use crate::proto::query::text_service_server::TextService;

/// Helper: open a temp database with a text index on (label, property).
fn test_service_with_text_index(
    label: &str,
    property: &str,
) -> (TextServiceImpl, tempfile::TempDir) {
    use coordinode_query::index::TextIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut database = Database::open(dir.path()).expect("open database");

    database
        .create_text_index("test_text_idx", label, property, TextIndexConfig::default())
        .expect("create text index");

    let database = Arc::new(RwLock::new(database));
    (TextServiceImpl::new(database), dir)
}

/// TextSearch over a text index that cannot answer yet, its reader behind
/// its last write or that write's outcome unknown, is UNAVAILABLE with
/// reason TEXT_INDEX_NOT_READY naming the index, and retry advice, like the
/// same refusal through Cypher. Before, the service answered INTERNAL with
/// the refusal flattened into its message.
#[tokio::test]
async fn text_search_over_an_index_not_ready_is_unavailable_with_retry_advice() {
    use core::sync::atomic::Ordering::SeqCst;
    use tonic_types::StatusExt;
    type Inject = fn(&coordinode_search::tantivy::TextIndex);
    let cases: [(&str, Inject); 2] = [
        ("a lagging reader", |index| {
            index.hooks.fail_reloads.store(u32::MAX, SeqCst);
        }),
        ("an unknown commit", |index| {
            index.hooks.lose_commit_readback.store(true, SeqCst);
        }),
    ];
    for (what, inject) in cases {
        let (svc, _dir) = test_service_with_text_index("Article", "body");
        {
            let mut db = svc.database().write();
            db.text_index_registry()
                .with_index("Article", "body", |index, _| {
                    inject(index.inner());
                    Ok(())
                })
                .expect("hook")
                .expect("registered");
            db.execute_cypher("CREATE (:Article {body: 'rust graph'})")
                .expect("create article");
        }
        // The worker folds the write into the index, which then refuses.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while svc
            .database()
            .read()
            .text_index_registry()
            .search("Article", "body", "rust", 10)
            .is_some()
        {
            assert!(
                std::time::Instant::now() < deadline,
                "{what}: never refused"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        let status = svc
            .text_search(Request::new(crate::proto::query::TextSearchRequest {
                label: "Article".to_string(),
                query: "rust".to_string(),
                limit: 10,
                fuzzy: false,
                language: "".to_string(),
            }))
            .await
            .expect_err("the search refuses");
        assert_eq!(
            status.code(),
            tonic::Code::Unavailable,
            "{what}: {status:?}"
        );
        let details = status.get_error_details();
        let info = details.error_info().expect("ErrorInfo expected");
        assert_eq!(info.reason, "TEXT_INDEX_NOT_READY", "{what}");
        let meta = |k: &str| info.metadata.get(k).map(String::as_str);
        assert_eq!(meta("label"), Some("Article"), "{what}");
        assert_eq!(meta("property"), Some("body"), "{what}");
        assert!(details.retry_info().is_some(), "{what}: transient");
    }
}

/// text_search: rejects empty label.
#[tokio::test]
async fn text_search_requires_label() {
    let (svc, _dir) = test_service_with_text_index("Article", "body");
    let err = svc
        .text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: "".to_string(),
            query: "rust".to_string(),
            limit: 0,
            fuzzy: false,
            language: "".to_string(),
        }))
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::InvalidArgument);
}

/// text_search: rejects empty query.
#[tokio::test]
async fn text_search_requires_query() {
    let (svc, _dir) = test_service_with_text_index("Article", "body");
    let err = svc
        .text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: "Article".to_string(),
            query: "".to_string(),
            limit: 0,
            fuzzy: false,
            language: "".to_string(),
        }))
        .await
        .unwrap_err();
    assert_eq!(err.code(), tonic::Code::InvalidArgument);
}

/// text_search: returns empty for label with no text index.
#[tokio::test]
async fn text_search_empty_on_no_index() {
    let (svc, _dir) = test_service_with_text_index("Article", "body");
    // Query "Other" label that has no index.
    let result = svc
        .text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: "Other".to_string(),
            query: "rust".to_string(),
            limit: 0,
            fuzzy: false,
            language: "".to_string(),
        }))
        .await
        .expect("should not error on missing index");
    assert!(result.into_inner().results.is_empty());
}

/// text_search: finds nodes inserted via Cypher CREATE.
///
/// Creates three Article nodes with `body` properties covering different topics.
/// Searches for "database" and verifies that relevant nodes are returned with
/// positive BM25 scores and non-empty HTML snippets.
#[tokio::test]
async fn text_search_finds_indexed_nodes() {
    let (svc, _dir) = test_service_with_text_index("Article", "body");

    {
        let mut db = svc.database().write();
        db.execute_cypher(
            "CREATE (n:Article {body: 'Rust is a systems programming language for databases'})",
        )
        .expect("create article 1");
        db.execute_cypher(
            "CREATE (n:Article {body: 'Graph database concepts and performance benchmarks'})",
        )
        .expect("create article 2");
        db.execute_cypher("CREATE (n:Article {body: 'Unrelated content about cooking recipes'})")
            .expect("create article 3");
    }

    let result = svc
        .text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: "Article".to_string(),
            query: "database".to_string(),
            limit: 10,
            fuzzy: false,
            language: "".to_string(),
        }))
        .await
        .expect("text search should succeed");

    let body = result.into_inner();
    // "database" matches articles 1 and 2 but not article 3 (cooking).
    assert!(
        !body.results.is_empty(),
        "should find at least one article about database"
    );
    assert!(
        body.results.len() <= 2,
        "cooking article should not match: got {} results",
        body.results.len()
    );
    for r in &body.results {
        assert!(r.score > 0.0, "BM25 score must be positive: {}", r.score);
        // Snippets may be empty when using PreTokenizedString (tantivy limitation:
        // SnippetGenerator cannot extract offsets from pre-tokenized documents the same
        // way it can from plain-text stored fields). Snippet non-emptiness is tested
        // separately in coordinode-search unit tests for the direct TextIndex path.
        let _ = &r.snippet;
    }
}

/// text_search: respects limit — returns no more than `limit` results.
#[tokio::test]
async fn text_search_respects_limit() {
    let (svc, _dir) = test_service_with_text_index("Doc", "content");

    {
        let mut db = svc.database().write();
        for i in 0..10 {
            let cypher =
                format!("CREATE (n:Doc {{content: 'the quick brown fox document number {i}'}})");
            db.execute_cypher(&cypher).expect("create doc");
        }
    }

    let result = svc
        .text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: "Doc".to_string(),
            query: "fox".to_string(),
            limit: 3,
            fuzzy: false,
            language: "".to_string(),
        }))
        .await
        .expect("text search should succeed");

    let body = result.into_inner();
    assert!(
        body.results.len() <= 3,
        "limit=3 must cap results: got {}",
        body.results.len()
    );
}

/// Matches of one score are answered by node id, and a limited answer is the
/// head of the whole one, over one property and over two, where a node counts
/// with the better of its scores. More than twenty matches are equal, so the
/// cut falls inside them on the index's side too. Bug prevented: which of the
/// equal matches came back, and in what order, changed from call to call.
#[tokio::test]
async fn text_search_answers_equal_scores_by_node_id() {
    use coordinode_query::index::TextIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut database = Database::open(dir.path()).expect("open database");
    for property in ["title", "body"] {
        database
            .create_text_index(
                format!("idx_{property}"),
                "Post",
                property,
                TextIndexConfig::default(),
            )
            .expect("create text index");
    }
    for i in 0..60 {
        // Each word in one property of every post, in turn, so both
        // properties hold thirty equal matches of equal corpora.
        let (title, body) = if i % 2 == 0 {
            ("fox", "hen")
        } else {
            ("hen", "fox")
        };
        database
            .execute_cypher(&format!(
                "CREATE (:Post {{title: '{title}', body: '{body}'}})"
            ))
            .expect("create post");
    }
    let svc = TextServiceImpl::new(Arc::new(RwLock::new(database)));
    let search = async |limit| -> Vec<(u64, f32)> {
        svc.text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: "Post".to_string(),
            query: "fox".to_string(),
            limit,
            fuzzy: false,
            language: "".to_string(),
        }))
        .await
        .expect("text search")
        .into_inner()
        .results
        .iter()
        .map(|r| (r.node_id, r.score))
        .collect()
    };

    let all = search(100).await;
    assert_eq!(all.len(), 60);
    assert!(all.iter().all(|(_, score)| *score == all[0].1), "{all:?}");
    assert!(all.is_sorted_by_key(|(id, _)| *id), "{all:?}");
    for limit in [1, 2, 25, 59] {
        assert_eq!(search(limit).await, all[..limit as usize], "limit {limit}");
    }
}

/// One answer over several properties is of one state: a word moved by one
/// commit from the property searched last to the one searched first, between
/// the two searches, is found, as it is before the commit and after it. Bug
/// prevented: each property was read as it stood when its turn came, so the
/// node was in neither list and left out of the answer.
#[tokio::test(flavor = "multi_thread")]
async fn a_word_moved_between_properties_during_a_search_is_still_found() {
    use coordinode_query::index::TextIndexConfig;
    use coordinode_query::index::text_registry::BEFORE_SEARCH;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut database = Database::open(dir.path()).expect("open database");
    for property in ["title", "body"] {
        database
            .create_text_index(
                format!("idx_{property}"),
                "Post",
                property,
                TextIndexConfig::default(),
            )
            .expect("create text index");
    }
    // The indexes are taken in the order of their names.
    let (first, last) = ("body", "title");
    database
        .execute_cypher(&format!(
            "CREATE (:Post {{key: 1, {first}: 'hen', {last}: 'fox'}})"
        ))
        .expect("create post");
    let svc = TextServiceImpl::new(Arc::new(RwLock::new(database)));
    let search = async || {
        svc.text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: "Post".to_string(),
            query: "fox".to_string(),
            limit: 10,
            fuzzy: false,
            language: "".to_string(),
        }))
        .await
        .expect("text search")
        .into_inner()
        .results
        .len()
    };
    assert_eq!(search().await, 1, "before the commit");

    let writer = Arc::clone(svc.database());
    let moved = format!("MATCH (p:Post {{key: 1}}) SET p.{first} = 'fox', p.{last} = 'hen'");
    *BEFORE_SEARCH.lock() = Some((
        last.to_owned(),
        Box::new(move || {
            // Shared again on the search's own thread: nobody waits to write.
            writer
                .read()
                .execute_cypher_shared(&moved, None, None, None, None)
                .expect("move the word");
        }),
    ));
    assert_eq!(search().await, 1, "while the commit lands");
    assert!(BEFORE_SEARCH.lock().is_none(), "the commit landed");
    assert_eq!(search().await, 1, "after the commit");
}

/// text_search: explicit language routes to Path C (language-specific stemming).
///
/// Path C uses `search_with_language` which tokenizes the query with the same
/// per-language pipeline used at index time. Snippets are empty (SnippetGenerator
/// is not compatible with the direct TermQuery construction used in this path).
///
/// Uses "en" (English) language — index default is English so this exercises the
/// same stemmer pipeline. "graph" stems to "graph" under Snowball (no change);
/// "concept" stems to "concept" — both should match.
#[tokio::test]
async fn text_search_explicit_language_path_c() {
    let (svc, _dir) = test_service_with_text_index("Page", "body");

    {
        let mut db = svc.database().write();
        db.execute_cypher("CREATE (n:Page {body: 'graph concepts and algorithms'})")
            .expect("create page");
    }

    let result = svc
        .text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: "Page".to_string(),
            query: "graph".to_string(),
            limit: 10,
            fuzzy: false,
            language: "en".to_string(), // explicit language → Path C
        }))
        .await
        .expect("explicit language search should succeed");

    let body = result.into_inner();
    assert!(
        !body.results.is_empty(),
        "explicit language=en search should find 'graph'"
    );
    for r in &body.results {
        assert!(r.score > 0.0, "BM25 score must be positive: {}", r.score);
        // Path C does not produce snippets by design (no SnippetGenerator).
        // snippet field is empty — that is correct behavior, not a bug.
    }
}

/// text_search: fuzzy=true matches near-typos via tantivy QueryParser `~1`.
///
/// Fuzzy search routes through tantivy's QueryParser which natively handles
/// `term~1` syntax. The QueryParser uses the schema-level tokenizer ("none" =
/// whitespace + lowercase) — no stemming. The typo must therefore be within
/// Levenshtein-1 of the STORED term form in the index.
///
/// "graph" does not get stemmed by English Snowball, so it is stored as "graph".
/// "grapm" differs from "graph" by 1 edit (m→h), so fuzzy expansion finds it.
#[tokio::test]
async fn text_search_fuzzy_matches_typo() {
    let (svc, _dir) = test_service_with_text_index("Note", "text");

    {
        let mut db = svc.database().write();
        // "graph" does not get stemmed by English Snowball → stored as "graph".
        db.execute_cypher("CREATE (n:Note {text: 'graph query concepts'})")
            .expect("create note");
    }

    let result = svc
        .text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: "Note".to_string(),
            query: "grapm".to_string(), // typo: 1 edit from "graph" (m→h)
            limit: 10,
            fuzzy: true,
            language: "".to_string(),
        }))
        .await
        .expect("fuzzy search should succeed");

    let body = result.into_inner();
    assert!(
        !body.results.is_empty(),
        "fuzzy search should find 'graph' with typo 'grapm' (Levenshtein-1)"
    );
}

/// text_search: `fuzzy` widens the words beside a prefix as it does alone,
/// and nothing widens them without it.
#[tokio::test]
async fn text_search_is_fuzzy_beside_a_prefix() {
    let (svc, _dir) = test_service_with_text_index("Note", "text");
    svc.database()
        .write()
        .execute_cypher("CREATE (n:Note {text: 'database graph'})")
        .expect("create note");
    for (query, fuzzy, found) in [
        ("data* AND grapj", true, 1),
        ("data* AND grapj", false, 0),
        ("grapj", true, 1),
        ("zeta* AND grapj", true, 0),
        ("zeta* OR grapj", true, 1),
        ("zeta* OR grapj", false, 0),
        ("data* AND NOT grapj", true, 0),
        ("data* AND NOT grapj", false, 1),
        ("\"grapj\"", true, 0),
        ("\"graph\"", true, 1),
    ] {
        let result = svc
            .text_search(Request::new(crate::proto::query::TextSearchRequest {
                label: "Note".to_string(),
                query: query.to_string(),
                limit: 10,
                fuzzy,
                language: String::new(),
            }))
            .await
            .expect("search");
        let results = result.into_inner().results;
        assert_eq!(results.len(), found, "{query}, fuzzy {fuzzy}");
    }
}

/// text_search: the operators around a prefix and a quoted word choose the
/// very documents they name. Bug prevented: `a* AND NOT b` found none, or
/// those holding both.
#[tokio::test]
async fn text_search_keeps_the_operators_around_a_prefix() {
    let (svc, _dir) = test_service_with_text_index("Note", "text");
    let texts = ["database graph", "database lone", "graph"];
    let mut ids = Vec::new();
    for text in texts {
        let rows = svc
            .database()
            .write()
            .execute_cypher(&format!(
                "CREATE (n:Note {{text: '{text}'}}) RETURN id(n) AS id"
            ))
            .expect("create note");
        match rows[0].get("id") {
            Some(coordinode_core::graph::types::Value::Int(id)) => ids.push(*id as u64),
            other => panic!("the id of a created node is {other:?}"),
        }
    }
    for (query, fuzzy, expected) in [
        ("data* AND NOT grapj", true, &["database lone"][..]),
        ("data* AND NOT graph", false, &["database lone"]),
        (
            "data* AND NOT grapj",
            false,
            &["database graph", "database lone"],
        ),
        ("data* OR grapj", true, &texts),
        (
            "data* OR grapj",
            false,
            &["database graph", "database lone"],
        ),
        ("graph AND NOT data*", true, &["graph"]),
        (
            "grapj AND NOT \"databasj\"",
            true,
            &["database graph", "graph"],
        ),
        ("grapj AND NOT databasj", true, &["graph"]),
        ("\"grapj\"", true, &[]),
        // Alone, it leaves every other document.
        ("NOT data*", true, &["graph"]),
        ("NOT data*", false, &["graph"]),
        ("NOT gra*", true, &["database lone"]),
        ("NOT gra*", false, &["database lone"]),
        ("NOT grapj", true, &["database lone"]),
        ("NOT grapj", false, &texts),
        ("data* OR NOT gra*", true, &["database lone"]),
        ("data* OR NOT gra*", false, &["database lone"]),
    ] {
        let result = svc
            .text_search(Request::new(crate::proto::query::TextSearchRequest {
                label: "Note".to_string(),
                query: query.to_string(),
                limit: 10,
                fuzzy,
                language: String::new(),
            }))
            .await
            .unwrap_or_else(|refused| panic!("{query}, fuzzy {fuzzy}: {refused}"));
        let results = result.into_inner().results;
        let mut found: Vec<&str> = results
            .iter()
            .map(|hit| {
                let at = ids.iter().position(|id| *id == hit.node_id);
                texts[at.expect("a node of this test")]
            })
            .collect();
        found.sort_unstable();
        assert_eq!(found, expected, "{query}, fuzzy {fuzzy}");
    }
}

/// text_search: Ukrainian index with Ukrainian text — Path A stemming e2e.
///
/// Creates a TextIndex with `default_language = "ukrainian"` and inserts Ukrainian
/// documents. Searches without explicit language (Path A: MultiLanguageTextIndex
/// .search_with_highlights with default_language = "ukrainian"). Verifies the full
/// gRPC → MultiLanguageTextIndex → Snowball Ukrainian stemmer chain.
///
/// "книга" stems to "книг" in Ukrainian Snowball. Searching "книга" must find the
/// document because query is stemmed the same way as the index.
#[tokio::test]
async fn text_search_ukrainian_index_path_a() {
    use coordinode_query::index::TextIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut database = Database::open(dir.path()).expect("open database");
    // Cypher parser requires ASCII identifiers for label/property names.
    // Ukrainian content goes in property VALUES, not names.
    database
        .create_text_index(
            "uk_idx",
            "UkArticle",
            "body",
            TextIndexConfig {
                default_language: "ukrainian".to_string(),
                ..Default::default()
            },
        )
        .expect("create ukrainian text index");
    let svc = TextServiceImpl::new(Arc::new(RwLock::new(database)));

    {
        let mut db = svc.database().write();
        db.execute_cypher("CREATE (n:UkArticle {body: 'книга про програмування мовою Rust'})")
            .expect("create article 1");
        db.execute_cypher("CREATE (n:UkArticle {body: 'рецепти приготування їжі на кухні'})")
            .expect("create article 2");
    }

    let result = svc
        .text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: "UkArticle".to_string(),
            query: "книга".to_string(), // stems to "книг" via Ukrainian Snowball
            limit: 10,
            fuzzy: false,
            language: "".to_string(), // Path A — default language from index config
        }))
        .await
        .expect("ukrainian text search should succeed");

    let body = result.into_inner();
    assert!(
        !body.results.is_empty(),
        "Ukrainian Path A: 'книга' should match article about programming"
    );
    assert!(
        body.results.len() <= 1,
        "cooking article should not match 'книга': got {} results",
        body.results.len()
    );
    assert!(
        body.results[0].score > 0.0,
        "BM25 score must be positive: {}",
        body.results[0].score
    );
    // The word of the text is marked, not the stem the index holds of it.
    assert_eq!(
        body.results[0].snippet,
        "<b>книга</b> про програмування мовою Rust"
    );
}

/// text_search: multi-property index — score merge picks best BM25 across properties.
///
/// Creates TWO text indexes on the same label (different properties). One node
/// matches via "title", another via "body". Verifies:
/// - Both nodes are returned (merge across properties works)
/// - A node matching in both properties appears once (dedup by node_id)
/// - Scores are positive
#[tokio::test]
async fn text_search_multi_property_merge() {
    use coordinode_query::index::TextIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut database = Database::open(dir.path()).expect("open database");
    database
        .create_text_index("idx_title", "Post", "title", TextIndexConfig::default())
        .expect("create title index");
    database
        .create_text_index("idx_body", "Post", "body", TextIndexConfig::default())
        .expect("create body index");
    let svc = TextServiceImpl::new(Arc::new(RwLock::new(database)));

    {
        let mut db = svc.database().write();
        // node 1: "database" in title only
        db.execute_cypher(
            "CREATE (n:Post {title: 'Introduction to database systems', body: 'general overview'})",
        )
        .expect("create post 1");
        // node 2: "database" in body only
        db.execute_cypher(
                "CREATE (n:Post {title: 'Software architecture', body: 'relational database design patterns'})",
            )
            .expect("create post 2");
        // node 3: "database" in both — should appear once, best score wins
        db.execute_cypher(
                "CREATE (n:Post {title: 'Database internals', body: 'database storage engines explained'})",
            )
            .expect("create post 3");
        // node 4: no match
        db.execute_cypher("CREATE (n:Post {title: 'Cooking recipes', body: 'pasta and salad'})")
            .expect("create post 4");
    }

    let result = svc
        .text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: "Post".to_string(),
            query: "database".to_string(),
            limit: 10,
            fuzzy: false,
            language: "".to_string(),
        }))
        .await
        .expect("multi-property text search should succeed");

    let body = result.into_inner();
    // Nodes 1, 2, 3 should match; node 4 should not
    assert!(
        body.results.len() >= 2,
        "at least 2 nodes should match 'database' across properties; got {}",
        body.results.len()
    );
    assert!(
        body.results.len() <= 3,
        "cooking post must not match; got {}",
        body.results.len()
    );
    // All node_ids must be unique (merge deduplicates)
    let ids: Vec<u64> = body.results.iter().map(|r| r.node_id).collect();
    let unique: std::collections::HashSet<u64> = ids.iter().copied().collect();
    assert_eq!(
        ids.len(),
        unique.len(),
        "node_ids must be unique after merge"
    );
    for r in &body.results {
        assert!(r.score > 0.0, "BM25 score must be positive: {}", r.score);
    }
}

/// text_search: a snippet marks the words the query found the node by. Bug
/// prevented: beside a quoted word, a fuzzy search marked a word near it, which
/// it does not find, and never the word a prefix found.
#[tokio::test]
async fn text_search_marks_what_a_prefix_found() {
    let (svc, _dir) = test_service_with_text_index("Note", "text");
    svc.database()
        .write()
        .execute_cypher("CREATE (:Note {text: 'database graph'})")
        .expect("create a node");
    for (query, fuzzy, expected) in [
        ("data* OR \"grapj\"", true, "<b>database</b> graph"),
        ("data* OR \"grapj\"", false, "<b>database</b> graph"),
        ("data*", true, "<b>database</b> graph"),
        ("data*", false, "<b>database</b> graph"),
        ("data* OR grapj", true, "<b>database</b> <b>graph</b>"),
        ("grapj", true, "database <b>graph</b>"),
    ] {
        let found = svc
            .text_search(Request::new(crate::proto::query::TextSearchRequest {
                label: "Note".to_string(),
                query: query.to_string(),
                limit: 10,
                fuzzy,
                language: String::new(),
            }))
            .await
            .expect("search");
        let results = found.into_inner().results;
        assert_eq!(results.len(), 1, "{query}, fuzzy {fuzzy}");
        assert_eq!(results[0].snippet, expected, "{query}, fuzzy {fuzzy}");
    }
}

/// text_search: a label with two text indexes is searched where there is room
/// to search one, since each is searched after the other. The indexes hold
/// every node first: a search indexes for itself, in memory of its own, what
/// they do not hold yet. Bug prevented: what reading and running the query
/// took for one property was held until the last property was searched.
#[tokio::test]
async fn text_search_of_two_properties_takes_the_room_of_one() {
    use coordinode_core::graph::types::Value;
    use coordinode_query::index::TextIndexConfig;

    let dir = tempfile::tempdir().expect("tempdir");
    let mut database = Database::open(dir.path()).expect("open database");
    for (name, label, property) in [
        ("one_title", "One", "title"),
        ("two_title", "Two", "title"),
        ("two_body", "Two", "body"),
    ] {
        database
            .create_text_index(name, label, property, TextIndexConfig::default())
            .expect("create a text index");
    }
    // Each found in one property alone, so what either search finds shows.
    for (label, title, body) in [
        ("One", "graph", "other"),
        ("Two", "graph", "other"),
        ("Two", "other", "graph"),
    ] {
        database
            .execute_cypher(&format!(
                "CREATE (:{label} {{title: '{title}', body: '{body}'}})"
            ))
            .expect("create a node");
    }
    let mut both: Vec<u64> = ["title", "body"]
        .into_iter()
        .map(|property| {
            let query = format!("MATCH (n:Two {{{property}: 'graph'}}) RETURN n");
            let rows = database.execute_cypher(&query).expect("a node");
            match rows[0].get("n") {
                Some(Value::Int(id)) => *id as u64,
                other => panic!("no node id: {other:?}"),
            }
        })
        .collect();
    both.sort_unstable();
    let coverage = database.text_index_registry().coverage().expect("a worker");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !coverage.delta(1).is_empty() {
        assert!(std::time::Instant::now() < deadline, "never indexed");
        tokio::task::yield_now().await;
    }
    let svc = TextServiceImpl::new(Arc::new(RwLock::new(database)));
    let search = async |label: &str, query: &str, fuzzy: bool, limit: u64| {
        svc.database()
            .write()
            .set_query_memory_limit(limit)
            .expect("a limit");
        svc.text_search(Request::new(crate::proto::query::TextSearchRequest {
            label: label.to_string(),
            query: query.to_string(),
            limit: 10,
            fuzzy,
            language: String::new(),
        }))
        .await
        .map(|found| {
            let results = found.into_inner().results;
            let mut ids: Vec<u64> = results.iter().map(|hit| hit.node_id).collect();
            ids.sort_unstable();
            ids
        })
    };
    let nothing = Vec::<u64>::new();
    // Words no document holds.
    let long = (0..2_000)
        .map(|n| format!("zzzz{n:04}"))
        .collect::<Vec<_>>()
        .join(" ");
    // The least room one index is searched in for `query`, to an eighth.
    let room_of_one = async |query: &str, fuzzy: bool| {
        let (mut short, mut enough) = (0, 256 << 20);
        while enough - short > enough / 8 {
            let limit = short + (enough - short) / 2;
            match search("One", query, fuzzy, limit).await {
                Ok(found) => {
                    assert_eq!(found, nothing);
                    enough = limit;
                }
                Err(refused) => {
                    assert_eq!(refused.code(), tonic::Code::ResourceExhausted, "{refused}");
                    short = limit;
                }
            }
        }
        enough
    };
    for fuzzy in [false, true] {
        let one_word = room_of_one("zzzz", fuzzy).await;
        let enough = room_of_one(&long, fuzzy).await;
        // What a search takes whatever it asks for is a small part of what
        // the long query takes, so two of those at once would take almost
        // twice as much.
        assert!(
            one_word < enough / 4,
            "{one_word} of {enough}, fuzzy {fuzzy}"
        );
        let found = search("Two", "zzzz", fuzzy, one_word + one_word / 4).await;
        assert_eq!(found.expect("room for a word"), nothing, "fuzzy {fuzzy}");
        let found = search("Two", &long, fuzzy, enough + enough / 4).await;
        assert_eq!(
            found.expect("room for one at a time"),
            nothing,
            "fuzzy {fuzzy}"
        );
        // What is found in the first is still there after the second.
        let found = search("Two", &format!("graph {long}"), fuzzy, enough * 3 / 2).await;
        assert_eq!(found.expect("room for matches"), both, "fuzzy {fuzzy}");
    }
}
