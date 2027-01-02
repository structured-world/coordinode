//! Integration tests: TextIndexRegistry + CREATE/DROP TEXT INDEX DDL.
//!
//! Tests the full text index lifecycle through Database:
//! - CREATE TEXT INDEX DDL creates tantivy index and backfills existing nodes
//! - Auto-maintenance: CREATE node → text indexed automatically
//! - text_match() queries use the registry-managed index
//! - DROP TEXT INDEX removes the index
//! - Text index persists across Database reopen

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::{Database, TransactionId};

pub(super) fn open_db() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open db");
    (db, dir)
}

/// Run `statements` and read up to the last commit among them, so that every
/// later read, naming no bound of its own, holds them all. Without this a read
/// may stand below a commit still in flight beside them, and two reads in a
/// row on different views.
pub(super) fn write_in_view<S: AsRef<str>>(
    db: &mut Database,
    statements: impl IntoIterator<Item = S>,
) {
    use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};
    let mut last = None;
    for statement in statements {
        let statement = statement.as_ref();
        let written = db
            .execute_cypher_full(statement, None, None, None, None)
            .unwrap_or_else(|e| panic!("{statement}: {e}"));
        last = written.commit_ts().or(last);
    }
    let holding = ReadConcern {
        level: ReadConcernLevel::Majority,
        after_ts: Some(last.expect("a commit")),
        ..ReadConcern::default()
    };
    db.execute_cypher_full("RETURN 1 AS one", None, None, Some(holding), None)
        .expect("a view holding the writes");
}

/// Write one more version of temporal node `id` (label `Emp`) straight into
/// storage, as a restore or a correction would.
pub(super) fn seed_version(
    db: &Database,
    id: u64,
    props: &[(&str, &str)],
    valid_from: i64,
    valid_to: Option<i64>,
) {
    use coordinode_core::graph::node::{NodeId, NodeRecord};
    use coordinode_core::txn::timestamp::{Timestamp, TimestampOracle};
    use coordinode_core::txn::write_concern::WriteConcern;
    use coordinode_modality::{LocalNodeStore, NodeStore as _};
    use coordinode_storage::engine::transaction::{CommitContext, Transaction};

    let interner = db.interner().expect("interner");
    let field = |name: &str| interner.lookup(name).expect("declared field");
    let mut record = NodeRecord::new(super::helpers::bind_label(db.engine(), "Emp"));
    for (name, value) in props {
        record.set(field(name), Value::String((*value).into()));
    }
    record.set(field("valid_from"), Value::Int(valid_from));
    if let Some(to) = valid_to {
        record.set(field("valid_to"), Value::Int(to));
    }
    // Committed below the database's own clock so every later query
    // snapshot sees it; the version keys are new, nothing is shadowed.
    let oracle = TimestampOracle::resume_from(Timestamp::from_raw(1));
    let mut txn = Transaction::begin(db.engine(), Some(&oracle), oracle.next());
    LocalNodeStore
        .put_temporal(
            &mut txn,
            1,
            NodeId::from_raw(id),
            valid_from,
            coordinode_modality::VersionState::new(
                &record,
                coordinode_core::graph::node::VersionBounds {
                    valid_to,
                    deleted: false,
                },
            ),
            coordinode_core::graph::node_history::HistoryLayout::Entity,
        )
        .expect("put version");
    let wc = WriteConcern::majority();
    txn.commit(&CommitContext {
        write_concern: &wc,
        pipeline: None,
        id_gen: None,
    })
    .expect("commit version");
}

/// Index changes for nodes without a timeline: a text to hold, or `None` to
/// take the node out.
fn planted(texts: &[(u64, Option<&str>)]) -> Vec<coordinode_query::index::text_registry::NodeText> {
    texts
        .iter()
        .map(
            |(id, text)| coordinode_query::index::text_registry::NodeText {
                node_id: coordinode_core::graph::node::NodeId::from_raw(*id),
                text: text.map(str::to_string),
                language: None,
                validity: coordinode_search::tantivy::validity::Validity::ALWAYS,
                scope: coordinode_search::tantivy::Scope::Shared,
            },
        )
        .collect()
}

// ── A predicate wherever it stands ──────────────────────────────────

/// `text_match` is a predicate of its node wherever a condition or a column
/// has it, not only as a conjunct of `WHERE`: each call answers for its own
/// field and text. A node without a text is neither matched nor unmatched,
/// as for every predicate of an absent value.
#[test]
fn text_match_is_true_or_false_wherever_it_stands() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX paper_title ON :Paper(title)")
        .expect("create text index");
    write_in_view(
        &mut db,
        [
            "CREATE (:Paper {name: 'rust', title: 'rust graph engine', flag: false})",
            "CREATE (:Paper {name: 'go', title: 'golang services', flag: false})",
            "CREATE (:Paper {name: 'flagged', title: 'golang storage', flag: true})",
            "CREATE (:Paper {name: 'untitled', flag: false})",
        ],
    );
    let names = |condition: &str| -> Vec<String> {
        let text = [("text".to_owned(), Value::String("rust".into()))];
        let query =
            format!("MATCH (n:Paper) WHERE {condition} RETURN n.name AS name ORDER BY name");
        db.execute_cypher_shared(&query, Some(text.into_iter().collect()), None, None, None)
            .unwrap_or_else(|e| panic!("{condition}: {e}"))
            .rows
            .iter()
            .map(|row| row["name"].as_str().expect("a name").to_owned())
            .collect()
    };
    let wrong: Vec<String> = [
        ("text_match(n.title, $text)", vec!["rust"]),
        (
            "text_match(n.title, $text) OR n.flag = true",
            vec!["flagged", "rust"],
        ),
        (
            "n.flag = true OR text_match(n.title, $text)",
            vec!["flagged", "rust"],
        ),
        ("NOT text_match(n.title, $text)", vec!["flagged", "go"]),
        (
            "text_match(n.title, 'golang') AND NOT text_match(n.title, 'storage')",
            vec!["go"],
        ),
        (
            "text_match(n.title, 'golang') AND (text_match(n.title, $text) OR n.flag = true)",
            vec!["flagged"],
        ),
        (
            "text_match(n.title, $text) OR text_match(n.title, 'services')",
            vec!["go", "rust"],
        ),
        (
            "CASE WHEN text_match(n.title, $text) THEN true ELSE n.flag END",
            vec!["flagged", "rust"],
        ),
        ("text_match(n.title, $text) IS NULL", vec!["untitled"]),
        ("NOT text_match(n.title, null)", vec![]),
        (
            "TEXT_MATCH(n.title, $text) AND n.flag = false",
            vec!["rust"],
        ),
        // The node is the outer row's, and the subquery's own rows do not
        // bind it.
        (
            "EXISTS { MATCH (f:Paper) WHERE f.flag = true AND NOT text_match(n.title, $text) }",
            vec!["flagged", "go"],
        ),
        (
            "EXISTS { MATCH (f:Paper) WHERE f.flag = true AND text_match(n.title, $text) }",
            vec!["rust"],
        ),
    ]
    .into_iter()
    .filter_map(|(condition, expected)| {
        let found = names(condition);
        (found != expected).then(|| format!("{condition}: {found:?}, not {expected:?}"))
    })
    .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Columns, sort keys, aggregates and later clauses read `text_match` as the
/// condition does, and the answer's own column never shows.
#[test]
fn text_match_answers_in_columns_sort_keys_and_later_clauses() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX paper_title ON :Paper(title)")
        .expect("create text index");
    write_in_view(
        &mut db,
        [
            "CREATE (:Paper {name: 'rust', title: 'rust graph engine'})",
            "CREATE (:Paper {name: 'go', title: 'golang services'})",
        ],
    );
    let mut rows = |query: &str| {
        db.execute_cypher(query)
            .unwrap_or_else(|e| panic!("{query}: {e}"))
    };
    let text = |s: &str| Value::String(s.into());

    let column = rows(
        "MATCH (n:Paper) RETURN n.name AS name, text_match(n.title, 'rust') AS hit ORDER BY name",
    );
    assert_eq!(column.len(), 2);
    assert_eq!(column[0]["hit"], Value::Bool(false));
    assert_eq!(column[1]["hit"], Value::Bool(true));

    for sorted in [
        "MATCH (n:Paper) RETURN n.name AS name ORDER BY text_match(n.title, 'rust') DESC",
        "MATCH (n:Paper) WITH n ORDER BY text_match(n.title, 'rust') DESC RETURN n.name AS name",
    ] {
        let found = rows(sorted);
        assert_eq!(found[0]["name"], text("rust"), "{sorted}");
        assert_eq!(found[0].len(), 1, "only the column asked for: {found:?}");
    }

    let whole = rows("MATCH (n:Paper) RETURN n ORDER BY text_match(n.title, 'rust') DESC");
    assert!(
        whole[0].keys().all(|column| !column.starts_with('`')),
        "{whole:?}"
    );

    let grouped = rows(
        "MATCH (n:Paper) RETURN text_match(n.title, 'rust') AS hit, \
         count(CASE WHEN text_match(n.title, 'golang') THEN 1 END) AS other ORDER BY hit",
    );
    assert_eq!(grouped.len(), 2, "{grouped:?}");
    assert_eq!(grouped[0]["hit"], Value::Bool(false));
    assert_eq!(grouped[0]["other"], Value::Int(1));
    assert_eq!(grouped[1]["hit"], Value::Bool(true));
    assert_eq!(grouped[1]["other"], Value::Int(0));

    let later =
        rows("MATCH (n:Paper) WITH n WHERE text_match(n.title, 'rust') RETURN n.name AS name");
    assert_eq!(later.len(), 1, "{later:?}");
    assert_eq!(later[0]["name"], text("rust"));

    let collected = rows(
        "RETURN COLLECT { MATCH (n:Paper) WHERE n.name = 'go' RETURN text_match(n.title, 'rust') } \
         AS hits",
    );
    assert_eq!(collected[0]["hits"], Value::Array(vec![Value::Bool(false)]));

    rows("MATCH (n:Paper) SET n.hit = text_match(n.title, 'rust')");
    let stored = rows("MATCH (n:Paper {name: 'go'}) RETURN n.hit AS hit");
    assert_eq!(stored[0]["hit"], Value::Bool(false));

    // What a list is made of, and what a fold starts from, is read outside:
    // a name either binds for its elements hides no node there.
    for (shadowed, expected) in [
        (
            "[n IN [text_match(n.title, 'rust')] | n]",
            Value::Array(vec![Value::Bool(true)]),
        ),
        (
            "any(n IN [text_match(n.title, 'rust')] WHERE n)",
            Value::Bool(true),
        ),
        (
            "reduce(n = text_match(n.title, 'rust'), x IN [1] | n)",
            Value::Bool(true),
        ),
        (
            "reduce(hit = false, n IN [text_match(n.title, 'rust')] | n)",
            Value::Bool(true),
        ),
    ] {
        let found = rows(&format!(
            "MATCH (n:Paper {{name: 'rust'}}) RETURN {shadowed} AS hits"
        ));
        assert_eq!(found[0]["hits"], expected, "{shadowed}");
    }

    // A condition of an OPTIONAL MATCH on the node outside it.
    let optional = rows(
        "MATCH (n:Paper) OPTIONAL MATCH (o:Paper) \
         WHERE o.name = 'go' AND text_match(n.title, 'rust') \
         RETURN n.name AS name, o.name AS other ORDER BY name",
    );
    assert_eq!(optional.len(), 2, "{optional:?}");
    assert_eq!(optional[0]["other"], Value::Null);
    assert_eq!(optional[1]["other"], text("go"));
}

/// The items of one SET apply in turn, and the text is searched before any
/// of them: an answer about a text an earlier item may have changed would be
/// stored wrong, so the statement is refused. In a SET of its own the call
/// reads what the one before left.
#[test]
fn text_match_of_a_text_the_same_clause_changes_is_refused() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX paper_title ON :Paper(title)")
        .expect("create text index");
    write_in_view(&mut db, ["CREATE (:Paper {title: 'golang'})"]);
    for clause in [
        "SET n.title = 'rust', n.hit = text_match(n.title, 'rust')",
        "SET n = {title: 'rust'}, n.hit = text_match(n.title, 'rust')",
        "SET n += {title: 'rust'}, n.hit = text_match(n.title, 'rust')",
        "SET n += $changes, n.hit = text_match(n.title, 'rust')",
        "CLONE NODE n AS c SET c.hit = text_match(c.title, 'rust')",
        "RETYPE NODE n TO Article SET n.hit = text_match(n.title, 'rust')",
    ] {
        let refused = db
            .execute_cypher(&format!("MATCH (n:Paper) {clause}"))
            .expect_err(clause);
        assert!(
            refused.to_string().contains("the same clause"),
            "{clause}: {refused}"
        );
    }
    for (clause, hit) in [
        (
            "SET n.title = 'rust' SET n.hit = text_match(n.title, 'rust')",
            true,
        ),
        (
            "SET n.hit = text_match(n.title, 'rust'), n.title = 'golang'",
            false,
        ),
        (
            "SET n.other = 1, n += {more: 2}, n.hit = text_match(n.title, 'rust')",
            false,
        ),
    ] {
        write_in_view(
            &mut db,
            [
                "MATCH (n:Paper) SET n.title = 'golang'".to_owned(),
                format!("MATCH (n:Paper) {clause}"),
            ],
        );
        let stored = db
            .execute_cypher("MATCH (n:Paper) RETURN n.hit AS hit")
            .expect("read");
        assert_eq!(stored[0]["hit"], Value::Bool(hit), "{clause}");
    }
}

/// The conditions beside a negated `text_match` still choose the access path:
/// the node is found by its key, not by a scan of the label.
#[test]
fn conditions_beside_text_match_keep_their_index() {
    let (mut db, _dir) = open_db();
    for ddl in [
        "CREATE TEXT INDEX paper_title ON :Paper(title)",
        "CREATE INDEX paper_name ON :Paper(name)",
    ] {
        db.execute_cypher(ddl).expect(ddl);
    }
    write_in_view(
        &mut db,
        [
            "CREATE (:Paper {name: 'rust', title: 'rust graph engine'})",
            "CREATE (:Paper {name: 'go', title: 'golang services'})",
        ],
    );
    let query = "MATCH (n:Paper) WHERE NOT text_match(n.title, 'rust') AND n.name = 'go' \
                 RETURN n.name AS name";
    let plan = db.explain_cypher(query).expect("explain");
    assert!(
        plan.contains("TextPredicate(text_match \"rust\")") && plan.contains("IndexScan"),
        "{plan}"
    );
    let found = db.execute_cypher(query).expect("search");
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0]["name"], Value::String("go".into()));
}

/// A call no index can answer is refused: read as "no match", it would pass
/// for an answer, and under NOT it would keep every row.
#[test]
fn text_match_that_no_index_answers_is_refused() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX paper_title ON :Paper(title)")
        .expect("create text index");
    write_in_view(
        &mut db,
        ["CREATE (:Paper {title: 'rust', abstract: 'rust', topic: 'rust'})"],
    );
    for (condition, why) in [
        (
            "text_match(n.title, toLower('RUST'))",
            "a string literal or a parameter",
        ),
        (
            "NOT text_match(n.title, n.topic)",
            "a string literal or a parameter",
        ),
        (
            "NOT text_match(toLower(n.title), 'rust')",
            "a property of a node",
        ),
        (
            "any(m IN [n] WHERE text_match(m.title, 'rust'))",
            "bound inside the expression",
        ),
        (
            "NOT text_match(n.abstract, 'rust')",
            "requires a full-text index",
        ),
        ("NOT text_match(n.title, 7)", "must be a string"),
    ] {
        let refused = db
            .execute_cypher(&format!("MATCH (n:Paper) WHERE {condition} RETURN n.title"))
            .expect_err(condition);
        assert!(refused.to_string().contains(why), "{condition}: {refused}");
    }
}

// ── Access path ─────────────────────────────────────────────────────

/// `text_match` over one label reads its matches from the index instead of
/// scanning the label: the plan names `TextIndexScan`, and the rows, columns
/// and scores are those of the scan-and-filter plan, which an inline property
/// filter keeps. The transaction's own uncommitted text is part of the
/// answer, as on the filter path.
#[test]
fn text_match_over_one_label_reads_through_the_index() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    for (name, body) in [
        ("a", "rust graph engine"),
        ("b", "golang services"),
        ("c", "rust rust storage"),
    ] {
        db.execute_cypher(&format!(
            "CREATE (:Article {{name: '{name}', kind: 'post', body: '{body}'}})"
        ))
        .expect("create article");
    }

    let indexed = "MATCH (n:Article) WHERE text_match(n.body, 'rust') \
                   RETURN n.name AS name, text_score(n.body, 'rust') AS score \
                   ORDER BY name";
    let scanned = "MATCH (n:Article {kind: 'post'}) WHERE text_match(n.body, 'rust') \
                   RETURN n.name AS name, text_score(n.body, 'rust') AS score \
                   ORDER BY name";
    let plan = db.explain_cypher(indexed).expect("explain");
    assert!(plan.contains("TextIndexScan"), "the index path:\n{plan}");
    assert!(!plan.contains("NodeScan"), "no label scan:\n{plan}");
    let plan = db.explain_cypher(scanned).expect("explain");
    assert!(plan.contains("TextFilter"), "the filter path:\n{plan}");

    let through_index = db.execute_cypher(indexed).expect("index path");
    assert_eq!(
        through_index,
        db.execute_cypher(scanned).expect("filter path")
    );
    let names: Vec<_> = through_index
        .iter()
        .map(|r| r.get("name").cloned())
        .collect();
    assert_eq!(
        names,
        [
            Some(Value::String("a".into())),
            Some(Value::String("c".into()))
        ]
    );

    // Binding after planning must preserve both access paths and their BM25
    // scores. Reusing the statement must use the current search term.
    for (query, operator) in [(indexed, "TextIndexScan"), (scanned, "TextFilter")] {
        let bound = query.replace("'rust'", "$term");
        for term in ["rust", "golang", "absent", "rust"] {
            let expected = db
                .execute_cypher(&query.replace("rust", term))
                .expect("literal search");
            let params = [("term".to_owned(), Value::String(term.into()))].into();
            let rows = db
                .execute_cypher_with_params(&bound, params)
                .expect("parameter search");
            assert_eq!(rows, expected, "{operator} for {term}");
        }
        let plan = db.explain_cypher(&bound).expect("explain parameter");
        assert!(plan.contains(operator), "{operator} expected:\n{plan}");
    }

    // An uncommitted article of the reading transaction is found.
    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(
        tx,
        "CREATE (:Article {name: 'd', kind: 'post', body: 'rust draft'})",
        None,
    )
    .expect("own write");
    let own = db
        .execute_in_transaction(tx, indexed, None)
        .expect("index path in the transaction");
    assert_eq!(own.len(), 3, "{own:?}");
    db.rollback_transaction(tx).expect("rollback");
}

/// Each score must equal its own one-search result even when a later
/// predicate scores the same node differently. Test both predicate orders.
#[test]
fn two_text_queries_keep_their_own_scores() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("index");
    db.execute_cypher("CREATE (:Article {body: 'engine engine graph'})")
        .expect("both terms");
    db.execute_cypher("CREATE (:Article {body: 'graph'})")
        .expect("different document frequencies");
    let single = |db: &mut Database, term: &str| {
        let rows = db
            .execute_cypher(&format!(
                "MATCH (a:Article) WHERE text_match(a.body, '{term}') \
                 RETURN a.body AS body, text_score(a.body, '{term}') AS score"
            ))
            .expect("one search");
        let row = rows
            .iter()
            .find(|row| row["body"] == Value::String("engine engine graph".into()))
            .expect("shared document");
        row["score"].clone()
    };
    let engine = single(&mut db, "engine");
    let graph = single(&mut db, "graph");
    assert_ne!(
        engine, graph,
        "the two scores must distinguish the searches"
    );
    for (a, b) in [("'engine'", "'graph'"), ("$engine", "$graph")] {
        for (first, second) in [(a, b), (b, a)] {
            let query = format!(
                "MATCH (a:Article) WHERE text_match(a.body, {first}) \
                 AND text_match(a.body, {second}) \
                 RETURN text_score(a.body, {a}) AS engine, text_score(a.body, {b}) AS graph"
            );
            let rows = db
                .execute_cypher_with_params(
                    &query,
                    [
                        ("engine".into(), Value::String("engine".into())),
                        ("graph".into(), Value::String("graph".into())),
                    ]
                    .into(),
                )
                .expect("paired searches");
            assert_eq!(rows.len(), 1, "{query}");
            assert_eq!(rows[0]["engine"], engine, "{query}");
            assert_eq!(rows[0]["graph"], graph, "{query}");
        }
    }
}

/// A wildcard keeps the search bindings for later clauses, including
/// after ordering. Only user-visible columns should reach the result.
#[test]
fn two_text_queries_keep_scores_across_with_star() {
    let (mut db, _dir) = papers();
    let params = [
        ("a", Value::String("hybrid".into())),
        ("b", Value::String("simulation".into())),
    ];
    let search = "MATCH (n:Paper) WHERE text_match(n.title, $a) AND text_match(n.title, $b)";
    let scores = "text_score(n.title, $a) AS a, text_score(n.title, $b) AS b";
    let direct = asked(&mut db, &format!("{search} RETURN {scores}"), &params).expect("direct");
    assert_eq!(direct.len(), 1);
    assert_ne!(direct[0]["a"], direct[0]["b"]);
    for via in [
        "WITH *",
        "WITH * ORDER BY text_score(n.title, $a) WITH DISTINCT *",
    ] {
        let rows = asked(
            &mut db,
            &format!("{search} {via} RETURN *, {scores}"),
            &params,
        )
        .expect("wildcard");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["a"], direct[0]["a"], "{via}");
        assert_eq!(rows[0]["b"], direct[0]["b"], "{via}");
        assert!(rows[0].keys().all(|key| !key.starts_with("``")));
    }
}

/// A wildcard in CALL returns its own posting score. The outer search
/// must still read its own score for every matching inner document.
#[test]
fn two_text_queries_keep_the_outer_score_after_call() {
    let (mut db, _dir) = papers();
    let params = [
        ("a", Value::String("systems".into())),
        ("b", Value::String("hybrid".into())),
    ];
    let search = "MATCH (n:Paper) WHERE text_match(n.title, $a)";
    let projection = "RETURN text_score(n.title, $a) AS score";
    let direct = asked(&mut db, &format!("{search} {projection}"), &params).expect("outer");
    assert_eq!(direct.len(), 1);
    let query = format!(
        "{search} CALL {{ MATCH (m:Paper) WHERE text_match(m.title, $b) RETURN * }} {projection}"
    );
    let rows = asked(&mut db, &query, &params).expect("call");
    assert_eq!(rows.len(), 2);
    for row in rows {
        assert_eq!(row, direct[0]);
    }
}

/// A sort key can read a different posting stream from the projection.
/// Opposite term frequencies expose ordering by the last predicate.
#[test]
fn two_text_queries_order_by_the_requested_score() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("index");
    for body in ["engine engine graph", "graph graph engine"] {
        db.execute_cypher(&format!(
            "CREATE (:Article {{body: '{body}', kind: 'post'}})"
        ))
        .expect("article");
    }
    for (first, last) in [("engine", "graph"), ("graph", "engine")] {
        let single = db
            .execute_cypher(&format!(
                "MATCH (a:Article) WHERE text_match(a.body, '{first}') \
                 RETURN a.body AS body, text_score(a.body, '{first}') AS score \
                 ORDER BY score DESC"
            ))
            .expect("one search");
        assert_eq!(single.len(), 2);
        assert_ne!(single[0]["score"], single[1]["score"]);
        let pair = db
            .execute_cypher(&format!(
                "MATCH (a:Article {{kind: 'post'}}) WHERE text_match(a.body, '{first}') \
                 AND text_match(a.body, '{last}') \
                 RETURN a.body AS body, text_score(a.body, '{first}') AS score \
                 ORDER BY text_score(a.body, '{first}') DESC"
            ))
            .expect("ordered searches");
        assert_eq!(pair, single);

        // A wildcard must not change the order or expose private score slots.
        for distinct in ["", "DISTINCT "] {
            let all = db
                .execute_cypher(&format!(
                    "MATCH (a:Article) WHERE text_match(a.body, '{first}') \
                     AND text_match(a.body, '{last}') RETURN {distinct}*, text_score(a.body, '{first}') AS score \
                     ORDER BY text_score(a.body, '{first}') DESC"
                ))
                .expect("ordered wildcard");
            assert_eq!(all.len(), single.len());
            for (row, expected) in all.iter().zip(&single) {
                assert_eq!(row["a.body"], expected["body"]);
                assert_eq!(row["score"], expected["score"]);
                assert!(row.keys().all(|name| !name.starts_with("``")));
            }
        }
    }
}

/// DISTINCT * retains the lone posting score. Both directions must order
/// by that score, even when the index naturally returns the opposite order.
#[test]
fn text_score_orders_distinct_wildcard() {
    let (mut db, _dir) = papers();
    for direction in ["ASC", "DESC"] {
        let query = "MATCH (n:Paper) WHERE text_match(n.title, 'hybrid')";
        let expected = db.execute_cypher(&format!(
            "{query} RETURN n.title AS title, text_score(n.title, 'hybrid') AS score ORDER BY score {direction}"
        )).expect("single score");
        assert_eq!(expected.len(), 2);
        assert_ne!(expected[0]["score"], expected[1]["score"]);
        let rows = db
            .execute_cypher(&format!(
                "{query} RETURN DISTINCT * ORDER BY text_score(n.title, 'hybrid') {direction}"
            ))
            .expect("order after distinct");
        assert_eq!(rows.len(), expected.len());
        for (row, reference) in rows.iter().zip(expected) {
            assert_eq!(row["n.title"], reference["title"]);
        }
    }
}

/// A comprehension scores its own traversal, independently of both
/// posting streams on the outer row.
#[test]
fn two_text_queries_keep_comprehension_scores_local() {
    let (mut db, _dir) = papers();
    db.execute_cypher(
        "MATCH (n:Paper {title: 'Hybrid hybrid simulation of long systems'}) \
         CREATE (n)-[:CITES]->(:Paper {title: 'graph graph database'})",
    )
    .expect("citation");
    let single = db
        .execute_cypher(
            "MATCH (m:Paper) WHERE text_match(m.title, 'graph') \
         RETURN text_score(m.title, 'graph') AS score",
        )
        .expect("standalone graph search");
    assert_eq!(single.len(), 1);
    let expected = Value::Array(vec![single[0]["score"].clone()]);
    for extra in ["", " AND text_match(m.title, 'database')"] {
        let pattern = format!("(n)-[:CITES]->(m:Paper) WHERE text_match(m.title, 'graph'){extra}");
        for expression in [
            format!("[{pattern} | text_score(m.title, 'graph')]"),
            format!("COLLECT {{ MATCH {pattern} RETURN text_score(m.title, 'graph') }}"),
        ] {
            let rows = db
                .execute_cypher(&format!(
                    "MATCH (n:Paper) WHERE text_match(n.title, 'hybrid') \
                 AND text_match(n.title, 'simulation') RETURN {expression} AS scores"
                ))
                .expect("nested scores");
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0]["scores"], expected, "{expression}");
        }
    }
}

/// A shared node correlates the two rows. Different posting scores on
/// the same node must never act as an extra equality condition.
#[test]
fn two_text_queries_correlate_by_node_not_score() {
    let (mut db, _dir) = papers();
    let rows = db
        .execute_cypher(
            "MATCH (n:Paper) WHERE text_match(n.title, 'hybrid') \
         RETURN n.title AS title, \
         COUNT { MATCH (n:Paper) WHERE text_match(n.title, 'simulation') } AS hits, \
         EXISTS { MATCH (n:Paper) WHERE text_match(n.title, 'simulation') } AS found \
         ORDER BY title",
        )
        .expect("correlated searches");
    assert_eq!(rows.len(), 2);
    for row in rows {
        let shared =
            row["title"] == Value::String("Hybrid hybrid simulation of long systems".into());
        assert_eq!(row["hits"], Value::Int(i64::from(shared)));
        assert_eq!(row["found"], Value::Bool(shared));
    }
}

/// A single search cannot provide a score for a different bound term.
#[test]
fn text_score_rejects_an_unrelated_parameter() {
    let (mut db, _dir) = papers();
    let err = asked(
        &mut db,
        "MATCH (n:Paper) WHERE text_match(n.title, $term) \
         RETURN text_score(n.title, $other) AS score",
        &[
            ("term", Value::String("hybrid".into())),
            ("other", Value::String("absent".into())),
        ],
    )
    .expect_err("unrelated term");
    assert!(err.to_string().contains("text_score"), "{err}");
}

/// UNWIND must read the same posting as a direct projection even when
/// a later predicate has scored the document differently.
#[test]
fn two_text_queries_unwind_the_requested_score() {
    let (mut db, _dir) = papers();
    let params = [
        ("a", Value::String("hybrid".into())),
        ("b", Value::String("simulation".into())),
    ];
    let search = "MATCH (n:Paper) WHERE text_match(n.title, $a) AND text_match(n.title, $b)";
    let direct = asked(
        &mut db,
        &format!("{search} RETURN text_score(n.title, $a) AS score"),
        &params,
    )
    .expect("direct");
    assert_eq!(direct.len(), 1);
    let rows = asked(
        &mut db,
        &format!("{search} UNWIND [text_score(n.title, $a)] AS score RETURN score"),
        &params,
    )
    .expect("unwind");
    assert_eq!(rows, direct);
}

/// Renaming the matched node must preserve the posting for its property.
#[test]
fn text_score_follows_the_matched_node_alias() {
    let (mut db, _dir) = papers();
    let search = "MATCH (n:Paper) WHERE text_match(n.title, 'simulation')";
    let direct = db
        .execute_cypher(&format!(
            "{search} RETURN text_score(n.title, 'simulation') AS score ORDER BY score"
        ))
        .expect("direct");
    assert!(!direct.is_empty());
    for via in [
        "WITH *, n AS article",
        "WITH *, n AS p WITH *, p AS article",
    ] {
        let rows = db.execute_cypher(&format!("{search} {via} RETURN text_score(article.title, 'simulation') AS score ORDER BY score")).expect("renamed node");
        assert_eq!(rows, direct);
    }
}

/// A different node with the same property name has no matching posting.
#[test]
fn text_score_rejects_another_node_alias() {
    let (mut db, _dir) = papers();
    let error = db
        .execute_cypher(
            "MATCH (n:Paper) WHERE text_match(n.title, 'simulation') MATCH (other:Paper) \
         WITH *, other AS article RETURN text_score(article.title, 'simulation') AS score",
        )
        .expect_err("unrelated node");
    assert!(error.to_string().contains("text_score"), "{error}");
}

/// Explicit projections must sort returned ties once, including top-k.
#[test]
fn two_text_queries_sort_explicit_ties_once() {
    let (mut db, _dir) = papers();
    for _ in 0..16 {
        db.execute_cypher("CREATE (:Paper {title: 'equal postings'})")
            .expect("equal scores");
    }
    for extra in ["", " AND text_match(n.title, 'postings')"] {
        for (limit, expected) in [("", 16), (" LIMIT 10", 10)] {
            let rows = db
                .execute_cypher(&format!(
                    "MATCH (n:Paper) WHERE text_match(n.title, 'equal'){extra} \
                 RETURN n.title AS title, rand() AS tie \
                 ORDER BY text_score(n.title, 'equal') DESC, tie{limit}"
                ))
                .expect("explicit projection");
            assert_eq!(rows.len(), expected);
            assert!(rows.iter().all(|row| row.len() == 2));
            let ties: Vec<_> = rows
                .iter()
                .map(|row| match row["tie"] {
                    Value::Float(value) => value,
                    _ => panic!("missing tie"),
                })
                .collect();
            assert!(ties.is_sorted(), "{ties:?}");
        }
    }
}

/// A volatile tie breaker must be evaluated once and sorted by its
/// projected value alongside the selected posting score.
#[test]
fn two_text_queries_sort_by_the_projected_tie() {
    let (mut db, _dir) = papers();
    for _ in 0..4 {
        db.execute_cypher("CREATE (:Paper {title: 'hybrid simulation'})")
            .expect("equal scores");
    }
    for term in ["hybrid", "simulation"] {
        let rows = db.execute_cypher(&format!(
            "MATCH (n:Paper) WHERE text_match(n.title, 'hybrid') AND text_match(n.title, 'simulation') \
             RETURN *, rand() AS tie, text_score(n.title, '{term}') AS score \
             ORDER BY text_score(n.title, '{term}') DESC, tie"
        )).expect("wildcard and tie");
        assert_eq!(rows.len(), 5);
        assert!(
            rows.iter()
                .all(|row| row.keys().all(|key| !key.starts_with("``")))
        );
        let keys: Vec<_> = rows
            .iter()
            .map(|row| match (&row["score"], &row["tie"]) {
                (Value::Float(score), Value::Float(tie)) => (-score, *tie),
                _ => panic!("missing sort keys"),
            })
            .collect();
        assert!(keys.is_sorted(), "{keys:?}");
    }
}

/// A different query has no paired posting stream. It must not borrow
/// the last predicate's BM25 score.
#[test]
fn two_text_queries_reject_an_unpaired_score() {
    let (mut db, _dir) = papers();
    let err = db
        .execute_cypher(
            "MATCH (n:Paper) WHERE text_match(n.title, 'hybrid') \
             AND text_match(n.title, 'simulation') \
             RETURN text_score(n.title, 'systems') AS score",
        )
        .expect_err("no matching search");
    assert!(err.to_string().contains("text_score"), "{err}");
}

/// The rows `query` answers with `params` bound.
fn asked(
    db: &mut Database,
    query: &str,
    params: &[(&str, Value)],
) -> Result<Vec<coordinode_query::executor::row::Row>, coordinode_embed::DatabaseError> {
    let params = params
        .iter()
        .map(|(name, value)| ((*name).to_string(), value.clone()))
        .collect();
    db.execute_cypher_with_params(query, params)
}

/// Papers with an indexed title, one of them cited from a review, so that a
/// title is searched both off the label and past a traversal.
fn papers() -> (Database, tempfile::TempDir) {
    let (mut db, dir) = open_db();
    for statement in [
        "CREATE TEXT INDEX paper_text ON :Paper(title) LANGUAGE \"en\"",
        "CREATE (:Review {name: 'r'})-[:CITES]->(:Paper {kind: 'p', title: 'Hybrid ranking'})",
        "MATCH (r:Review) CREATE (r)-[:CITES]->(:Paper {kind: 'p', title: 'Simulation'})",
        "CREATE (:Paper {kind: 'p', title: 'Hybrid hybrid simulation of long systems'})",
    ] {
        db.execute_cypher(statement).expect(statement);
    }
    (db, dir)
}

/// The text a parameter gives `text_match` finds the rows and scores the
/// same text written in the statement does, call after call of one statement,
/// whichever plan searches: the index itself, a filter over the label or one
/// past a traversal. Before, a parameter was no search at all and no row
/// passed.
#[test]
fn a_text_match_parameter_finds_what_its_literal_finds() {
    let (mut db, _dir) = papers();
    for (matched, operator) in [
        ("MATCH (n:Paper)", "TextIndexScan"),
        ("MATCH (n:Paper {kind: 'p'})", "TextFilter"),
        ("MATCH (:Review)-[:CITES]->(n:Paper)", "TextFilter"),
    ] {
        let statement = |text: &str| {
            format!(
                "{matched} WHERE text_match(n.title, {text}) \
                 RETURN n.title AS title, text_score(n.title, {text}) AS score ORDER BY title"
            )
        };
        let bound = statement("$text");
        let plan = db.explain_cypher(&bound).expect("explain");
        assert!(plan.contains(operator), "{operator} for {matched}:\n{plan}");
        // The same statement with one text after another, the first again.
        for (text, found) in [
            ("hybrid", true),
            ("simulation", true),
            ("absent", false),
            ("hybrid AND simulation", !matched.contains("CITES")),
            ("hybrid", true),
        ] {
            let written = db
                .execute_cypher(&statement(&format!("'{text}'")))
                .expect("literal");
            assert_eq!(!written.is_empty(), found, "{matched} {text}");
            let rows = asked(&mut db, &bound, &[("text", Value::String(text.into()))]);
            assert_eq!(rows.expect("parameter"), written, "{matched} {text}");
        }
    }
}

/// Each of two text searches of one condition decides on its own: a row the
/// first finds and the second does not is left out. Before, the score the
/// first left on the row passed for a match of a second given by parameter.
#[test]
fn a_second_text_match_by_parameter_excludes_what_it_does_not_find() {
    let (mut db, _dir) = papers();
    for matched in ["MATCH (n:Paper)", "MATCH (:Review)-[:CITES]->(n:Paper)"] {
        let statement = |text: &str| {
            format!(
                "{matched} WHERE text_match(n.title, 'hybrid') AND text_match(n.title, {text}) \
                 RETURN n.title AS title"
            )
        };
        let written = db
            .execute_cypher(&statement("'simulation'"))
            .expect("literal");
        assert_eq!(written.len(), usize::from(!matched.contains("CITES")));
        let simulation = ("text", Value::String("simulation".into()));
        assert_eq!(
            asked(&mut db, &statement("$text"), &[simulation]).expect("parameter"),
            written,
            "{matched}"
        );
    }
}

/// A text search inside a subquery takes its text from the call as well.
#[test]
fn a_text_match_parameter_reaches_a_subquery() {
    let (mut db, _dir) = papers();
    let statement = "MATCH (r:Review) RETURN \
                     COUNT { MATCH (r)-[:CITES]->(n:Paper) WHERE text_match(n.title, $text) } AS n";
    for (text, count) in [("hybrid", 1), ("absent", 0), ("hybrid simulation", 2)] {
        let rows = asked(&mut db, statement, &[("text", Value::String(text.into()))]);
        assert_eq!(
            rows.expect("parameter")[0].get("n"),
            Some(&Value::Int(count)),
            "{text}"
        );
    }
}

/// The language of the query is taken from the call too: read in English,
/// `running` is the stored `run`. Read without stemming it is not.
#[test]
fn a_text_match_language_parameter_names_the_language() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX note_text ON :Note(body) LANGUAGE \"english\"")
        .expect("create text index");
    db.execute_cypher("CREATE (:Note {kind: 'post', body: 'a long run'})")
        .expect("create note");
    // Both access paths must visit the optional language on every execution.
    for (pattern, operator) in [
        ("(n:Note)", "TextIndexScan"),
        ("(n:Note {kind: 'post'})", "TextFilter"),
    ] {
        let statement =
            format!("MATCH {pattern} WHERE text_match(n.body, $text, $lang) RETURN n.body AS body");
        let plan = db.explain_cypher(&statement).expect("explain parameter");
        assert!(plan.contains(operator), "{operator} expected:\n{plan}");
        for (language, count) in [("english", 1), ("none", 0)] {
            let params = [
                ("text", Value::String("running".into())),
                ("lang", Value::String(language.into())),
            ];
            let rows = asked(&mut db, &statement, &params).expect("parameter");
            assert_eq!(rows.len(), count, "{operator} with {language}");
        }
    }
}

/// What the call binds is checked before anything is searched, on every path
/// and for every call: a missing parameter and one that is no string are
/// refused by name, and NULL matches nothing, as in any predicate.
#[test]
fn a_text_match_refuses_a_parameter_that_is_no_text() {
    let (mut db, _dir) = papers();
    for matched in [
        "MATCH (n:Paper)",
        "MATCH (n:Paper {kind: 'p'})",
        // No row reaches the search.
        "MATCH (:Nowhere)-[:CITES]->(n:Paper)",
    ] {
        let statement = format!("{matched} WHERE text_match(n.title, $text) RETURN n");
        let missing = asked(&mut db, &statement, &[]).expect_err("no $text");
        assert!(missing.to_string().contains("$text"), "{missing}");
        let other = asked(&mut db, &statement, &[("other", Value::Int(1))]).expect_err("no $text");
        assert!(other.to_string().contains("$text"), "{other}");
        let number = asked(&mut db, &statement, &[("text", Value::Int(7))]).expect_err("a number");
        assert!(number.to_string().contains("must be a string"), "{number}");
        let null = asked(&mut db, &statement, &[("text", Value::Null)]).expect("null");
        assert!(null.is_empty(), "{null:?}");
    }
}

/// A text index whose reader cannot follow its last commit refuses its
/// searches with the typed not-ready refusal through every public path, a
/// statement's `text_match` and a direct search alike, never as an
/// unsupported query or an untyped failure, so a caller can tell a
/// transient refusal from a query that cannot run. Before, the refusal
/// reached the caller as `Unsupported` or `Other`.
#[test]
fn a_lagging_text_index_refuses_with_a_typed_not_ready() {
    use coordinode_search::tantivy::multi_lang::TextRequest;
    use coordinode_search::tantivy::pending::Matches;
    use core::sync::atomic::Ordering::SeqCst;
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.text_index_registry()
        .with_index("Article", "body", |index, _| {
            // Every move of the reader fails, the worker's retries included.
            index.inner().hooks.fail_reloads.store(u32::MAX, SeqCst);
            Ok(())
        })
        .expect("hook")
        .expect("registered");
    db.execute_cypher("CREATE (:Article {body: 'rust graph'})")
        .expect("create article");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !db.text_index_registry().any_lagging() {
        assert!(std::time::Instant::now() < deadline, "never folded");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }

    let statement = db
        .execute_cypher("MATCH (n:Article) WHERE text_match(n.body, 'rust') RETURN n")
        .expect_err("a statement over the lagging index refuses");
    let direct = db
        .text_search(
            "Article",
            "body",
            TextRequest::Terms {
                query: "rust",
                language: None,
                snippets: false,
            },
            Matches::Top(10),
        )
        .expect_err("a direct search refuses");
    for refused in [statement, direct] {
        assert!(
            format!("{refused:?}").starts_with("TextIndexNotReady"),
            "{refused:?}"
        );
    }
}

// ── Transactional maintenance ──────────────────────────────────────

/// A text change in a transaction that rolls back is never searchable: the
/// node keeps its committed text, and a search for the discarded words
/// finds nothing, while a search for the committed words still finds it.
#[test]
fn a_rolled_back_text_change_is_not_searchable() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'committed words'})")
        .expect("create");

    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(
        tx,
        "MATCH (n:Article {title: 'a'}) SET n.body = 'discarded secret'",
        None,
    )
    .expect("set in transaction");
    db.rollback_transaction(tx).expect("rollback");

    let found = |db: &mut Database, words: &str| {
        db.execute_cypher(&format!(
            "MATCH (n:Article) WHERE text_match(n.body, '{words}') RETURN n.title AS t"
        ))
        .expect("search")
        .len()
    };
    assert_eq!(found(&mut db, "secret"), 0, "the rolled-back text leaked");
    assert_eq!(found(&mut db, "committed"), 1, "the committed text is gone");
}

/// A node whose indexed property stops being text leaves the index: its old
/// words no longer find it. The index follows the committed record, so a
/// value of another type takes the node out as a removal would.
#[test]
fn a_property_set_to_a_non_text_value_leaves_the_index() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'vanishing words'})")
        .expect("create");
    db.execute_cypher("MATCH (n:Article {title: 'a'}) SET n.body = 42")
        .expect("set a number");

    let rows = db
        .execute_cypher(
            "MATCH (n:Article) WHERE text_match(n.body, 'vanishing') RETURN n.title AS t",
        )
        .expect("search");
    assert!(
        rows.is_empty(),
        "the old text still finds the node: {rows:?}"
    );
}

/// The index is keyed on a node's type, which a label change cannot move:
/// taking the indexed type away is refused, and the node stays indexed under
/// it, while an auxiliary label added beside it changes nothing.
#[test]
fn a_node_keeps_its_indexed_type() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE LABEL Pinned AUXILIARY")
        .expect("auxiliary label");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'wandering words'})")
        .expect("create");
    let err = db
        .execute_cypher("MATCH (n:Article {title: 'a'}) REMOVE n:Article SET n:Note")
        .expect_err("the node's type cannot change");
    assert!(err.to_string().contains("type"), "{err}");
    db.execute_cypher("MATCH (n:Article {title: 'a'}) SET n:Pinned")
        .expect("auxiliary label added");

    let rows = db
        .execute_cypher(
            "MATCH (n:Article) WHERE text_match(n.body, 'wandering') RETURN n.title AS t",
        )
        .expect("search");
    assert_eq!(rows.len(), 1, "the node is indexed under its type");
}

/// A transaction searches its own uncommitted text: its SET is found by the
/// new words and no longer by the old ones, and a node it created is found;
/// a search outside it sees none of that, and after rollback nothing stays.
#[test]
fn a_transaction_searches_its_own_uncommitted_text() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'committed words'})")
        .expect("create");

    let titles_in = |db: &mut Database, tx, words: &str| -> Vec<String> {
        let mut found: Vec<String> = db
            .execute_in_transaction(
                tx,
                &format!(
                    "MATCH (n:Article) WHERE text_match(n.body, '{words}') RETURN n.title AS t"
                ),
                None,
            )
            .expect("search in transaction")
            .into_iter()
            .filter_map(|row| match row.get("t") {
                Some(Value::String(t)) => Some(t.clone()),
                _ => None,
            })
            .collect();
        found.sort();
        found
    };

    let tx = db.begin_transaction().expect("begin");
    db.execute_in_transaction(
        tx,
        "MATCH (n:Article {title: 'a'}) SET n.body = 'private words'",
        None,
    )
    .expect("set");
    db.execute_in_transaction(
        tx,
        "CREATE (:Article {title: 'b', body: 'private draft'})",
        None,
    )
    .expect("create in transaction");

    assert_eq!(titles_in(&mut db, tx, "private"), ["a", "b"]);
    assert!(titles_in(&mut db, tx, "committed").is_empty());
    assert!(
        titles(&mut db, "private").is_empty(),
        "uncommitted text leaked"
    );
    assert_eq!(titles(&mut db, "committed"), ["a"]);

    db.rollback_transaction(tx).expect("rollback");
    assert!(titles(&mut db, "private").is_empty());
    assert_eq!(titles(&mut db, "committed"), ["a"]);
}

// ── Writes the index has not folded ────────────────────────────────

fn node_id(db: &mut Database, title: &str) -> u64 {
    let rows = db
        .execute_cypher(&format!(
            "MATCH (n:Article {{title: '{title}'}}) RETURN id(n) AS id"
        ))
        .expect("id");
    match rows[0].get("id") {
        Some(Value::Int(id)) => *id as u64,
        other => panic!("no id for {title}: {other:?}"),
    }
}

fn titles(db: &mut Database, words: &str) -> Vec<String> {
    let mut found: Vec<String> = db
        .execute_cypher(&format!(
            "MATCH (n:Article) WHERE text_match(n.body, '{words}') RETURN n.title AS t"
        ))
        .expect("search")
        .into_iter()
        .filter_map(|row| match row.get("t") {
            Some(Value::String(t)) => Some(t.clone()),
            _ => None,
        })
        .collect();
    found.sort();
    found
}

/// Hold the text indexes' coverage on a subscription whose events are never
/// released, as a worker that has folded nothing since this call would; the
/// worker's own folds go on, and are waited out so they cannot overwrite what
/// the test plants in the index afterwards.
pub(super) struct HeldCoverage {
    _held: coordinode_storage::engine::applied::AppliedSubscription,
    pub(super) worker: std::sync::Arc<coordinode_query::index::IndexCoverage>,
}

impl HeldCoverage {
    pub(super) fn hold(db: &Database, capacity: usize) -> Self {
        let registry = db.text_index_registry();
        let worker = registry.coverage().expect("the worker's coverage");
        let held = db.engine().subscribe_applied_retained(
            coordinode_storage::engine::partition::Partition::Node,
            capacity,
        );
        registry.set_coverage(std::sync::Arc::new(
            coordinode_query::index::IndexCoverage::new(held.position()),
        ));
        Self {
            _held: held,
            worker,
        }
    }

    pub(super) fn await_worker(&self) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        while !self.worker.delta(1).is_empty() {
            assert!(
                std::time::Instant::now() < deadline,
                "the worker never folded"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
}

/// A search never waits for the text worker: the nodes written by commits it
/// has not folded are read from the store and searched in place of the
/// index's own documents of them. The index here holds stale text for each
/// of them, as a lagging worker leaves it: a rewritten node, a deleted one,
/// and none for a new one.
#[test]
fn a_search_answers_unfolded_writes_from_the_store() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'stale rust words'})")
        .expect("create a");
    db.execute_cypher("CREATE (:Article {title: 'b', body: 'doomed rust words'})")
        .expect("create b");
    db.execute_cypher("CREATE (:Article {title: 'u', body: 'untouched rust words'})")
        .expect("create u");
    let (a, b) = (node_id(&mut db, "a"), node_id(&mut db, "b"));

    let held = HeldCoverage::hold(&db, 1024);
    db.execute_cypher("MATCH (n:Article {title: 'a'}) SET n.body = 'fresh golang words'")
        .expect("rewrite a");
    db.execute_cypher("MATCH (n:Article {title: 'b'}) DETACH DELETE n")
        .expect("delete b");
    db.execute_cypher("CREATE (:Article {title: 'c', body: 'brand new rust'})")
        .expect("create c");
    held.await_worker();
    db.text_index_registry()
        .apply_changes(
            "Article",
            "body",
            &planted(&[
                (a, Some("stale rust words")),
                (b, Some("doomed rust words")),
            ]),
        )
        .expect("plant stale text");

    assert_eq!(titles(&mut db, "rust"), ["c", "u"]);
    assert_eq!(titles(&mut db, "golang"), ["a"]);
    assert!(titles(&mut db, "stale").is_empty());
    assert!(titles(&mut db, "doomed").is_empty());
}

/// A fuzzy search and a search with highlighted snippets answer unfolded
/// writes as the plain one does: the edit-1 neighbourhood and the snippet
/// come from the text the store holds now, never from the stale document
/// the index still has.
#[test]
fn fuzzy_and_snippet_searches_answer_unfolded_writes_from_the_store() {
    use coordinode_search::tantivy::multi_lang::TextRequest;
    use coordinode_search::tantivy::pending::Matches;

    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'stale rust words'})")
        .expect("create a");
    let a = node_id(&mut db, "a");

    let held = HeldCoverage::hold(&db, 1024);
    db.execute_cypher("MATCH (n:Article {title: 'a'}) SET n.body = 'fresh golang words'")
        .expect("rewrite a");
    held.await_worker();
    db.text_index_registry()
        .apply_changes(
            "Article",
            "body",
            &planted(&[(a, Some("stale rust words"))]),
        )
        .expect("plant stale text");

    let search = |request| {
        db.text_search("Article", "body", request, Matches::Top(10))
            .expect("search")
            .expect("the index exists")
    };
    let fuzzy = |query| TextRequest::Fuzzy {
        query,
        snippets: true,
    };
    // One edit away from the new word, and from the stale one.
    let found = search(fuzzy("golanf"));
    assert_eq!(found.iter().map(|r| r.node_id).collect::<Vec<_>>(), [a]);
    assert!(
        found[0].snippet_html.contains("<b>golang</b>"),
        "the snippet is the store's text: {}",
        found[0].snippet_html
    );
    assert!(search(fuzzy("rusq")).is_empty(), "the stale text is gone");

    let found = search(TextRequest::Terms {
        query: "golang",
        language: None,
        snippets: true,
    });
    assert_eq!(found.iter().map(|r| r.node_id).collect::<Vec<_>>(), [a]);
    assert!(
        found[0].snippet_html.contains("fresh"),
        "{}",
        found[0].snippet_html
    );
}

/// The fuzzy form the query syntax documents, `word~N`, matches words within
/// N edits of `word`.
#[test]
fn a_documented_fuzzy_term_matches_within_its_distance() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'raft consensus algorithm'})")
        .expect("create a");
    db.execute_cypher("CREATE (:Article {title: 'b', body: 'cooking recipes'})")
        .expect("create b");
    assert_eq!(titles(&mut db, "konsensus~2"), ["a"], "two edits away");
    assert_eq!(titles(&mut db, "consensos~1"), ["a"], "one edit away");
    assert!(
        titles(&mut db, "kansensos~1").is_empty(),
        "three edits away"
    );
}

/// Read the failure hooks of the `:Article(body)` text index.
fn article_body_hooks<T>(
    db: &Database,
    read: impl FnOnce(&coordinode_search::tantivy::TestHooks) -> T,
) -> T {
    db.text_index_registry()
        .with_index("Article", "body", |index, _| Ok(read(&index.inner().hooks)))
        .expect("hooks")
        .expect("registered")
}

/// Wait until `fired` holds of the `:Article(body)` index's hooks. A step
/// on the index holds its lock to the end, and the hooks are read under the
/// same lock, so a hook seen spent belongs to a step that has finished.
fn await_hooks(
    db: &Database,
    what: &str,
    fired: impl Fn(&coordinode_search::tantivy::TestHooks) -> bool,
) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !article_body_hooks(db, &fired) {
        assert!(std::time::Instant::now() < deadline, "never: {what}");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// Assert `refused` is the not-ready refusal of the `:Article(body)` index.
fn assert_article_body_not_ready(refused: &coordinode_embed::DatabaseError) {
    assert!(
        matches!(
            refused,
            coordinode_embed::DatabaseError::TextIndexNotReady { label, property, .. }
                if label == "Article" && property == "body"
        ),
        "{refused:?}"
    );
}

/// Wait until the worker folded every write it was given.
pub(super) fn await_folded(db: &Database) {
    let coverage = db
        .text_index_registry()
        .coverage()
        .expect("the worker's coverage");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !coverage.delta(1).is_empty() {
        assert!(std::time::Instant::now() < deadline, "never folded");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// A worker whose fold of a write is refused before it publishes anything,
/// and whose rebuild after it is refused the same way, releases nothing: the
/// write stays in the delta and a search finds the node from the store, while
/// the index keeps serving the commit it holds. The test waits for both
/// refused commits, not for a guessed time, and requires the delta to name b
/// alone, so the searches below read a from the index, not every node from
/// the store. Bug prevented: a write the index never took was released, so a
/// search missed it.
#[test]
fn a_write_the_worker_cannot_fold_is_answered_from_the_store() {
    use coordinode_core::graph::node::NodeId;
    use coordinode_query::index::IndexDelta;
    use core::sync::atomic::Ordering::{Acquire, Release};
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'stale rust words'})")
        .expect("create a");
    let a = node_id(&mut db, "a");
    await_folded(&db);

    // Every later commit is refused before it is prepared.
    article_body_hooks(&db, |hooks| hooks.refuse_commits.store(u32::MAX, Release));
    db.execute_cypher("CREATE (:Article {title: 'b', body: 'fresh golang words'})")
        .expect("create b");
    let b = node_id(&mut db, "b");
    // The fold of b, then the rebuild after it, both refused.
    await_hooks(&db, "two refused commits", |hooks| {
        hooks.refuse_commits.load(Acquire) <= u32::MAX - 2
    });

    let delta = db
        .text_index_registry()
        .coverage()
        .expect("the worker's coverage")
        .delta(1);
    let IndexDelta::Nodes(nodes) = delta else {
        panic!("the delta is known: {delta:?}");
    };
    assert!(
        nodes.contains(&NodeId::from_raw(b)),
        "the unfolded write was released"
    );
    assert!(
        !nodes.contains(&NodeId::from_raw(a)),
        "a, folded before, is the index's"
    );
    assert_eq!(titles(&mut db, "golang"), ["b"]);
    // The commit the index holds is still read: a's text comes from it.
    assert_eq!(titles(&mut db, "rust"), ["a"]);
}

/// A commit whose outcome cannot be read back refuses every search of the
/// index with the typed not-ready refusal, a statement's and a direct one
/// alike, rather than answering from what the index may or may not hold.
/// Bug prevented: searches answered from an index whose last commit is not
/// known to have landed.
#[test]
fn a_commit_whose_outcome_is_unknown_refuses_searches() {
    use coordinode_search::tantivy::multi_lang::TextRequest;
    use coordinode_search::tantivy::pending::Matches;
    use core::sync::atomic::Ordering::{Acquire, Release};
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'stale rust words'})")
        .expect("create a");
    await_folded(&db);

    article_body_hooks(&db, |hooks| hooks.lose_commit_readback.store(true, Release));
    db.execute_cypher("CREATE (:Article {title: 'b', body: 'fresh golang words'})")
        .expect("create b");
    await_hooks(&db, "the commit's read-back lost", |hooks| {
        !hooks.lose_commit_readback.load(Acquire)
    });

    let statement = db
        .execute_cypher("MATCH (n:Article) WHERE text_match(n.body, 'golang') RETURN n")
        .expect_err("a statement over an index of unknown state refuses");
    let direct = db
        .text_search(
            "Article",
            "body",
            TextRequest::Terms {
                query: "golang",
                language: None,
                snippets: false,
            },
            Matches::Top(10),
        )
        .expect_err("a direct search refuses");
    for refused in [statement, direct] {
        assert_article_body_not_ready(&refused);
    }
}

/// When the writes the index lacks are not known (an event was dropped), a
/// search reads every node of the label from the store instead of trusting
/// the index for any of them.
#[test]
fn an_unknown_delta_answers_from_the_store_alone() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'stale rust words'})")
        .expect("create a");
    let a = node_id(&mut db, "a");

    // A queue of one: the second write is dropped, so the delta is unknown.
    let held = HeldCoverage::hold(&db, 1);
    db.execute_cypher("MATCH (n:Article {title: 'a'}) SET n.body = 'fresh golang words'")
        .expect("rewrite a");
    db.execute_cypher("CREATE (:Article {title: 'c', body: 'brand new rust'})")
        .expect("create c");
    held.await_worker();
    db.text_index_registry()
        .apply_changes(
            "Article",
            "body",
            &planted(&[(a, Some("stale rust words"))]),
        )
        .expect("plant stale text");

    assert_eq!(titles(&mut db, "rust"), ["c"]);
    assert_eq!(titles(&mut db, "golang"), ["a"]);
}

// ── Ranking against an index built from the same documents ─────────

const WORDS: [&str; 6] = ["rust", "graph", "engine", "vector", "index", "storage"];
/// Single words, a phrase and a prefix: every query shape a search runs.
const QUERIES: [&str; 8] = [
    "rust",
    "graph",
    "engine",
    "vector",
    "index",
    "storage",
    "\"rust graph\"",
    "stor*",
];

/// Each :Doc's BM25 score for `query`, by name, as `db` answers it (inside
/// transaction `tx` when given). Names are unique, so a second row of one is
/// a match answered twice and fails the test.
fn doc_scores(
    db: &mut Database,
    tx: Option<TransactionId>,
    query: &str,
) -> std::collections::BTreeMap<String, f64> {
    let statement = format!(
        "MATCH (n:Doc) WHERE text_match(n.body, '{query}') \
         RETURN n.name AS name, text_score(n.body, '{query}') AS score"
    );
    let rows = match tx {
        Some(tx) => db.execute_in_transaction(tx, &statement, None),
        None => db.execute_cypher(&statement),
    }
    .expect("full-text read");
    let mut scores = std::collections::BTreeMap::new();
    for row in &rows {
        let name = match row.get("name") {
            Some(Value::String(s)) => s.clone(),
            other => panic!("expected a name, got {other:?}"),
        };
        let score = match row.get("score") {
            Some(Value::Float(f)) => *f,
            other => panic!("expected a score, got {other:?}"),
        };
        if let Some(earlier) = scores.insert(name, score) {
            panic!("{query} answered a match twice, scored {earlier} and {score}: {rows:?}");
        }
    }
    scores
}

/// Compare every query's matches and scores in `db` (inside `tx` when given)
/// with a database that holds only `live`, indexed from nothing.
fn assert_ranks_as_built_from(
    db: &mut Database,
    tx: Option<TransactionId>,
    live: &std::collections::BTreeMap<String, String>,
) {
    assert_answers_as_built_from(db, tx, live, &QUERIES);
}

/// [`assert_ranks_as_built_from`] for the queries given.
fn assert_answers_as_built_from(
    db: &mut Database,
    tx: Option<TransactionId>,
    live: &std::collections::BTreeMap<String, String>,
    queries: &[&str],
) {
    let (mut model, model_dir) = open_db();
    model
        .execute_cypher("CREATE TEXT INDEX doc_body ON :Doc(body)")
        .expect("create text index");
    for (name, body) in live {
        model
            .execute_cypher(&format!("CREATE (:Doc {{name: '{name}', body: '{body}'}})"))
            .expect("model doc");
    }
    // The model answers from its index alone, not from the writes the index
    // has yet to take, or both sides could share a fault of that path.
    await_folded(&model);
    for query in queries {
        let ours = doc_scores(db, tx, query);
        let expected = doc_scores(&mut model, None, query);
        assert_eq!(
            ours.keys().collect::<Vec<_>>(),
            expected.keys().collect::<Vec<_>>(),
            "matches of {query}"
        );
        for (name, score) in &ours {
            let want = expected[name];
            assert!(
                (score - want).abs() <= 1e-4 * want.abs().max(1.0),
                "score of {name} for {query}: {score} against {want}"
            );
        }
    }
    // The database first, so its index worker stops before its directory
    // goes away.
    drop(model);
    drop(model_dir);
}

/// Random rewrites and deletions of existing :Doc nodes and new ones, over a
/// small vocabulary, applied by `run`; the documents left, by name.
fn churn(
    seed: u64,
    steps: usize,
    live: &mut std::collections::BTreeMap<String, String>,
    created: &mut usize,
    run: &mut dyn FnMut(&str),
) {
    // xorshift64: a fixed sequence, so a failure reproduces.
    let mut state = seed;
    let mut next = move |bound: usize| -> usize {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % bound as u64) as usize
    };
    for _ in 0..steps {
        let body: Vec<&str> = (0..1 + next(6)).map(|_| WORDS[next(WORDS.len())]).collect();
        let body = body.join(" ");
        let choice = next(3);
        if live.is_empty() || choice == 0 {
            let name = format!("d{created}");
            *created += 1;
            run(&format!("CREATE (:Doc {{name: '{name}', body: '{body}'}})"));
            live.insert(name, body);
            continue;
        }
        let name = live
            .keys()
            .nth(next(live.len()))
            .expect("a live doc")
            .clone();
        if choice == 1 {
            run(&format!(
                "MATCH (n:Doc {{name: '{name}'}}) SET n.body = '{body}'"
            ));
            live.insert(name, body);
        } else {
            run(&format!("MATCH (n:Doc {{name: '{name}'}}) DETACH DELETE n"));
            live.remove(&name);
        }
    }
}

/// Commits the index has not folded rank as an index holding them would:
/// the index here keeps the text every document had before the churn, as a
/// lagging worker leaves it, and the search replaces those documents with
/// the store's and scores both sides against the corpus they make together.
/// Words, a phrase and a prefix are compared, matches and BM25 scores, with
/// a database indexed from the surviving documents alone.
#[test]
fn unfolded_writes_rank_as_an_index_holding_them() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX doc_body ON :Doc(body)")
        .expect("create text index");
    let mut live = std::collections::BTreeMap::new();
    let mut created = 0;
    churn(
        0x9E37_79B9_7F4A_7C15,
        20,
        &mut live,
        &mut created,
        &mut |s| {
            db.execute_cypher(s).expect("write");
        },
    );
    let before: Vec<(u64, String)> = live
        .iter()
        .map(|(name, body)| {
            let rows = db
                .execute_cypher(&format!(
                    "MATCH (n:Doc {{name: '{name}'}}) RETURN id(n) AS id"
                ))
                .expect("id");
            let id = match rows[0].get("id") {
                Some(Value::Int(id)) => *id as u64,
                other => panic!("no id for {name}: {other:?}"),
            };
            (id, body.clone())
        })
        .collect();
    let before: Vec<(u64, Option<&str>)> = before
        .iter()
        .map(|(id, body)| (*id, Some(body.as_str())))
        .collect();

    let held = HeldCoverage::hold(&db, 4096);
    churn(
        0xD1B5_4A32_D192_ED03,
        40,
        &mut live,
        &mut created,
        &mut |s| {
            db.execute_cypher(s).expect("write");
        },
    );
    held.await_worker();
    db.text_index_registry()
        .apply_changes("Doc", "body", &planted(&before))
        .expect("plant the text before the churn");

    assert_ranks_as_built_from(&mut db, None, &live);
}

/// A transaction's own uncommitted writes rank as an index holding them
/// would: inside it, every query's matches and scores are those of a
/// database indexed from the documents the transaction sees.
#[test]
fn own_writes_rank_as_an_index_holding_them() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX doc_body ON :Doc(body)")
        .expect("create text index");
    let mut live = std::collections::BTreeMap::new();
    let mut created = 0;
    churn(
        0x9E37_79B9_7F4A_7C15,
        20,
        &mut live,
        &mut created,
        &mut |s| {
            db.execute_cypher(s).expect("write");
        },
    );

    let tx = db.begin_transaction().expect("begin");
    churn(
        0xD1B5_4A32_D192_ED03,
        40,
        &mut live,
        &mut created,
        &mut |s| {
            db.execute_in_transaction(tx, s, None)
                .expect("write in transaction");
        },
    );
    assert_ranks_as_built_from(&mut db, Some(tx), &live);
    db.rollback_transaction(tx).expect("rollback");
}

/// One text index read by three views at once: a transaction begun over
/// `start`, the latest commit after document `later` was written, and a
/// transaction on top of that commit with its own uncommitted `own`. Each is
/// asked `queries` and must answer as an index holding exactly its documents;
/// the scores of the first query are returned in that order. With `folded`
/// the index holds the later commit itself, otherwise it is read from the
/// store.
fn three_views_of_one_text_index(
    start: &[(&str, String)],
    later: (&str, String),
    own: (&str, String),
    queries: &[&str],
    folded: bool,
) -> (
    Database,
    tempfile::TempDir,
    Option<HeldCoverage>,
    [std::collections::BTreeMap<String, f64>; 3],
) {
    let write = |live: &std::collections::BTreeMap<String, String>,
                 (name, body): &(&str, String)| {
        if live.contains_key(*name) {
            format!("MATCH (n:Doc {{name: '{name}'}}) SET n.body = '{body}'")
        } else {
            format!("CREATE (:Doc {{name: '{name}', body: '{body}'}})")
        }
    };
    let (mut db, dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX doc_body ON :Doc(body)")
        .expect("create text index");
    let mut before = std::collections::BTreeMap::new();
    for doc in start {
        db.execute_cypher(&write(&before, doc)).expect("start doc");
        before.insert(doc.0.to_owned(), doc.1.clone());
    }
    await_folded(&db);
    let held = (!folded).then(|| HeldCoverage::hold(&db, 1024));

    let earlier = db.begin_transaction().expect("begin at the start");
    db.execute_cypher(&write(&before, &later))
        .expect("later commit");
    let mut latest = before.clone();
    latest.insert(later.0.to_owned(), later.1.clone());
    if folded {
        await_folded(&db);
    }
    let writer = db.begin_transaction().expect("begin after the commit");
    db.execute_in_transaction(writer, &write(&latest, &own), None)
        .expect("own write");
    let mut private = latest.clone();
    private.insert(own.0.to_owned(), own.1.clone());

    let views = [
        (Some(earlier), &before),
        (None, &latest),
        (Some(writer), &private),
    ];
    let scores = views.map(|(tx, live)| {
        assert_answers_as_built_from(&mut db, tx, live, queries);
        doc_scores(&mut db, tx, queries[0])
    });
    db.rollback_transaction(writer)
        .expect("rollback the writer");
    assert_answers_as_built_from(&mut db, None, &latest, queries);
    db.rollback_transaction(earlier).expect("end the reader");
    (db, dir, held, scores)
}

/// The order of two matches follows the view's own corpus. Only a document
/// that does not match changes, and only its length: over short documents
/// the short match leads, over long ones the match with more occurrences.
#[test]
fn a_change_away_from_the_matches_reorders_them_in_its_own_view_only() {
    use coordinode_search::tantivy::multi_lang::TextRequest;
    use coordinode_search::tantivy::pending::Matches;

    let words = |hits: usize, word: &str, count: usize| {
        let all = std::iter::repeat_n("rust", hits).chain(std::iter::repeat_n(word, count));
        all.collect::<Vec<_>>().join(" ")
    };
    let mut start = vec![
        ("short", words(1, "graph", 3)),
        ("frequent", words(3, "graph", 29)),
    ];
    for name in ["f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7"] {
        start.push((name, words(0, "engine", 1)));
    }
    for folded in [false, true] {
        let (mut db, _dir, _held, [earlier, latest, own]) = three_views_of_one_text_index(
            &start,
            ("f0", words(0, "engine", 600)),
            ("f0", words(0, "engine", 1)),
            &["rust"],
            folded,
        );
        assert!(earlier["short"] > earlier["frequent"], "{earlier:?}");
        assert!(latest["frequent"] > latest["short"], "{latest:?}");
        assert!(own["short"] > own["frequent"], "{own:?}");

        // A search for the best match alone agrees with the whole ranking.
        let rows = db
            .execute_cypher("MATCH (n:Doc {name: 'frequent'}) RETURN id(n) AS id")
            .expect("id");
        let best = db
            .text_search(
                "Doc",
                "body",
                TextRequest::Terms {
                    query: "rust",
                    language: None,
                    snippets: false,
                },
                Matches::Top(1),
            )
            .expect("search")
            .expect("the index exists");
        let best: Vec<Value> = best.iter().map(|h| Value::Int(h.node_id as i64)).collect();
        assert_eq!(rows.len(), 1);
        let frequent = rows[0].get("id").expect("the node's id").clone();
        assert_eq!(best, [frequent]);
    }
}

/// A word first written by a later commit, or by the reader itself, is one
/// more word a prefix starts in that view and in no other, and counts in the
/// scores there alone.
#[test]
fn a_prefix_matches_a_new_word_in_the_views_that_hold_it() {
    let start = [
        ("old", "storage graph".to_owned()),
        ("other", "engine graph".to_owned()),
    ];
    for folded in [false, true] {
        let (_db, _dir, _held, views) = three_views_of_one_text_index(
            &start,
            ("new", "storm graph".to_owned()),
            ("mine", "stork graph".to_owned()),
            &["stor*", "graph", "storm", "stork"],
            folded,
        );
        let names = views.map(|scores| scores.into_keys().collect::<Vec<_>>());
        assert_eq!(names[0], ["old"]);
        assert_eq!(names[1], ["new", "old"]);
        assert_eq!(names[2], ["mine", "new", "old"]);
    }
}

/// A commit refused for a write conflict leaves nothing searchable: the
/// winner's text is found, the loser's is not, in the index and through the
/// writes it has not folded alike.
#[test]
fn a_refused_commit_is_not_searchable() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'committed words'})")
        .expect("create");

    let winner = db.begin_transaction().expect("begin");
    let loser = db.begin_transaction().expect("begin");
    db.execute_in_transaction(
        winner,
        "MATCH (n:Article {title: 'a'}) SET n.body = 'fresh golang words'",
        None,
    )
    .expect("winner's write");
    db.execute_in_transaction(
        loser,
        "MATCH (n:Article {title: 'a'}) SET n.body = 'private draft'",
        None,
    )
    .expect("loser's write");
    db.commit_transaction(winner)
        .expect("the first commit lands");
    assert!(
        db.commit_transaction(loser).is_err(),
        "the second writer of the node must be refused"
    );

    assert_eq!(titles(&mut db, "golang"), ["a"]);
    assert!(
        titles(&mut db, "private").is_empty(),
        "the refused text leaked"
    );
    assert!(titles(&mut db, "committed").is_empty());
}

/// An index left behind the store by a crash is not trusted after reopen:
/// the text it held for a node rewritten and one deleted before the crash is
/// replaced by what the store holds, and a node it never took is found.
#[test]
fn an_index_behind_the_store_at_a_crash_is_caught_up_on_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");
    let (a, b) = {
        let mut db = Database::open(dir.path()).expect("open db");
        db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
            .expect("create text index");
        db.execute_cypher("CREATE (:Article {title: 'a', body: 'stale rust words'})")
            .expect("create a");
        db.execute_cypher("CREATE (:Article {title: 'b', body: 'doomed rust words'})")
            .expect("create b");
        let (a, b) = (node_id(&mut db, "a"), node_id(&mut db, "b"));

        let held = HeldCoverage::hold(&db, 1024);
        db.execute_cypher("MATCH (n:Article {title: 'a'}) SET n.body = 'fresh golang words'")
            .expect("rewrite a");
        db.execute_cypher("MATCH (n:Article {title: 'b'}) DETACH DELETE n")
            .expect("delete b");
        db.execute_cypher("CREATE (:Article {title: 'c', body: 'brand new rust'})")
            .expect("create c");
        held.await_worker();
        // What the index holds at the crash: the text before the writes, and
        // nothing of the new node.
        db.text_index_registry()
            .apply_changes(
                "Article",
                "body",
                &planted(&[
                    (a, Some("stale rust words")),
                    (b, Some("doomed rust words")),
                ]),
            )
            .expect("plant stale text");
        let c = node_id(&mut db, "c");
        db.text_index_registry()
            .apply_changes("Article", "body", &planted(&[(c, None)]))
            .expect("take the new node out");
        (a, b)
    };
    let _ = (a, b);

    let mut db = Database::open(dir.path()).expect("reopen");
    assert_eq!(titles(&mut db, "rust"), ["c"]);
    assert_eq!(titles(&mut db, "golang"), ["a"]);
    assert!(titles(&mut db, "stale").is_empty());
    assert!(titles(&mut db, "doomed").is_empty());
}

// ── CREATE TEXT INDEX DDL ──────────────────────────────────────────

/// CREATE TEXT INDEX creates an index and returns metadata.
#[test]
fn create_text_index_returns_metadata() {
    let (mut db, _dir) = open_db();

    let rows = db
        .execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");

    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("index"),
        Some(&Value::String("article_body".into()))
    );
    assert_eq!(rows[0].get("label"), Some(&Value::String("Article".into())));
    assert_eq!(
        rows[0].get("properties"),
        Some(&Value::String("body".into()))
    );
    assert_eq!(
        rows[0].get("default_language"),
        Some(&Value::String("english".into()))
    );
}

/// CREATE TEXT INDEX with explicit LANGUAGE clause.
#[test]
fn create_text_index_with_language() {
    let (mut db, _dir) = open_db();

    let rows = db
        .execute_cypher("CREATE TEXT INDEX article_body ON :Article(body) LANGUAGE 'russian'")
        .expect("create text index");

    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("default_language"),
        Some(&Value::String("russian".into()))
    );
}

/// CREATE TEXT INDEX backfills existing nodes.
#[test]
fn create_text_index_backfills_existing_nodes() {
    let (mut db, _dir) = open_db();

    // Create nodes BEFORE the index.
    db.execute_cypher("CREATE (a:Article {body: 'Rust graph database engine'})")
        .expect("create node 1");
    db.execute_cypher("CREATE (a:Article {body: 'Python machine learning framework'})")
        .expect("create node 2");

    // Now create the text index — should backfill 2 documents.
    let rows = db
        .execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");

    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("documents_indexed"), Some(&Value::Int(2)));
}

// ── Auto-maintenance on write ──────────────────────────────────────

/// Nodes created AFTER index creation are automatically indexed.
#[test]
fn auto_index_on_create_node() {
    let (mut db, _dir) = open_db();

    // Create index first.
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create index");

    // Create nodes — should be auto-indexed.
    db.execute_cypher("CREATE (a:Article {body: 'Rust graph database'})")
        .expect("create node 1");
    db.execute_cypher("CREATE (a:Article {body: 'TypeScript web framework'})")
        .expect("create node 2");

    // Search via text_match — should find the Rust article.
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body AS body")
        .expect("text search");

    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("body"),
        Some(&Value::String("Rust graph database".into()))
    );
}

/// text_match returns BM25 scores via text_score().
#[test]
fn text_score_returns_bm25() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create index");
    db.execute_cypher("CREATE (a:Article {body: 'Rust graph database engine for AI'})")
        .expect("create node");

    let rows = db
        .execute_cypher(
            "MATCH (a:Article) WHERE text_match(a.body, 'rust') \
             RETURN text_score(a.body, 'rust') AS score",
        )
        .expect("text score");

    assert_eq!(rows.len(), 1);
    let score = rows[0].get("score").and_then(|v| match v {
        Value::Float(f) => Some(*f),
        _ => None,
    });
    assert!(score.is_some(), "score should be a float");
    assert!(score.unwrap() > 0.0, "BM25 score should be positive");
}

// ── DROP TEXT INDEX ────────────────────────────────────────────────

/// DROP TEXT INDEX removes the index.
#[test]
fn drop_text_index() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create index");
    db.execute_cypher("CREATE (a:Article {body: 'Rust graph database'})")
        .expect("create node");

    // Verify index works.
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body")
        .expect("search before drop");
    assert_eq!(rows.len(), 1);

    // Drop the index.
    let rows = db
        .execute_cypher("DROP TEXT INDEX article_body")
        .expect("drop index");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].get("dropped"), Some(&Value::Bool(true)));

    // After DROP, text_match() must hard-fail with a clear message
    // rather than silently passing every row through. The old graceful-
    // degradation behaviour was a semantic bug (the opposite of what the
    // filter asked for).
    let err = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body")
        .expect_err("text_match() after DROP must error, not pass rows through");
    let msg = err.to_string();
    assert!(
        msg.contains("text_match()") && msg.contains("CREATE TEXT INDEX"),
        "error must name text_match() and point at the remedy, got: {msg}"
    );
}

/// A DROP the catalog refuses leaves the index as it was: stored, answering,
/// and there to be dropped again. Bug prevented: the index was gone from the
/// process though the catalog kept it, and dropping it again did not find it.
#[test]
fn a_refused_drop_leaves_the_text_index_in_place() {
    use std::sync::atomic::Ordering;

    let (mut db, refuse, _dir) = super::constraints::open_db_refusing_definition_deletes();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create index");
    db.execute_cypher("CREATE (a:Article {body: 'Rust graph database'})")
        .expect("create node");

    refuse.store(true, Ordering::SeqCst);
    let refused = db
        .execute_cypher("DROP TEXT INDEX article_body")
        .expect_err("the catalog refuses it");
    assert!(
        refused.to_string().contains("definition delete refused"),
        "{refused}"
    );
    assert!(super::helpers::index_named(db.engine(), "article_body").is_some());
    let found = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body")
        .expect("the index still answers");
    assert_eq!(found.len(), 1);

    refuse.store(false, Ordering::SeqCst);
    db.execute_cypher("DROP TEXT INDEX article_body")
        .expect("dropped once the catalog takes it");
    assert!(super::helpers::index_named(db.engine(), "article_body").is_none());
    assert!(!db.text_index_registry().has_index("Article", "body"));
}

/// DROP TEXT INDEX inside a transaction takes effect with its COMMIT: a
/// rollback, and a commit the catalog refuses, leave the index stored and
/// answering. Bug prevented: the process let the index go with the
/// statement, and a rollback left the catalog with an index nothing served.
#[test]
fn a_text_index_dropped_in_a_transaction_goes_with_its_commit() {
    use std::sync::atomic::Ordering;

    let (mut db, refuse, _dir) = super::constraints::open_db_refusing_definition_deletes();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create index");
    db.execute_cypher("CREATE (a:Article {body: 'Rust graph database'})")
        .expect("create node");
    let drop_in = |db: &Database| {
        let tx = db.begin_transaction().expect("begin");
        db.execute_in_transaction(tx, "DROP TEXT INDEX article_body", None)
            .expect("drop");
        tx
    };
    let assert_stands = |db: &mut Database| {
        assert!(super::helpers::index_named(db.engine(), "article_body").is_some());
        let found = db
            .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body")
            .expect("the index still answers");
        assert_eq!(found.len(), 1);
    };

    let tx = drop_in(&db);
    assert_stands(&mut db);
    db.rollback_transaction(tx).expect("rollback");
    assert_stands(&mut db);

    let tx = drop_in(&db);
    refuse.store(true, Ordering::SeqCst);
    db.commit_transaction(tx)
        .expect_err("the catalog refuses it");
    refuse.store(false, Ordering::SeqCst);
    assert_stands(&mut db);

    let tx = drop_in(&db);
    db.commit_transaction(tx).expect("commit");
    assert!(super::helpers::index_named(db.engine(), "article_body").is_none());
    assert!(!db.text_index_registry().has_index("Article", "body"));
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("the name is free");
}

// ── Persistence across reopen ──────────────────────────────────────

/// Text index definition persists across Database reopen.
#[test]
fn text_index_persists_across_reopen() {
    let dir = tempfile::tempdir().expect("tempdir");

    // Session 1: create index + node.
    {
        let mut db = Database::open(dir.path()).expect("open 1");
        db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
            .expect("create index");
        db.execute_cypher("CREATE (a:Article {body: 'Rust graph database engine'})")
            .expect("create node");

        // Verify search works in session 1.
        let rows = db
            .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body")
            .expect("search session 1");
        assert_eq!(rows.len(), 1);
    }

    // Session 2: reopen and search — index should be rebuilt from stored data.
    {
        let mut db = Database::open(dir.path()).expect("open 2");
        let rows = db
            .execute_cypher(
                "MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body AS body",
            )
            .expect("search session 2");

        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].get("body"),
            Some(&Value::String("Rust graph database engine".into()))
        );
    }
}

// ── SET updates index ──────────────────────────────────────────────

/// SET on a text property updates the index — old text no longer matches,
/// new text becomes searchable.
#[test]
fn set_updates_text_index() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create index");
    db.execute_cypher("CREATE (a:Article {body: 'Rust graph database'})")
        .expect("create node");

    // Verify initial search works.
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body AS body")
        .expect("search before SET");
    assert_eq!(rows.len(), 1);

    // Update the body property.
    db.execute_cypher("MATCH (a:Article) SET a.body = 'Python web framework'")
        .expect("SET body");

    // Old text should no longer match.
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body")
        .expect("search old text after SET");
    assert_eq!(rows.len(), 0, "old text should not match after SET");

    // New text should match.
    let rows = db
        .execute_cypher(
            "MATCH (a:Article) WHERE text_match(a.body, 'python') RETURN a.body AS body",
        )
        .expect("search new text after SET");
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("body"),
        Some(&Value::String("Python web framework".into()))
    );
}

// ── DELETE removes from index ──────────────────────────────────────

/// DETACH DELETE removes the node from the text index.
#[test]
fn delete_node_removes_from_text_index() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create index");
    db.execute_cypher("CREATE (a:Article {body: 'Rust graph database'})")
        .expect("create node");

    // Verify search finds it.
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body")
        .expect("search before delete");
    assert_eq!(rows.len(), 1);

    // Delete the node.
    db.execute_cypher("MATCH (a:Article) DETACH DELETE a")
        .expect("delete node");

    // Text index should no longer find it.
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body")
        .expect("search after delete");
    assert_eq!(
        rows.len(),
        0,
        "deleted node should not appear in text search"
    );
}

// ── Duplicate CREATE errors ────────────────────────────────────────

/// Creating a duplicate text index on the same (label, property) returns an error.
#[test]
fn duplicate_create_text_index_errors() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("first create should succeed");

    let result = db.execute_cypher("CREATE TEXT INDEX article_body2 ON :Article(body)");
    assert!(
        result.is_err(),
        "duplicate text index on same (label, property) should fail"
    );
}

/// A text index created before its label's first node holds no document:
/// that node giving the label its identity changes no implication, so the
/// index follows nothing and a search right after the write is answered,
/// never refused as not ready. Before, the worker followed it as a change
/// of what a type implies and refused every search meanwhile.
#[test]
fn the_first_node_of_a_label_is_no_change_to_follow() {
    use std::sync::mpsc;
    use std::time::Duration;

    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create index");
    let (preparing, prepared) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    *coordinode_embed::text_worker::WHILE_PREPARING.lock() = Some(Box::new(move || {
        let _ = preparing.send(());
        let _ = released.recv_timeout(Duration::from_secs(30));
    }));
    db.execute_cypher("CREATE (a:Article {body: 'Rust graph database'})")
        .expect("create node");
    // Held there while it follows, if it does.
    let followed = prepared.recv_timeout(Duration::from_secs(2));
    // What the index holds while the worker is held, and what the catalog
    // holds now: if it followed, the pair names the decision that made it.
    let held = db.text_index_registry().held_at("Article", "body");
    let in_force =
        coordinode_query::index::membership::label_carriers(&db.engine_shared(), "Article");
    let found =
        db.execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body");
    let _ = release.send(());
    *coordinode_embed::text_worker::WHILE_PREPARING.lock() = None;
    assert_eq!(
        found.map(|rows| rows.len()).map_err(|e| e.to_string()),
        Ok(1),
        "the search right after the first node (index held {held:?}, carriers now {in_force:?})"
    );
    assert!(
        followed.is_err(),
        "the first node of a label was followed as a change of what a type implies \
         (index held {held:?}, carriers now {in_force:?})"
    );
}

// ── REMOVE property removes from index ─────────────────────────────

/// REMOVE a.body removes the property from the text index.
#[test]
fn remove_property_removes_from_text_index() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create index");
    db.execute_cypher("CREATE (a:Article {body: 'Rust graph database', title: 'Intro'})")
        .expect("create node");

    // Verify search finds it.
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body")
        .expect("search before remove");
    assert_eq!(rows.len(), 1);

    // REMOVE the body property (node still exists, just without body).
    db.execute_cypher("MATCH (a:Article) REMOVE a.body")
        .expect("remove body");

    // Text index should no longer find it.
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body")
        .expect("search after remove");
    assert_eq!(
        rows.len(),
        0,
        "removed property should not appear in text search"
    );
}

// ── Non-matching label not indexed ─────────────────────────────────

// ── Multi-field DDL ────────────────────────────────────────────────

/// CREATE TEXT INDEX with multi-field per-analyzer syntax.
#[test]
fn create_text_index_multi_field_syntax() {
    let (mut db, _dir) = open_db();

    let rows = db
        .execute_cypher(
            r#"CREATE TEXT INDEX article_text ON :Article {
                title: { analyzer: "english" },
                body:  { analyzer: "auto_detect" }
            } DEFAULT LANGUAGE "english""#,
        )
        .expect("create multi-field text index");

    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("index"),
        Some(&Value::String("article_text".into()))
    );
    assert_eq!(
        rows[0].get("properties"),
        Some(&Value::String("title, body".into()))
    );
    assert_eq!(
        rows[0].get("default_language"),
        Some(&Value::String("english".into()))
    );
}

/// Diagnostic: verify registry state after multi-field CREATE INDEX.
#[test]
fn multi_field_registry_state() {
    let (mut db, _dir) = open_db();

    db.execute_cypher(
        r#"CREATE TEXT INDEX article_text ON :Article {
            title: { analyzer: "english" },
            body:  { analyzer: "english" }
        }"#,
    )
    .expect("create multi-field index");

    let reg = db.text_index_registry();
    assert!(
        reg.has_index("Article", "title"),
        "registry should have index for title"
    );
    assert!(
        reg.has_index("Article", "body"),
        "registry should have index for body"
    );

    // Write directly to the body index and search.
    reg.on_text_written(
        "Article",
        coordinode_core::graph::node::NodeId::from_raw(42),
        "body",
        "Machine learning framework",
    );
    let results = reg.search("Article", "body", "machine", 10);
    assert!(
        results.is_some(),
        "search should return Some for registered index"
    );
    assert_eq!(
        results.unwrap().len(),
        1,
        "should find the directly-written document"
    );
}

/// Multi-field index: search works on BOTH fields, not just the first.
/// This test verifies that the registry registers the tantivy handle under
/// all indexed properties, so text_match resolves for any field.
#[test]
fn multi_field_search_on_second_field() {
    let (mut db, _dir) = open_db();

    // Create multi-field index first.
    db.execute_cypher(
        r#"CREATE TEXT INDEX article_text ON :Article {
            title: { analyzer: "english" },
            body:  { analyzer: "english" }
        }"#,
    )
    .expect("create multi-field index");

    // Create node with distinct words in title vs body.
    db.execute_cypher(
        "CREATE (a:Article {title: 'Rust Database', body: 'Machine learning framework'})",
    )
    .expect("create node");

    // Search via title field — should find it.
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.title, 'rust') RETURN a.title AS t")
        .expect("search title");
    assert_eq!(rows.len(), 1, "title search should find the article");

    // Search via body field — MUST also find it (second field in multi-field index).
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'machine') RETURN a.body AS b")
        .expect("search body");
    assert_eq!(
        rows.len(),
        1,
        "body search should find the article (second field in multi-field index)"
    );
}

/// Multi-field index backfills existing nodes across all indexed properties.
#[test]
fn multi_field_index_backfills() {
    let (mut db, _dir) = open_db();

    // Create nodes with both title and body.
    db.execute_cypher(
        "CREATE (a:Article {title: 'Rust Database', body: 'A graph engine in Rust'})",
    )
    .expect("create node 1");
    db.execute_cypher(
        "CREATE (a:Article {title: 'Python ML', body: 'Machine learning framework'})",
    )
    .expect("create node 2");

    // Create multi-field index — should backfill both fields.
    let rows = db
        .execute_cypher(
            r#"CREATE TEXT INDEX article_text ON :Article {
                title: { analyzer: "english" },
                body:  { analyzer: "english" }
            }"#,
        )
        .expect("create multi-field index");

    assert_eq!(rows[0].get("documents_indexed"), Some(&Value::Int(2)));

    // Verify backfilled data is searchable on the SECOND field.
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'machine') RETURN a.body AS b")
        .expect("search body after backfill");
    assert_eq!(rows.len(), 1, "backfilled body text should be searchable");
}

/// Multi-field index with DEFAULT LANGUAGE and LANGUAGE OVERRIDE.
#[test]
fn multi_field_with_language_override() {
    let (mut db, _dir) = open_db();

    let rows = db
        .execute_cypher(
            r#"CREATE TEXT INDEX idx ON :Post {
                content: { analyzer: "auto_detect" }
            } DEFAULT LANGUAGE "german" LANGUAGE OVERRIDE "lang""#,
        )
        .expect("create index with override");

    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("default_language"),
        Some(&Value::String("german".into()))
    );
}

// ── Non-matching label ────────────────────────────────────────────

/// Nodes with a different label are NOT indexed by a label-specific text index.
#[test]
fn non_matching_label_not_indexed() {
    let (mut db, _dir) = open_db();

    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create index");

    // Create a User node (not Article) — should NOT be indexed.
    db.execute_cypher("CREATE (u:User {body: 'Rust expert developer'})")
        .expect("create user");
    // Create an Article node — SHOULD be indexed.
    db.execute_cypher("CREATE (a:Article {body: 'Rust graph database'})")
        .expect("create article");

    // Search should find only the Article, not the User.
    let rows = db
        .execute_cypher("MATCH (a:Article) WHERE text_match(a.body, 'rust') RETURN a.body AS body")
        .expect("search articles");
    assert_eq!(rows.len(), 1);
    assert_eq!(
        rows[0].get("body"),
        Some(&Value::String("Rust graph database".into()))
    );
}

// ── Retrieval completeness ────────────────────────────────────────

/// A prefix matches every document holding a word it starts, however many
/// distinct words that is: membership has no expansion cutoff, through the
/// index and through the unfolded writes alike.
#[test]
fn a_prefix_matches_every_word_it_starts() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    const WORDS: usize = 80;
    // One statement, so the words land in one segment of the index, where a
    // per-segment expansion limit would bite.
    let rows: Vec<String> = (0..WORDS)
        .map(|i| format!("{{name: 'n{i}', body: 'zeta{i:03}q'}}"))
        .collect();
    db.execute_cypher(&format!(
        "UNWIND [{}] AS r CREATE (:Article {{name: r.name, body: r.body}})",
        rows.join(", ")
    ))
    .expect("create");
    let rows = db
        .execute_cypher("MATCH (n:Article) WHERE text_match(n.body, 'zeta*') RETURN n.name AS name")
        .expect("prefix search");
    assert_eq!(rows.len(), WORDS, "every word the prefix starts");
}

// ── Temporal labels ───────────────────────────────────────────────

/// On a temporal label a search matches the state each node has now, the
/// one a bare MATCH returns: a version that ended, one not yet valid, and
/// one whose validity runs out with no later commit are not matched, on the
/// index path and on the filter path alike.
#[test]
fn a_temporal_label_is_searched_at_its_state_valid_now() {
    const YEAR: i64 = 365 * 24 * 3600 * 1_000_000;
    let now = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after epoch")
            .as_micros() as i64
    };
    let (mut db, _dir) = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, kind: STRING, bio: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("temporal label");
    db.execute_cypher("CREATE TEXT INDEX emp_bio ON :Emp(bio)")
        .expect("create text index");
    let t = now();
    for (name, bio, from, to) in [
        ("current", "golang", t - YEAR, None),
        ("ended", "cobol", t - 2 * YEAR, Some(t - YEAR)),
        ("not yet", "zig", t + YEAR, None),
        ("expiring", "pascal", t - YEAR, Some(t + 2_000_000)),
    ] {
        let to = to.map_or(String::new(), |to| format!(", valid_to: {to}"));
        db.execute_cypher(&format!(
            "CREATE (:Emp {{name: '{name}', kind: 'e', bio: '{bio}', valid_from: {from}{to}}})"
        ))
        .expect("create");
    }

    let search = |db: &mut Database, word: &str| -> [Vec<Value>; 2] {
        ["MATCH (n:Emp)", "MATCH (n:Emp {kind: 'e'})"].map(|head| {
            db.execute_cypher(&format!(
                "{head} WHERE text_match(n.bio, '{word}') RETURN n.name AS name ORDER BY name"
            ))
            .expect("search")
            .iter()
            .map(|r| r["name"].clone())
            .collect()
        })
    };
    let only = |name: &str| {
        [
            vec![Value::String(name.into())],
            vec![Value::String(name.into())],
        ]
    };
    let none: [Vec<Value>; 2] = [Vec::new(), Vec::new()];

    assert_eq!(search(&mut db, "golang"), only("current"));
    assert_eq!(search(&mut db, "cobol"), none, "a version that ended");
    assert_eq!(search(&mut db, "zig"), none, "a version not yet valid");
    assert_eq!(search(&mut db, "pascal"), only("expiring"));

    // A named instant reads each node's state then, through the index too.
    let past = t - 3 * YEAR / 2;
    let rows = db
        .execute_cypher(&format!(
            "MATCH (n:Emp) WHERE temporal_active_at(n, {past}) AND text_match(n.bio, 'cobol') \
             RETURN n.name AS name"
        ))
        .expect("search the past");
    assert_eq!(
        rows.iter().map(|r| r["name"].clone()).collect::<Vec<_>>(),
        [Value::String("ended".into())],
        "the state valid at the named instant"
    );

    // Its validity runs out without another commit.
    while now() < t + 2_500_000 {
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert_eq!(search(&mut db, "pascal"), none, "a version that ran out");
    assert_eq!(search(&mut db, "golang"), only("current"));

    // The index catches up by itself: with no write, the ended state is
    // folded out and searches stop reading that node from its timeline.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !db
        .text_index_registry()
        .outside("Emp", "bio", now())
        .is_empty()
    {
        assert!(
            std::time::Instant::now() < deadline,
            "the ended state was never refolded"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    assert_eq!(search(&mut db, "pascal"), none);
}

/// A temporal label ranks as an index of the states valid now would: every
/// score equals the one an ordinary label holding exactly those texts gets,
/// so ended, future and superseded versions take no part in the corpus.
#[test]
fn a_temporal_label_ranks_as_its_states_valid_now() {
    const YEAR: i64 = 365 * 24 * 3600 * 1_000_000;
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_micros() as i64;
    let (mut db, _dir) = open_db();
    db.execute_cypher(
        "CREATE NODE TYPE Emp TEMPORAL WITH (name: STRING, bio: STRING, valid_from: INT, valid_to: INT)",
    )
    .expect("temporal label");
    db.execute_cypher("CREATE TEXT INDEX emp_bio ON :Emp(bio)")
        .expect("emp index");
    db.execute_cypher("CREATE TEXT INDEX ref_bio ON :Ref(bio)")
        .expect("reference index");
    /// A version not valid now: its text, start and end in years from now.
    type Other = (&'static str, i64, Option<i64>);
    // (name, bio valid now or None, versions that are not valid now)
    let people: [(&str, Option<&str>, &[Other]); 5] = [
        (
            "a",
            Some("rust graph rust"),
            &[("rust rust rust rust", -3, Some(-1))],
        ),
        ("b", Some("graph engine"), &[]),
        ("c", None, &[("rust storage", -3, Some(-2))]),
        ("d", None, &[("rust rust graph", 1, None)]),
        ("e", Some("rust"), &[("engine engine", 2, None)]),
    ];
    // Every person is one node whose timeline holds all of its versions.
    for (name, now_bio, others) in people {
        let mut versions: Vec<(&str, i64, Option<i64>)> = others
            .iter()
            .map(|(bio, from, to)| (*bio, t + from * YEAR, to.map(|to| t + to * YEAR)))
            .collect();
        if let Some(bio) = now_bio {
            versions.push((bio, t - YEAR / 2, Some(t + YEAR / 2)));
            db.execute_cypher(&format!("CREATE (:Ref {{name: '{name}', bio: '{bio}'}})"))
                .expect("reference node");
        }
        versions.sort_by_key(|(_, from, _)| *from);
        let (bio, from, to) = versions[0];
        let to_clause = to.map_or(String::new(), |to| format!(", valid_to: {to}"));
        let rows = db
            .execute_cypher(&format!(
                "CREATE (n:Emp {{name: '{name}', bio: '{bio}', valid_from: {from}{to_clause}}}) RETURN n"
            ))
            .expect("first version");
        let id = match rows[0].get("n") {
            Some(Value::Int(id)) => *id as u64,
            other => panic!("node id: {other:?}"),
        };
        for (bio, from, to) in &versions[1..] {
            seed_version(&db, id, &[("name", name), ("bio", bio)], *from, *to);
        }
    }
    let scores = |db: &mut Database, label: &str, word: &str| -> Vec<(Value, Value)> {
        db.execute_cypher(&format!(
            "MATCH (n:{label}) WHERE text_match(n.bio, '{word}') \
             RETURN n.name AS name, text_score(n.bio, '{word}') AS score ORDER BY name"
        ))
        .expect("search")
        .iter()
        .map(|r| (r["name"].clone(), r["score"].clone()))
        .collect()
    };
    for word in ["rust", "graph", "engine", "storage"] {
        assert_eq!(
            scores(&mut db, "Emp", word),
            scores(&mut db, "Ref", word),
            "scores for '{word}'"
        );
    }
}

/// A transaction reads the snapshot it began on, and a search through the
/// index answers at that snapshot too, though the worker has folded later
/// commits into the index since: each node written after the snapshot is
/// read from it in place of what the index now holds. A node rewritten
/// later is found by its text at the snapshot, and a node created later is
/// not found at all, while a current read sees both changes.
#[test]
fn a_transaction_searches_the_index_at_its_own_snapshot() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'rust words'})")
        .expect("create a");
    let tx = db.begin_transaction().expect("begin");
    db.execute_cypher("MATCH (n:Article {title: 'a'}) SET n.body = 'golang words'")
        .expect("rewrite a after the snapshot");
    db.execute_cypher("CREATE (:Article {title: 'late', body: 'rust late'})")
        .expect("create after the snapshot");
    // The worker folds both commits: the index is now past the snapshot.
    let worker = db
        .text_index_registry()
        .coverage()
        .expect("the worker's coverage");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    while !worker.delta(1).is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "the worker never folded"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(titles(&mut db, "rust"), ["late"], "the current read");
    assert_eq!(titles(&mut db, "golang"), ["a"], "the current read");

    let in_tx = |db: &mut Database, words: &str| -> Vec<String> {
        let mut found: Vec<String> = db
            .execute_in_transaction(
                tx,
                &format!(
                    "MATCH (n:Article) WHERE text_match(n.body, '{words}') RETURN n.title AS t"
                ),
                None,
            )
            .expect("search in transaction")
            .into_iter()
            .filter_map(|row| match row.get("t") {
                Some(Value::String(t)) => Some(t.clone()),
                _ => None,
            })
            .collect();
        found.sort();
        found
    };
    assert_eq!(in_tx(&mut db, "rust"), ["a"], "a as the snapshot holds it");
    assert!(
        in_tx(&mut db, "golang").is_empty(),
        "a's later text is not in the snapshot"
    );
    db.rollback_transaction(tx).expect("rollback");
}

/// A commit that lands, and is folded into the index, after a statement chose
/// its view and before the statement's search takes the index changes
/// nothing the statement answers: a node rewritten then is found by its text
/// in the view, and neither its later text nor a node created then is. Bug
/// prevented: what the index holds past the view was looked up before the
/// index was held, so the index answered for a state later than the view.
#[test]
fn a_commit_folded_while_a_search_begins_stays_out_of_its_view() {
    use coordinode_query::index::text_registry::BEFORE_SEARCH;

    for (words, expected) in [("rust", vec!["a"]), ("golang", vec![])] {
        let (mut db, _dir) = open_db();
        for statement in [
            "CREATE TEXT INDEX article_body ON :Article(body)",
            "CREATE (:Article {title: 'a', body: 'rust words'})",
            "CREATE (:Article {title: 'b', body: 'other words'})",
        ] {
            db.execute_cypher(statement).expect("seed");
        }
        await_folded(&db);
        let db = std::sync::Arc::new(db);
        let writer = std::sync::Arc::clone(&db);
        *BEFORE_SEARCH.lock() = Some((
            "body".to_owned(),
            Box::new(move || {
                // On a thread of its own, as another client's statements run.
                std::thread::spawn(move || {
                    for statement in [
                        "MATCH (n:Article {title: 'a'}) SET n.body = 'golang words'",
                        "CREATE (:Article {title: 'late', body: 'rust golang'})",
                    ] {
                        writer
                            .execute_cypher_shared(statement, None, None, None, None)
                            .expect("write after the view");
                    }
                    await_folded(&writer);
                })
                .join()
                .expect("the later commits");
            }),
        ));
        let search = |words: &str| -> Vec<String> {
            let query = format!(
                "MATCH (n:Article) WHERE text_match(n.body, '{words}') RETURN n.title AS t"
            );
            let found = db
                .execute_cypher_shared(&query, None, None, None, None)
                .expect("search");
            let mut titles: Vec<String> = found
                .rows
                .iter()
                .map(|row| match row.get("t") {
                    Some(Value::String(t)) => t.clone(),
                    other => panic!("a title: {other:?}"),
                })
                .collect();
            titles.sort();
            titles
        };
        assert_eq!(search(words), expected, "{words} in the earlier view");
        assert!(BEFORE_SEARCH.lock().is_none(), "the later commits landed");
        let later: &[&str] = if words == "rust" {
            &["late"]
        } else {
            &["a", "late"]
        };
        assert_eq!(search(words), later, "{words} in a later view");
    }
}

/// A view held below a commit in flight leaves out a commit stamped above
/// that one, though it has landed and the index has folded it. Bug
/// prevented: how far the index can be past a view was judged by the
/// complete snapshot, which the commit in flight holds down as well, so the
/// index was taken to hold nothing later than the view.
#[test]
fn a_view_below_a_commit_in_flight_leaves_out_what_the_index_folded_above_it() {
    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'rust words'})")
        .expect("create a");
    let engine = db.engine_shared();
    let oracle = engine.oracle().expect("the store's clock");
    let (_low, in_flight) = engine
        .pending_commits()
        .admit_allocated(|| oracle.next().as_raw(), Vec::new(), Vec::new(), None)
        .expect("admit a commit");
    db.execute_cypher_shared(
        "MATCH (n:Article {title: 'a'}) SET n.body = 'golang words'",
        None,
        None,
        None,
        None,
    )
    .expect("a commit above the one in flight");
    await_folded(&db);

    let count = |words: &str| {
        let query = format!(
            "MATCH (n:Article) WHERE text_match(n.body, '{words}') RETURN n.title \
             /*+ read_consistency('snapshot') */"
        );
        db.execute_cypher_shared(&query, None, None, None, None)
            .expect("search")
            .rows
            .len()
    };
    assert_eq!((count("rust"), count("golang")), (1, 0), "below it");
    drop(in_flight);
    assert_eq!((count("rust"), count("golang")), (0, 1), "once it is gone");
}

/// Every file under `root`, recursively.
#[cfg(feature = "tenancy")]
fn files_under(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut found = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else if path.extension().is_none_or(|ext| ext != "staged") {
                // A `.staged` sibling exists only while an atomic write is in
                // flight: the rename that completes the write removes it.
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// Two namespaces of one deployment each index the same label and property
/// under the same catalog generation (each namespace numbers its own). The
/// second namespace creating its index leaves the first one's folded files
/// where they were: one namespace's index never replaces another's on disk.
#[cfg(feature = "tenancy")]
#[test]
fn a_text_index_of_another_namespace_leaves_this_ones_files_alone() {
    let (db, _dir) = open_db();
    db.create_namespace("other").expect("create other");
    let run = |db: &Database, query: &str| {
        db.execute_cypher_shared(query, None, None, None, None)
            .expect(query)
    };
    run(&db, "CREATE TEXT INDEX doc_body ON :Doc(body)");
    run(&db, "CREATE (:Doc {body: 'shared alpha'})");

    // The worker folds the write into the index's files in the background.
    let coverage = db
        .text_index_registry()
        .coverage()
        .expect("a worker maintains the text indexes");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while !coverage.delta(1).is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "the write was never folded"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let base = db.text_index_registry().base_dir().to_path_buf();
    let folded = files_under(&base);
    assert!(
        !folded.is_empty(),
        "the index keeps its files under {base:?}"
    );

    let other = db.session("other").expect("session of other");
    run(&other, "CREATE TEXT INDEX doc_body ON :Doc(body)");
    run(&other, "CREATE (:Doc {body: 'shared beta'})");

    let gone: Vec<_> = folded.iter().filter(|path| !path.exists()).collect();
    assert!(
        gone.is_empty(),
        "another namespace's index creation removed this one's files: {gone:?}"
    );
    let found = run(
        &db,
        "MATCH (n:Doc) WHERE text_match(n.body, 'alpha') RETURN n.body AS b",
    );
    assert_eq!(
        found.rows.len(),
        1,
        "this namespace still finds its own document"
    );
    let found = run(
        &db,
        "MATCH (n:Doc) WHERE text_match(n.body, 'beta') RETURN n.body AS b",
    );
    assert!(found.rows.is_empty(), "nor another namespace's");
}

/// Text index files an earlier run left (a dropped generation, the files of
/// a namespace since dropped) are removed when the database opens, and its
/// indexes come back rebuilt from the store.
#[test]
fn text_index_files_of_an_earlier_run_are_removed_on_open() {
    let dir = tempfile::tempdir().expect("tempdir");
    {
        let db = Database::open(dir.path()).expect("open");
        db.execute_cypher_shared(
            "CREATE TEXT INDEX doc_body ON :Doc(body)",
            None,
            None,
            None,
            None,
        )
        .expect("index");
        db.execute_cypher_shared(
            "CREATE (:Doc {body: 'Rust graph engine'})",
            None,
            None,
            None,
            None,
        )
        .expect("write");
    }
    let stale = dir
        .path()
        .join("text_indexes")
        .join("text_idx_9_body")
        .join("left.idx");
    std::fs::create_dir_all(stale.parent().expect("a parent")).expect("mkdir");
    std::fs::write(&stale, b"left behind").expect("plant");

    let db = Database::open(dir.path()).expect("reopen");
    assert!(!stale.exists(), "the earlier run's files are gone");
    let found = db
        .execute_cypher_shared(
            "MATCH (n:Doc) WHERE text_match(n.body, 'rust') RETURN n.body AS b",
            None,
            None,
            None,
            None,
        )
        .expect("search");
    assert_eq!(found.rows.len(), 1, "the index is rebuilt from the store");
}

/// A statement cancelled while the words of its fuzzy condition are made
/// into a search stops there. The flag is thrown by the statement's own
/// clock, so where it lands is the same in every run.
#[test]
fn a_statement_is_cancelled_within_its_fuzzy_search() {
    use coordinode_core::budget::{BudgetStop, CancelFlag, QueryBudget};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, OnceLock};

    static CHECKS: AtomicU64 = AtomicU64::new(0);
    static THROWN_AT: AtomicU64 = AtomicU64::new(u64::MAX);
    static FLAG: OnceLock<CancelFlag> = OnceLock::new();
    fn clock() -> u64 {
        if CHECKS.fetch_add(1, Ordering::Relaxed) == THROWN_AT.load(Ordering::Relaxed) {
            FLAG.get().expect("the flag").cancel();
        }
        0
    }

    let (mut db, _dir) = open_db();
    db.execute_cypher("CREATE TEXT INDEX article_body ON :Article(body)")
        .expect("create text index");
    db.execute_cypher("CREATE (:Article {title: 'a', body: 'raft consensus algorithm'})")
        .expect("create a");
    let answer = |words: &str, cancelled: Option<u64>| {
        CHECKS.store(0, Ordering::Relaxed);
        THROWN_AT.store(cancelled.unwrap_or(u64::MAX), Ordering::Relaxed);
        let mut budget = QueryBudget::new(1 << 30).with_deadline(1, clock);
        if cancelled.is_some() {
            budget = budget.with_cancel(FLAG.get_or_init(CancelFlag::new).clone());
        }
        let budget = Arc::new(budget);
        let query =
            format!("MATCH (n:Article) WHERE text_match(n.body, '{words}') RETURN n.title AS t");
        let page = db.execute_cypher_paged_as(
            None,
            &query,
            None,
            None,
            None,
            None,
            10,
            Some(Arc::clone(&budget)),
        );
        let checks = CHECKS.load(Ordering::Relaxed);
        (page.map(|page| page.rows.len()), checks, budget.work_done())
    };

    let words: String = (0..4_000).map(|i| format!("consensus{i:05}~2 ")).collect();
    let (rows, plain, _) = answer("raft", None);
    assert_eq!(rows.expect("one word"), 1);
    let (rows, whole, work) = answer(&words, None);
    assert_eq!(rows.expect("every word"), 0);
    // So half way through its checks the statement is in the search.
    assert!(whole > 4 * plain.max(1), "{whole} checks, {plain} without");

    let (stopped, checks, done) = answer(&words, Some(whole / 2));
    assert!(
        matches!(
            stopped,
            Err(coordinode_embed::DatabaseError::Budget(
                BudgetStop::Cancelled
            ))
        ),
        "{stopped:?}"
    );
    assert_eq!(checks, whole / 2 + 1, "the next check stops it");
    assert!(done < work, "{done} of {work} units");
}
