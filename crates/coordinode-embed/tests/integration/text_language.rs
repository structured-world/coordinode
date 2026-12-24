//! Integration tests: the language a node names for its text
//! (`LANGUAGE OVERRIDE`) is the one its text is read in, by the index and by
//! a transaction searching its own writes alike.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use coordinode_core::graph::types::Value;
use coordinode_embed::{Database, TransactionId};

use super::text_index::{HeldCoverage, await_folded, open_db, seed_version};

/// Detected as German. Each analyzer makes other words of it: German has
/// "kind" and "running", English "kinder" and "run", none "kinder" and
/// "running".
const BODY: &str = "die Kinder waren gestern alle running und wollten nicht nach Hause gehen";

/// The ids of the nodes that hold each of the words "kind", "run", "kinder"
/// and "running", one for each row that has it.
type Words = [Vec<i64>; 4];

/// What `german`, `english` and `plain` nodes together hold of [`BODY`], each
/// list in order.
fn words(german: &[i64], english: &[i64], plain: &[i64]) -> Words {
    let all = |lists: [&[i64]; 2]| sorted(lists.concat());
    [
        all([german, &[]]),
        all([english, &[]]),
        all([english, plain]),
        all([german, plain]),
    ]
}

fn sorted(mut ids: Vec<i64>) -> Vec<i64> {
    ids.sort_unstable();
    ids
}

fn ids(rows: &[coordinode_query::executor::row::Row]) -> Vec<i64> {
    let id = |row: &coordinode_query::executor::row::Row| match row.get("id") {
        Some(Value::Int(id)) => *id,
        other => panic!("an id: {other:?}"),
    };
    sorted(rows.iter().map(id).collect())
}

/// The nodes `matched` finds by `property` holding `word` as it is.
fn holding(matched: &str, property: &str, word: &str) -> String {
    format!("{matched} text_match(n.{property}, '{word}', 'none') RETURN id(n) AS id")
}

const ARTICLES: &str = "MATCH (n:Article) WHERE";

fn found(db: &mut Database, matched: &str) -> Words {
    ["kind", "run", "kinder", "running"].map(|word| {
        let search = holding(matched, "body", word);
        ids(&db.execute_cypher(&search).expect("search"))
    })
}

fn found_in(db: &mut Database, tx: TransactionId) -> Words {
    ["kind", "run", "kinder", "running"].map(|word| {
        let search = holding(ARTICLES, "body", word);
        let rows = db.execute_in_transaction(tx, &search, None);
        ids(&rows.expect("search in the transaction"))
    })
}

fn run(db: &mut Database, statement: &str) {
    db.execute_cypher(statement).expect(statement);
}

/// Runs `statement`, which creates the node `n`, and gives the id it got.
fn created(db: &mut Database, statement: &str) -> i64 {
    let rows = db.execute_cypher(&format!("{statement} RETURN id(n) AS id"));
    let ids = ids(&rows.expect(statement));
    assert_eq!(ids.len(), 1, "{statement}");
    ids[0]
}

fn create(db: &mut Database, title: &str, language: &str) -> i64 {
    let node = format!("CREATE (n:Article {{title: '{title}', body: '{BODY}'{language}}})");
    created(db, &node)
}

/// The property `LANGUAGE OVERRIDE` declares names the language of a node's
/// text when the index is built over stored nodes, when it takes a node
/// written after that, when only the language of a node changes or goes, and
/// when the index is rebuilt at open. The name itself is not text of the
/// index, and a value that is not a name leaves the text to detection. Bug
/// prevented: the property was dropped on the way to the index, so every
/// text was read in the language it was detected to be in.
#[test]
fn a_text_is_indexed_in_the_language_its_node_names() {
    let (mut db, dir) = open_db();
    let detected = create(&mut db, "detected", "");
    let english = create(&mut db, "english", ", lang: 'english'");
    let plain = create(&mut db, "plain", ", lang: 'none'");
    let number = create(&mut db, "number", ", lang: 7");
    // Not the property this index declares.
    let other = create(&mut db, "other", ", _language: 'english'");
    run(
        &mut db,
        r#"CREATE TEXT INDEX article_body ON :Article(body) LANGUAGE OVERRIDE "lang""#,
    );
    assert_eq!(
        found(&mut db, ARTICLES),
        words(&[detected, number, other], &[english], &[plain]),
        "built over stored nodes"
    );

    let late = create(&mut db, "late", ", lang: 'english'");
    await_folded(&db);
    assert_eq!(
        found(&mut db, ARTICLES),
        words(&[detected, number, other], &[english, late], &[plain]),
        "written after the build"
    );
    let name = holding(ARTICLES, "body", "english");
    let by_name = db.execute_cypher(&name).expect("search");
    assert!(by_name.is_empty(), "the name is not text: {by_name:?}");

    run(
        &mut db,
        "MATCH (n:Article {title: 'detected'}) SET n.lang = 'english'",
    );
    run(&mut db, "MATCH (n:Article {title: 'late'}) REMOVE n.lang");
    await_folded(&db);
    let after = words(&[late, number, other], &[detected, english], &[plain]);
    assert_eq!(found(&mut db, ARTICLES), after, "only the language changed");

    drop(db);
    let mut db = Database::open(dir.path()).expect("reopen");
    assert_eq!(found(&mut db, ARTICLES), after, "rebuilt at open");
}

/// A transaction that changes only the language of a node finds the node by
/// its text in that language; a reader beside it does not, and after a
/// rollback nobody does. Once committed everybody does, before the index took
/// the change as well as after. Bug prevented: a transaction's own text, and
/// the text of a write the index has not taken, were read in the language
/// detected.
#[test]
fn a_change_of_language_alone_is_searched_as_a_change_of_text_is() {
    let (mut db, _dir) = open_db();
    run(
        &mut db,
        r#"CREATE TEXT INDEX article_body ON :Article(body) LANGUAGE OVERRIDE "lang""#,
    );
    let a = create(&mut db, "a", "");
    let b = create(&mut db, "b", ", lang: 'english'");
    await_folded(&db);
    let before = words(&[a], &[b], &[]);
    let after = words(&[b], &[a], &[]);
    let change = |db: &mut Database, tx| {
        for statement in [
            "MATCH (n:Article {title: 'a'}) SET n.lang = 'english'",
            "MATCH (n:Article {title: 'b'}) REMOVE n.lang",
        ] {
            db.execute_in_transaction(tx, statement, None)
                .expect(statement);
        }
    };

    let tx = db.begin_transaction().expect("begin");
    assert_eq!(found_in(&mut db, tx), before);
    change(&mut db, tx);
    assert_eq!(found_in(&mut db, tx), after, "its own change");
    assert_eq!(found(&mut db, ARTICLES), before, "a second reader");
    db.rollback_transaction(tx).expect("rollback");
    assert_eq!(found(&mut db, ARTICLES), before, "rolled back");

    let held = HeldCoverage::hold(&db, 1024);
    let reader = db.begin_transaction().expect("begin the reader");
    assert_eq!(found_in(&mut db, reader), before);
    let tx = db.begin_transaction().expect("begin");
    change(&mut db, tx);
    db.commit_transaction(tx).expect("commit");
    assert_eq!(found(&mut db, ARTICLES), after, "not folded yet");

    held.await_worker();
    let folded = std::sync::Arc::clone(&held.worker);
    db.text_index_registry().set_coverage(folded);
    assert_eq!(found(&mut db, ARTICLES), after, "folded");
    // The view it began on, though the index has moved past it.
    assert_eq!(found_in(&mut db, reader), before, "an earlier snapshot");
    db.rollback_transaction(reader).expect("end the reader");
}

/// Without `LANGUAGE OVERRIDE` the property is `_language`, and an analyzer
/// named for a field settles the language of its text whatever the node
/// names, in the index and in the transaction's own writes. Bug prevented:
/// an override that wins over an explicit analyzer.
#[test]
fn an_analyzer_named_for_a_field_wins_over_the_language_a_node_names() {
    let (mut db, _dir) = open_db();
    run(
        &mut db,
        r#"CREATE TEXT INDEX article_text ON :Article {
            body: { analyzer: "auto_detect" }, note: { analyzer: "none" }
        }"#,
    );
    let node = |title: &str| {
        format!(
            "CREATE (n:Article {{title: '{title}', body: '{BODY}', note: '{BODY}', _language: 'english'}})"
        )
    };
    let a = created(&mut db, &node("a"));
    await_folded(&db);
    assert_eq!(found(&mut db, ARTICLES), words(&[], &[a], &[]));

    let tx = db.begin_transaction().expect("begin");
    let own = format!("{} RETURN id(n) AS id", node("b"));
    let rows = db.execute_in_transaction(tx, &own, None).expect("create");
    let b = ids(&rows)[0];
    assert_eq!(found_in(&mut db, tx), words(&[], &[a, b], &[]));
    let [_, _, kinder, running] = words(&[], &[], &[a, b]);
    for (word, holders) in [
        ("kind", Vec::new()),
        ("run", Vec::new()),
        ("kinder", kinder),
        ("running", running),
    ] {
        let search = holding(ARTICLES, "note", word);
        let rows = db.execute_in_transaction(tx, &search, None);
        assert_eq!(ids(&rows.expect("search")), holders, "{word}");
    }
    db.rollback_transaction(tx).expect("rollback");
}

/// The default language of an index reads a query that names none, and a text
/// detected to be in no language the index knows, however the index is
/// declared; an analyzer named for a field reads the queries of that field.
/// Bug prevented: the default was dropped for a field declared with
/// `auto_detect`, whose queries were read in the language detected in them.
#[test]
fn the_default_language_reads_queries_and_texts_of_no_known_language() {
    // Polish, which no analyzer reads. In German it has "kind" and "running".
    const UNKNOWN: &str =
        "dzieci były wczoraj wszystkie running a Kinder nie chciały jeszcze wracać do domu";
    let (mut db, _dir) = open_db();
    run(
        &mut db,
        r#"CREATE TEXT INDEX simple_body ON :Simple(body) DEFAULT LANGUAGE "german""#,
    );
    run(
        &mut db,
        r#"CREATE TEXT INDEX block_text ON :Block {
            body: { analyzer: "auto_detect" }, note: { analyzer: "english" }
        } DEFAULT LANGUAGE "german""#,
    );
    let labels = ["Simple", "Block"].map(|label| {
        let nodes = [BODY, UNKNOWN].map(|body| {
            let node = format!("CREATE (n:{label} {{body: '{body}', note: '{body}'}})");
            created(&mut db, &node)
        });
        (label, nodes)
    });
    await_folded(&db);
    for (label, nodes) in labels {
        let matched = format!("MATCH (n:{label}) WHERE");
        let search = |db: &mut Database, words: &str| {
            let search = format!("{matched} text_match({words}) RETURN id(n) AS id");
            ids(&db.execute_cypher(&search).expect("search"))
        };
        // "Kindern" alone is not detected as German, and only German makes
        // "kind" of it.
        let named = search(&mut db, "n.body, 'Kindern', 'german'");
        assert!(named.contains(&nodes[0]), "{label}: {named:?}");
        let by_default = search(&mut db, "n.body, 'Kindern'");
        assert_eq!(by_default, named, "{label}: a query that names none");
        assert_eq!(
            found(&mut db, &matched),
            words(&nodes, &[], &[]),
            "{label}: texts"
        );
    }
    // The English analyzer makes "run" of it, the default would not.
    let note = "MATCH (n:Block) WHERE text_match(n.note, 'running') RETURN id(n) AS id";
    let rows = db.execute_cypher(note).expect("search");
    let [_, (_, block)] = labels;
    assert_eq!(ids(&rows), sorted(block.to_vec()), "the field's analyzer");
}

/// The property that names the language is text like any other once an index
/// is made over it, alone or beside the field it names the language of. Bug
/// prevented: an index over it that held nothing.
#[test]
fn the_property_that_names_the_language_is_searchable_when_indexed() {
    let (mut db, _dir) = open_db();
    let stored = create(&mut db, "stored", ", lang: 'english'");
    let tag = "CREATE (n:Tag {_language: 'english'})";
    let stored_tag = created(&mut db, tag);
    run(
        &mut db,
        r#"CREATE TEXT INDEX article_text ON :Article {
            body: { analyzer: "auto_detect" }, lang: { analyzer: "none" }
        } LANGUAGE OVERRIDE "lang""#,
    );
    run(&mut db, "CREATE TEXT INDEX tag_language ON :Tag(_language)");
    let late = create(&mut db, "late", ", lang: 'english'");
    let late_tag = created(&mut db, tag);
    await_folded(&db);
    let tags = "MATCH (n:Tag) WHERE";
    for (matched, property, holders) in [
        (ARTICLES, "lang", [stored, late]),
        (tags, "_language", [stored_tag, late_tag]),
    ] {
        let search = holding(matched, property, "english");
        let rows = db.execute_cypher(&search).expect("search");
        assert_eq!(ids(&rows), sorted(holders.to_vec()), "{property}");
    }
    assert_eq!(found(&mut db, ARTICLES), words(&[], &[stored, late], &[]));
}

/// The language is found where a label keeps the properties it does not
/// declare. Bug prevented: a name read only among the declared ones.
#[test]
fn an_undeclared_language_of_a_validated_label_is_read() {
    let (mut db, _dir) = open_db();
    run(
        &mut db,
        "CREATE NODE TYPE Article WITH (title: STRING, body: STRING)",
    );
    run(&mut db, "ALTER LABEL Article SET SCHEMA VALIDATED");
    let stored = create(&mut db, "stored", ", lang: 'english'");
    run(
        &mut db,
        r#"CREATE TEXT INDEX article_body ON :Article(body) LANGUAGE OVERRIDE "lang""#,
    );
    let late = create(&mut db, "late", ", lang: 'english'");
    await_folded(&db);
    assert_eq!(found(&mut db, ARTICLES), words(&[], &[stored, late], &[]));
}

/// Each version of a temporal node is read in the language that version
/// names, also where one statement searches two instants at which the text is
/// the same. Bug prevented: a language taken from another version than the
/// text.
#[test]
fn each_version_is_read_in_the_language_it_names() {
    const YEAR: i64 = 365 * 24 * 3600 * 1_000_000;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock after epoch")
        .as_micros() as i64;
    let (mut db, _dir) = open_db();
    run(
        &mut db,
        "CREATE NODE TYPE Emp TEMPORAL WITH (title: STRING, body: STRING, lang: STRING, \
         valid_from: INT, valid_to: INT)",
    );
    run(
        &mut db,
        r#"CREATE TEXT INDEX emp_body ON :Emp(body) LANGUAGE OVERRIDE "lang""#,
    );
    let (from, change) = (now - 3 * YEAR, now - YEAR);
    let id = created(
        &mut db,
        &format!(
            "CREATE (n:Emp {{title: 'e', body: '{BODY}', lang: 'english', \
             valid_from: {from}, valid_to: {change}}})"
        ),
    );
    let later = [("title", "e"), ("body", BODY)];
    seed_version(&db, id as u64, &later, change, None);
    await_folded(&db);

    let past = now - 2 * YEAR;
    let then = format!("MATCH (n:Emp) WHERE temporal_active_at(n, {past}) AND");
    assert_eq!(found(&mut db, &then), words(&[], &[id], &[]), "then");
    let today = "MATCH (n:Emp) WHERE";
    assert_eq!(found(&mut db, today), words(&[id], &[], &[]), "now");

    for (word_then, word_now, both) in [("run", "kind", 1), ("kind", "run", 0), ("run", "run", 0)] {
        let rows = db
            .execute_cypher(&format!(
                "MATCH (n:Emp) WHERE temporal_active_at(n, {past}) \
                 AND text_match(n.body, '{word_then}', 'none') \
                 MATCH (m:Emp) WHERE text_match(m.body, '{word_now}', 'none') \
                 RETURN id(n) AS id"
            ))
            .expect("search two instants");
        assert_eq!(
            ids(&rows),
            vec![id; both],
            "{word_then} then, {word_now} now"
        );
    }
}
