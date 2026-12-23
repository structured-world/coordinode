//! Integration tests: labels, properties, full text and vectors read at one
//! held moment answer from the same commits.
//!
//! What a read must answer is computed from the operations themselves: what
//! each one wrote, whether it committed and at which timestamp. No index and
//! no other read of the store takes part, so a read that mixes two versions,
//! misses a commit or sees half of one differs from it.

#![allow(clippy::expect_used, clippy::panic)]

use std::collections::BTreeMap;
use std::time::{Duration, Instant};

use coordinode_core::graph::types::Value;
use coordinode_core::txn::read_concern::{ReadConcern, ReadConcernLevel};
use coordinode_embed::Database;
use coordinode_embed::db::{ReadHold, StatementOptions, TransactionId};

const WORDS: [&str; 3] = ["alpha", "beta", "gamma"];
const NEAREST: usize = 4;
const INDEXES: [&str; 2] = [
    "CREATE TEXT INDEX doc_body ON :Doc(body)",
    r#"CREATE VECTOR INDEX doc_vec ON :Doc(vec) OPTIONS {metric: "l2"}"#,
];

// ── What the operations wrote ────────────────────────────────────────

/// A node as one operation left it.
#[derive(Clone, Debug)]
struct Doc {
    id: i64,
    name: String,
    /// The number of the operation that wrote it.
    rev: i64,
    /// Whether it carries the label `Hot` beside `Doc`.
    hot: bool,
    word: &'static str,
    /// Its vector is `[1, y, 0]`, at distance `y` from `[1, 0, 0]`.
    y: f64,
}

#[derive(Clone, Debug)]
enum Change {
    Put(Doc),
    Delete(i64),
}

#[derive(Clone, Debug)]
struct Operation {
    changes: Vec<Change>,
    /// Its commit timestamp; `None` when it was rolled back.
    committed: Option<u64>,
}

/// The nodes a read below `snapshot` finds: every operation committed under
/// it, whole and in commit order, and none other.
fn docs_below(history: &[Operation], snapshot: u64) -> Vec<Doc> {
    let mut landed: Vec<(u64, &Operation)> = history
        .iter()
        .filter_map(|operation| operation.committed.map(|ts| (ts, operation)))
        .filter(|(ts, _)| *ts < snapshot)
        .collect();
    landed.sort_by_key(|(ts, _)| *ts);
    let mut docs = BTreeMap::new();
    for (_, operation) in landed {
        for change in &operation.changes {
            match change {
                Change::Put(doc) => docs.insert(doc.id, doc.clone()),
                Change::Delete(id) => docs.remove(id),
            };
        }
    }
    docs.into_values().collect()
}

// ── What the reads answer ────────────────────────────────────────────

/// The answers of every kind of read at one moment. Rows without an order of
/// their own are sorted; none is dropped, so a node answered twice shows.
#[derive(Clone, Debug)]
struct Answers {
    /// The nodes labelled `Hot`.
    labelled: Vec<i64>,
    /// Every `Doc` with its name and revision.
    properties: Vec<(i64, String, i64)>,
    /// The matches of each word.
    text: Vec<(&'static str, i64)>,
    /// Every `Doc` by its distance, evaluated without the index.
    distances: Vec<(i64, f64)>,
    /// The nearest by the vector index.
    index: Vec<(i64, f64)>,
}

impl Answers {
    /// How many rows each read answered.
    fn counts(&self) -> [usize; 5] {
        [
            self.labelled.len(),
            self.properties.len(),
            self.text.len(),
            self.distances.len(),
            self.index.len(),
        ]
    }
}

fn nearest(limit: usize, hint: &str, at: u64) -> String {
    format!(
        "MATCH (n:Doc) WITH n, vector_distance(n.vec, [1.0, 0.0, 0.0]) AS d \
         ORDER BY d LIMIT {limit} RETURN id(n) AS id, d{hint} AS OF TIMESTAMP {at}"
    )
}

fn int(row: &BTreeMap<String, Value>, column: &str) -> i64 {
    match row.get(column) {
        Some(Value::Int(value)) => *value,
        other => panic!("{column}: {other:?}"),
    }
}

fn float(row: &BTreeMap<String, Value>, column: &str) -> f64 {
    match row.get(column) {
        Some(Value::Float(value)) => *value,
        other => panic!("{column}: {other:?}"),
    }
}

fn string(row: &BTreeMap<String, Value>, column: &str) -> String {
    match row.get(column) {
        Some(Value::String(value)) => value.clone(),
        other => panic!("{column}: {other:?}"),
    }
}

fn rows(db: &Database, query: &str) -> Vec<BTreeMap<String, Value>> {
    db.execute_cypher_shared(query, None, None, None, None)
        .unwrap_or_else(|e| panic!("{query}: {e}"))
        .rows
}

/// Read everything below `snapshot`.
fn read_below(db: &Database, snapshot: u64) -> Answers {
    // `AS OF` takes in the timestamp it names.
    let at = snapshot - 1;
    let mut labelled: Vec<i64> = rows(
        db,
        &format!("MATCH (n:Hot) RETURN id(n) AS id AS OF TIMESTAMP {at}"),
    )
    .iter()
    .map(|row| int(row, "id"))
    .collect();
    labelled.sort_unstable();
    let mut properties: Vec<(i64, String, i64)> = rows(
        db,
        &format!(
            "MATCH (n:Doc) RETURN id(n) AS id, n.name AS name, n.rev AS rev AS OF TIMESTAMP {at}"
        ),
    )
    .iter()
    .map(|row| (int(row, "id"), string(row, "name"), int(row, "rev")))
    .collect();
    properties.sort();
    let mut text: Vec<(&'static str, i64)> = Vec::new();
    for word in WORDS {
        let found = rows(
            db,
            &format!(
                "MATCH (n:Doc) WHERE text_match(n.body, '{word}') \
                 RETURN id(n) AS id AS OF TIMESTAMP {at}"
            ),
        );
        text.extend(found.iter().map(|row| (word, int(row, "id"))));
    }
    text.sort_unstable();
    let ranked = |query: String| -> Vec<(i64, f64)> {
        rows(db, &query)
            .iter()
            .map(|row| (int(row, "id"), float(row, "d")))
            .collect()
    };
    Answers {
        labelled,
        properties,
        text,
        distances: ranked(nearest(64, " /*+ vector_consistency('exact') */", at)),
        index: ranked(nearest(NEAREST, "", at)),
    }
}

/// The reads of `answers` that differ from what `docs` make them answer.
///
/// The vector index is held to answering nodes of the view, each once, by
/// its distance there, in order and as many as asked for. Which of them it
/// finds is its recall, measured elsewhere.
fn differing(docs: &[Doc], answers: &Answers) -> Vec<&'static str> {
    let mut labelled: Vec<i64> = docs.iter().filter(|d| d.hot).map(|d| d.id).collect();
    labelled.sort_unstable();
    let mut properties: Vec<(i64, String, i64)> =
        docs.iter().map(|d| (d.id, d.name.clone(), d.rev)).collect();
    properties.sort();
    let mut text: Vec<(&'static str, i64)> = docs.iter().map(|d| (d.word, d.id)).collect();
    text.sort_unstable();
    let distances = distances_of(docs);
    let index_holds = answers.index.len() == NEAREST.min(distances.len())
        && answers.index.iter().all(|hit| distances.contains(hit))
        && answers.index.windows(2).all(|pair| pair[0].1 < pair[1].1);
    [
        ("labelled", answers.labelled == labelled),
        ("properties", answers.properties == properties),
        ("text", answers.text == text),
        ("distances", answers.distances == distances),
        ("index", index_holds),
    ]
    .into_iter()
    .filter_map(|(read, holds)| (!holds).then_some(read))
    .collect()
}

/// `docs` by distance; no two are at the same one.
fn distances_of(docs: &[Doc]) -> Vec<(i64, f64)> {
    let mut distances: Vec<(i64, f64)> = docs.iter().map(|d| (d.id, d.y)).collect();
    distances.sort_by(|a, b| a.1.total_cmp(&b.1));
    distances
}

#[track_caller]
fn assert_answers(history: &[Operation], snapshot: u64, answers: &Answers, when: &str) {
    let docs = docs_below(history, snapshot);
    assert_eq!(
        differing(&docs, answers),
        [""; 0],
        "{when}, below {snapshot}: {answers:#?}\nthe operations: {docs:#?}"
    );
}

/// Hold the latest complete moment: what it holds stays readable until the
/// hold goes.
fn hold_now(db: &Database) -> (u64, ReadHold) {
    let options = StatementOptions {
        read_concern: Some(ReadConcern {
            level: ReadConcernLevel::Snapshot,
            ..ReadConcern::default()
        }),
        ..StatementOptions::default()
    };
    let (_, hold) = db
        .execute_cypher_shared_held(
            "MATCH (n:Doc) RETURN n.rev AS rev /*+ read_consistency('snapshot') */",
            None,
            None,
            &options,
        )
        .expect("hold a moment");
    (hold.snapshot().expect("it read the store"), hold)
}

// ── The writer ───────────────────────────────────────────────────────

fn run(db: &Database, tx: TransactionId, statement: &str) -> Vec<BTreeMap<String, Value>> {
    db.execute_in_transaction(tx, statement, None)
        .unwrap_or_else(|e| panic!("{statement}: {e}"))
}

fn create(db: &Database, tx: TransactionId, doc: Doc) -> Doc {
    let Doc {
        name, rev, word, y, ..
    } = &doc;
    let created = run(
        db,
        tx,
        &format!(
            "CREATE (n:Doc {{name: '{name}', rev: {rev}, body: '{word} note', \
             vec: [1.0, {y:?}, 0.0]}}) RETURN id(n) AS id"
        ),
    );
    let id = int(&created[0], "id");
    if doc.hot {
        run(
            db,
            tx,
            &format!("MATCH (n:Doc {{name: '{name}'}}) SET n:Hot"),
        );
    }
    Doc { id, ..doc }
}

/// Four statements, so that every kind of read has a write of its own.
fn rewrite(db: &Database, tx: TransactionId, doc: &Doc) {
    let Doc {
        name, rev, word, y, ..
    } = doc;
    let label = if doc.hot { "SET n:Hot" } else { "REMOVE n:Hot" };
    for change in [
        format!("SET n.rev = {rev}"),
        format!("SET n.body = '{word} note'"),
        format!("SET n.vec = [1.0, {y:?}, 0.0]"),
        label.to_owned(),
    ] {
        run(
            db,
            tx,
            &format!("MATCH (n:Doc {{name: '{name}'}}) {change}"),
        );
    }
}

fn delete(db: &Database, tx: TransactionId, name: &str) {
    run(
        db,
        tx,
        &format!("MATCH (n:Doc {{name: '{name}'}}) DELETE n"),
    );
}

fn commit(db: &Database, tx: TransactionId, changes: Vec<Change>) -> Operation {
    let receipt = db.commit_transaction(tx).expect("commit");
    Operation {
        changes,
        committed: Some(receipt.commit_ts.as_raw()),
    }
}

/// Writes pairs of nodes, both nodes of a pair in one transaction, two
/// transactions open at a time.
struct Writer<'a> {
    db: &'a Database,
    /// The committed nodes by name.
    docs: BTreeMap<String, Doc>,
    history: Vec<Operation>,
}

impl Writer<'_> {
    /// Operation `rev` on `pair`, not yet committed: creates its nodes, or
    /// changes the label, property, text and vector of both, or deletes them.
    fn stage(&self, rev: i64, pair: i64) -> (TransactionId, Vec<Change>) {
        let tx = self.db.begin_transaction().expect("begin");
        let changes = [0, 1].map(|half| {
            let name = format!("p{pair}n{half}");
            let before = self.docs.get(&name);
            if let Some(doc) = before
                && rev % 5 == 4
            {
                delete(self.db, tx, &name);
                return Change::Delete(doc.id);
            }
            // Never the word its last commit left, so that text kept from
            // before a change is told from the text it wrote; what a rolled
            // back operation wrote is no such word.
            let word = match before {
                Some(doc) => 1 + WORDS.iter().position(|w| *w == doc.word).expect("a word"),
                None => usize::try_from(rev + half).expect("a small number"),
            };
            // Spread over the distances and never the same twice below 64
            // operations; eighths are exact in f32, their squares too.
            let eighths = (rev * 37 % 64) * 2 + half + 1;
            let doc = Doc {
                id: before.map_or(0, |doc| doc.id),
                name,
                rev,
                hot: before.map_or(half == 0, |doc| !doc.hot),
                word: WORDS[word % WORDS.len()],
                y: f64::from(i32::try_from(eighths).expect("a small number")) / 8.0,
            };
            Change::Put(if before.is_some() {
                rewrite(self.db, tx, &doc);
                doc
            } else {
                create(self.db, tx, doc)
            })
        });
        (tx, changes.into())
    }

    /// End operation `rev`: every seventh is rolled back.
    fn end(&mut self, rev: i64, (tx, changes): (TransactionId, Vec<Change>)) {
        if rev % 7 == 3 {
            self.db.rollback_transaction(tx).expect("rollback");
            self.history.push(Operation {
                changes,
                committed: None,
            });
            return;
        }
        for change in &changes {
            match change {
                Change::Put(doc) => {
                    self.docs.insert(doc.name.clone(), doc.clone());
                }
                Change::Delete(id) => self.docs.retain(|_, doc| doc.id != *id),
            }
        }
        self.history.push(commit(self.db, tx, changes));
    }

    /// Two operations on different pairs; the one begun first ends last.
    fn round(&mut self, round: i64) {
        let (first, second) = (2 * round, 2 * round + 1);
        let pair = 2 * (round % 3);
        let outer = self.stage(first, pair);
        let inner = self.stage(second, pair + 1);
        self.end(second, inner);
        self.end(first, outer);
    }
}

// ── The indexes ──────────────────────────────────────────────────────

fn open_indexed() -> (Database, tempfile::TempDir) {
    let dir = tempfile::tempdir().expect("tempdir");
    let db = Database::open(dir.path()).expect("open");
    // A node takes a second label only of those declared to add to a type.
    rows(&db, "CREATE LABEL Hot AUXILIARY");
    for index in INDEXES {
        rows(&db, index);
    }
    await_indexes(&db);
    (db, dir)
}

/// Wait until both indexes are built and hold every commit.
fn await_indexes(db: &Database) {
    let deadline = Instant::now() + Duration::from_secs(60);
    let texts = db.text_index_registry().coverage().expect("text coverage");
    let vectors = db.vector_index_registry();
    while !vectors.running_builds().is_empty()
        || !vectors.delta(1).is_empty()
        || !texts.delta(1).is_empty()
    {
        assert!(Instant::now() < deadline, "the indexes never caught up");
        std::thread::sleep(Duration::from_millis(10));
    }
}

// ── The tests ────────────────────────────────────────────────────────

/// Moments are held while a writer commits, two transactions open at a time
/// and some rolled back. Every read of a held moment answers from the
/// operations committed below it: when it is taken, the vectors not yet in
/// the graph or on their way into it; once the indexes hold every later
/// commit; and after both indexes were built anew.
#[test]
fn every_read_of_a_held_moment_answers_from_the_commits_below_it() {
    use coordinode_embed::vector_worker::BEFORE_FOLD;

    const ROUNDS: i64 = 20;
    const MOMENTS: usize = 5;
    /// The moments read while no commit has reached the vector graph.
    const UNFOLDED: usize = 3;

    let (db, _dir) = open_indexed();
    let plan = db
        .explain_cypher(&nearest(NEAREST, "", 1))
        .expect("explain");
    assert!(plan.contains("HnswScan"), "the index path:\n{plan}");
    // Nothing is ever sent: the wait ends when `release` goes.
    let (release, released) = std::sync::mpsc::channel::<()>();
    *BEFORE_FOLD.lock() = Some(Box::new(move || assert!(released.recv().is_err())));
    let mut release = Some(release);

    let mut moments: Vec<(u64, ReadHold, Answers)> = Vec::new();
    // No buffer: the writer is at most one round ahead of the reader, which
    // takes and reads each moment while that round runs.
    let (ended, rounds) = std::sync::mpsc::sync_channel::<()>(0);
    let history = std::thread::scope(|scope| {
        let db = &db;
        let writer = scope.spawn(move || {
            let mut writer = Writer {
                db,
                docs: BTreeMap::new(),
                history: Vec::new(),
            };
            for round in 0..ROUNDS {
                writer.round(round);
                ended.send(()).expect("the reader is there");
            }
            writer.history
        });
        for moment in 0..MOMENTS {
            if moment == UNFOLDED {
                drop(release.take());
            }
            for _ in 0..3 {
                rounds.recv().expect("a round");
            }
            let (snapshot, hold) = hold_now(db);
            moments.push((snapshot, hold, read_below(db, snapshot)));
        }
        // The rest is committed after every moment.
        for () in rounds {}
        writer.join().expect("the writer")
    });

    let last = history.iter().filter_map(|operation| operation.committed);
    let last = last.max().expect("a commit");
    for (moment, (snapshot, _, answers)) in moments.iter().enumerate() {
        assert!(*snapshot <= last, "a commit follows the moment {snapshot}");
        assert_answers(&history, *snapshot, answers, "as it was taken");
        if moment < UNFOLDED {
            // The graph holds none of the vectors, so the store gives them
            // all and the index path owes the exact ranking.
            let docs = docs_below(&history, *snapshot);
            assert_eq!(answers.index, distances_of(&docs)[..NEAREST]);
        }
    }

    await_indexes(&db);
    for (snapshot, ..) in &moments {
        let answers = read_below(&db, *snapshot);
        assert_answers(&history, *snapshot, &answers, "after later commits");
    }

    for index in ["DROP TEXT INDEX doc_body", "DROP VECTOR INDEX doc_vec"] {
        rows(&db, index);
    }
    for index in INDEXES {
        rows(&db, index);
    }
    await_indexes(&db);
    for (snapshot, ..) in &moments {
        let answers = read_below(&db, *snapshot);
        assert_answers(&history, *snapshot, &answers, "after a rebuild");
    }
}

/// Once the versions of a moment are collected, every read of it is refused
/// as outside the retention. None answers from what its index holds now, and
/// each still answers at a moment inside.
#[test]
fn a_moment_past_the_retention_is_refused_by_every_read() {
    use coordinode_core::txn::timestamp::Timestamp;
    use coordinode_embed::DatabaseError;
    use coordinode_storage::engine::partition::Partition;

    let (db, _dir) = open_indexed();
    db.set_retention_window(Duration::from_secs(2));
    let write = |statements: &[&str]| {
        let tx = db.begin_transaction().expect("begin");
        for statement in statements {
            run(&db, tx, statement);
        }
        let receipt = db.commit_transaction(tx).expect("commit");
        receipt.commit_ts.as_raw()
    };
    let old = write(&[
        "CREATE (:Doc {rev: 1, body: 'alpha note', vec: [1.0, 1.0, 0.0]})",
        "MATCH (n:Doc) SET n:Hot",
    ]);
    write(&["MATCH (n:Doc) SET n.rev = 2"]);
    let oracle = db.engine().oracle().expect("an embedded store has one");
    oracle.advance_to(Timestamp::from_raw(oracle.current().as_raw() + 10_000_000));
    let inside = write(&["MATCH (n:Doc) SET n.rev = 3"]);
    for part in [Partition::Node, Partition::Schema, Partition::Idx] {
        db.engine().force_compaction(part).expect("compact");
    }
    await_indexes(&db);

    let reads = |at: u64| {
        [
            format!("MATCH (n:Hot) RETURN id(n) AS id AS OF TIMESTAMP {at}"),
            format!("MATCH (n:Doc) RETURN n.rev AS rev AS OF TIMESTAMP {at}"),
            format!(
                "MATCH (n:Doc) WHERE text_match(n.body, 'alpha') \
                 RETURN id(n) AS id AS OF TIMESTAMP {at}"
            ),
            nearest(NEAREST, " /*+ vector_consistency('exact') */", at),
            nearest(NEAREST, "", at),
        ]
    };
    for query in reads(old) {
        let refused = db.execute_cypher_shared(&query, None, None, None, None);
        assert!(
            matches!(refused, Err(DatabaseError::OutsideRetention { .. })),
            "{query}: {:?}",
            refused.map(|answer| answer.rows)
        );
    }
    for query in reads(inside) {
        assert_eq!(rows(&db, &query).len(), 1, "{query}");
    }
}

/// The comparison the history test rests on tells one version from another
/// where the number of rows does not. Two nodes swap label, revision, text
/// and vector in one commit, then one is replaced by a node equal to it but
/// for its identity: each read answers as many rows before as after. A read
/// taken from another moment is named, and so are all of them when a commit,
/// or half of one, is left out.
#[test]
fn an_answer_of_another_version_is_told_with_as_many_rows() {
    const EVERY: [&str; 5] = ["labelled", "properties", "text", "distances", "index"];

    let (db, _dir) = open_indexed();
    let doc = |name: &str, rev, hot, word, y| Doc {
        id: 0,
        name: name.to_owned(),
        rev,
        hot,
        word,
        y,
    };

    let tx = db.begin_transaction().expect("begin");
    let x = create(&db, tx, doc("x", 1, true, WORDS[0], 1.0));
    let y = create(&db, tx, doc("y", 2, false, WORDS[1], 2.0));
    let created = commit(
        &db,
        tx,
        vec![Change::Put(x.clone()), Change::Put(y.clone())],
    );
    let (first, _first) = hold_now(&db);

    let x_after = Doc {
        id: x.id,
        ..doc("x", 2, false, WORDS[1], 2.0)
    };
    let y_after = Doc {
        id: y.id,
        ..doc("y", 1, true, WORDS[0], 1.0)
    };
    let tx = db.begin_transaction().expect("begin");
    rewrite(&db, tx, &x_after);
    rewrite(&db, tx, &y_after);
    let swapped = commit(&db, tx, vec![Change::Put(x_after), Change::Put(y_after)]);
    let (second, _second) = hold_now(&db);

    let tx = db.begin_transaction().expect("begin");
    delete(&db, tx, "y");
    let again = create(&db, tx, doc("y", 1, true, WORDS[0], 1.0));
    assert_ne!(again.id, y.id, "a new node");
    let replaced = commit(&db, tx, vec![Change::Delete(y.id), Change::Put(again)]);
    let (third, _third) = hold_now(&db);
    await_indexes(&db);

    let history = [created.clone(), swapped.clone(), replaced];
    let [before, after, renewed] = [first, second, third].map(|snapshot| {
        let answers = read_below(&db, snapshot);
        assert_answers(&history, snapshot, &answers, "the moment itself");
        answers
    });
    assert_eq!(before.counts(), after.counts());
    assert_eq!(after.counts(), renewed.counts());

    // One read of a later moment among those of the first.
    let docs = docs_below(&history, first);
    for (read, mixed) in [
        (
            "labelled",
            Answers {
                labelled: after.labelled.clone(),
                ..before.clone()
            },
        ),
        (
            "properties",
            Answers {
                properties: after.properties.clone(),
                ..before.clone()
            },
        ),
        (
            "text",
            Answers {
                text: after.text.clone(),
                ..before.clone()
            },
        ),
        (
            "distances",
            Answers {
                distances: after.distances.clone(),
                ..before.clone()
            },
        ),
        (
            "index",
            Answers {
                index: after.index.clone(),
                ..before.clone()
            },
        ),
    ] {
        assert_eq!(differing(&docs, &mixed), [read]);
    }

    // A commit the reads missed: they answer as if it had not happened.
    assert_eq!(differing(&docs_below(&history, second), &before), EVERY);
    assert_eq!(differing(&docs_below(&history, third), &after), EVERY);

    // Half of a commit, whichever half it is.
    for half in 0..2 {
        let torn = Operation {
            changes: vec![swapped.changes[half].clone()],
            ..swapped.clone()
        };
        let docs = docs_below(&[created.clone(), torn], second);
        assert_eq!(differing(&docs, &after), EVERY);
    }
}
